"""Zero-dependency native FP8 (float8_e4m3fn) linear quantization for Ada Lovelace / Hopper+ GPUs (SM 8.9+).

Uses a fused Triton per-row activation quantizer + `torch._scaled_mm(..., use_fast_accum=True)`
to halve merged Ouro-2.6B linear weight memory and accelerate looped prefill by ~1.3x-1.4x
with near-identical calibrated logits.
"""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _fp8_row_quant_kernel(
        x_ptr,
        y_ptr,
        s_ptr,
        stride_x,
        stride_y,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_K)
        mask = cols < K
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        scale = tl.maximum(amax, 1e-12) / 448.0
        q = tl.clamp(x / scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(y_ptr + row * stride_y + cols, q, mask=mask)
        tl.store(s_ptr + row, scale)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def is_fp8_supported(device: str | torch.device = "cuda") -> bool:
    """Return True if `device` is an SM 8.9+ CUDA GPU supporting `torch._scaled_mm` FP8 GEMM."""
    if not torch.cuda.is_available() or not hasattr(torch, "_scaled_mm"):
        return False
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(idx)
    return (major, minor) >= (8, 9)


def triton_fp8_row_quant(x2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize 2D tensor `[M, K]` per row to `float8_e4m3fn` + fp32 `[M, 1]` scale."""
    M, K = x2d.shape
    x2d = x2d.contiguous()
    if _HAS_TRITON and x2d.is_cuda:
        block_k = triton.next_power_of_2(K)
        if block_k <= 16384:
            y = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x2d.device)
            s = torch.empty((M, 1), dtype=torch.float32, device=x2d.device)
            _fp8_row_quant_kernel[(M,)](x2d, y, s, x2d.stride(0), y.stride(0), K=K, BLOCK_K=block_k)
            return y, s
    scale = (x2d.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12) / 448.0).to(torch.float32)
    y = (x2d.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return y, scale


class FP8Linear(nn.Module):
    """Per-output-channel FP8 linear layer backed by `torch._scaled_mm(..., use_fast_accum=True)`."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        w_f = lin.weight.detach().float()
        scale_w = (w_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0).to(torch.float32)
        w_fp8 = (w_f / scale_w).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.register_buffer("weight_fp8", w_fp8)
        self.register_buffer("scale_w", scale_w.t().contiguous())
        self.bias = nn.Parameter(lin.bias.detach().to(torch.bfloat16).clone()) if lin.bias is not None else None
        self.in_features = lin.in_features
        self.out_features = lin.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_fp8, scale_x = triton_fp8_row_quant(x.reshape(-1, self.in_features))
        out = torch._scaled_mm(
            x_fp8,
            self.weight_fp8.t(),
            scale_a=scale_x,
            scale_b=self.scale_w,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape, self.out_features)


def quantize_linear_fp8(module: nn.Module) -> int:
    """Recursively replace eligible `nn.Linear` submodules in-place with `FP8Linear`."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child.in_features % 16 == 0 and child.out_features % 16 == 0:
            setattr(module, name, FP8Linear(child).to(child.weight.device))
            replaced += 1
        else:
            replaced += quantize_linear_fp8(child)
    return replaced


def quantize_kv_fp8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-vector (last dim) dynamic float8_e4m3fn quantization for KV cache storage.

    Returns `(q, scale)` where `q` is float8 and `scale` is bf16 with shape `[..., 1]`.
    Works on any device that supports float8 storage casts (no `_scaled_mm` required).
    """
    scale = t.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12) / 448.0
    q = (t.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale.to(torch.bfloat16)


def dequantize_kv_fp8(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Inverse of `quantize_kv_fp8`."""
    return q.to(dtype) * scale.to(dtype)
