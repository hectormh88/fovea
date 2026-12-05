"""Adaptive-depth looped decision model over ByteDance/Ouro-2.6B with dynamic early exit, 3GB FP8, and prefix cache."""
from __future__ import annotations

import gc
import json
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.masking_utils import create_causal_mask
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from .facts import extract_facts, extract_question_facts
from .fp8 import dequantize_kv_fp8, is_fp8_supported, quantize_kv_fp8, quantize_linear_fp8
from .types import question_parts, render_state

SYMBOLS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + list("123456")
OURO_MODEL_ID = "ByteDance/Ouro-2.6B"
OURO_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _tensor_bytes(x: Any) -> int:
    if isinstance(x, torch.Tensor):
        return int(x.numel() * x.element_size())
    if isinstance(x, (tuple, list)):
        return sum(_tensor_bytes(i) for i in x)
    return 0


def _maybe_dequant(x: Any, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(x, tuple):
        return dequantize_kv_fp8(x[0], x[1], dtype)
    return x


class _OuroWriteCache:
    """Minimal cache adapter capturing `(k, v)` tensors for one UT loop during prefix prefill.

    With `kv_quant="fp8"` the stored tensors are `((kq, ks), (vq, vs))` float8 + bf16 scales (~49% smaller).
    """

    def __init__(self, n_layers: int, ut_idx: int, kv_quant: str = "bf16"):
        self.n_layers = n_layers
        self.ut_idx = ut_idx
        self.kv_quant = kv_quant
        self.kv: list[Any] = [None] * n_layers

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs: Any = None):
        local_idx = layer_idx - self.ut_idx * self.n_layers
        if self.kv_quant == "fp8":
            self.kv[local_idx] = (quantize_kv_fp8(key_states.detach()), quantize_kv_fp8(value_states.detach()))
        else:
            self.kv[local_idx] = (key_states.detach(), value_states.detach())
        return key_states, value_states

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 0


class _OuroReadOnlyPrefixCache:
    """Read-only cache adapter that concatenates cached prefix `(k, v)` with tail `(k, v)` without mutating cache."""

    def __init__(self, prefix_kv: list[Any], n_layers: int, ut_idx: int):
        self.prefix_kv = prefix_kv
        self.n_layers = n_layers
        self.ut_idx = ut_idx
        if prefix_kv:
            first = prefix_kv[0][0]
            first = first[0] if isinstance(first, tuple) else first
            self._prefix_len = int(first.shape[2])
        else:
            self._prefix_len = 0

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs: Any = None):
        local_idx = layer_idx - self.ut_idx * self.n_layers
        pk, pv = self.prefix_kv[local_idx]
        pk = _maybe_dequant(pk, key_states.dtype)
        pv = _maybe_dequant(pv, value_states.dtype)
        return torch.cat([pk, key_states], dim=2), torch.cat([pv, value_states], dim=2)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._prefix_len


@dataclass
class LoopedPrefixEntry:
    """Lazily populated per-UT-loop prefix hidden states and KV tensors."""

    prefix_len: int
    h_in: torch.Tensor  # [1, L_p, D] input to next uncomputed UT loop
    kv_per_ut: list[list[Any]] = field(default_factory=list)

    def nbytes(self) -> int:
        return _tensor_bytes(self.h_in) + _tensor_bytes(self.kv_per_ut)


class LoopedPrefixCache:
    """LRU cache of looped prefix KV states bounded by entry count, total tokens and (optionally) bytes.

    `max_bytes=None` -> automatic budget: `min(max_auto_bytes, free_vram_fraction * (free + cached))`.
    `max_bytes=0` disables the cache.
    """

    def __init__(
        self,
        max_entries: int = 4,
        max_total_tokens: int = 16384,
        max_bytes: int | None = None,
        free_vram_fraction: float = 0.35,
        max_auto_bytes: int = 3 * 1024**3,
        kv_quant: str = "fp8",
    ):
        self.max_entries = max(0, int(max_entries))
        self.max_total_tokens = max(0, int(max_total_tokens))
        self.max_bytes = None if max_bytes is None else max(0, int(max_bytes))
        self.free_vram_fraction = float(free_vram_fraction)
        self.max_auto_bytes = int(max_auto_bytes)
        self.kv_quant = kv_quant
        self._store: OrderedDict[tuple[int, ...], LoopedPrefixEntry] = OrderedDict()
        self._total_tokens = 0
        self._total_bytes = 0
        self.hits = 0
        self.misses = 0

    @property
    def enabled(self) -> bool:
        return self.max_entries > 0 and self.max_total_tokens > 0 and (self.max_bytes is None or self.max_bytes > 0)

    def effective_max_bytes(self) -> int:
        if self.max_bytes is not None:
            return self.max_bytes
        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            return min(self.max_auto_bytes, int((free + self._total_bytes) * self.free_vram_fraction))
        return self.max_auto_bytes

    def sync(self, key: tuple[int, ...]) -> bool:
        """Recompute byte accounting after an entry grew; evict other LRU entries. Returns True if within budget."""
        self._total_bytes = sum(e.nbytes() for e in self._store.values())
        limit = self.effective_max_bytes()
        for k in list(self._store.keys()):
            if self._total_bytes <= limit:
                break
            if k == key:
                continue
            ev = self._store.pop(k)
            self._total_bytes -= ev.nbytes()
            self._total_tokens -= ev.prefix_len
        return self._total_bytes <= limit

    def evict(self, key: tuple[int, ...]) -> None:
        ev = self._store.pop(key, None)
        if ev is not None:
            self._total_tokens -= ev.prefix_len
            self._total_bytes = sum(e.nbytes() for e in self._store.values())

    def get(self, key: tuple[int, ...]) -> LoopedPrefixEntry | None:
        if not self.enabled:
            return None
        entry = self._store.get(key)
        if entry is not None:
            self._store.move_to_end(key)
            self.hits += 1
        else:
            self.misses += 1
        return entry

    def put(self, key: tuple[int, ...], entry: LoopedPrefixEntry) -> None:
        if not self.enabled or entry.prefix_len > self.max_total_tokens:
            return
        if key in self._store:
            old = self._store.pop(key)
            self._total_tokens -= old.prefix_len
        while self._store and (
            len(self._store) >= self.max_entries or self._total_tokens + entry.prefix_len > self.max_total_tokens
        ):
            _, ev = self._store.popitem(last=False)
            self._total_tokens -= ev.prefix_len
            del ev
        self._store[key] = entry
        self._total_tokens += entry.prefix_len
        self._total_bytes = sum(e.nbytes() for e in self._store.values())

    def clear(self) -> None:
        self._store.clear()
        self._total_tokens = 0
        self._total_bytes = 0

    def stats(self) -> dict[str, Any]:
        return {
            "entries": len(self._store),
            "cached_tokens": self._total_tokens,
            "max_total_tokens": self.max_total_tokens,
            "cached_bytes": int(self._total_bytes),
            "max_bytes": self.max_bytes,
            "kv_quant": self.kv_quant,
            "hits": self.hits,
            "misses": self.misses,
        }


class FoveaCodec:
    """State-first prompt formatter and batch collator for Ouro-2.6B."""

    def __init__(self, model_name: str = OURO_MODEL_ID, max_len: int = 8192, universal_facts: bool = True):
        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.pad_id = int(self.tok.pad_token_id)
        self.max_len = max_len
        self.universal_facts = universal_facts
        self.prefix_ids = self.tok.encode("<|im_start|>user\n", add_special_tokens=False)
        self.suffix_ids = self.tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        self.sym_ids = [self.tok.encode(s, add_special_tokens=False)[0] for s in SYMBOLS]

    def _truncate_state(self, s_ids: list[int], room: int) -> list[int]:
        if len(s_ids) <= room:
            return s_ids
        head = int(room * 0.75)
        tail = room - head
        return s_ids[:head] + (s_ids[-tail:] if tail > 0 else [])

    def encode_split_with_meta(
        self, rec: dict[str, Any], *, max_len: int | None = None
    ) -> tuple[list[int], list[int], list[str], bool, int, bool]:
        """Like `encode_split` but also returns `(original_tokens, truncated)` for honest telemetry."""
        ml = self.max_len if max_len is None else max_len
        st = "Context:\n" + render_state(rec["state"])
        blk = extract_facts(rec["state"], universal=self.universal_facts)
        facts_used = bool(blk)
        if blk:
            st = st + "\n" + blk

        ins, opts = question_parts(rec)
        opts = opts[: len(SYMBOLS)]
        q_facts = extract_question_facts(rec["state"], ins, universal=self.universal_facts)
        lines: list[str] = []
        if q_facts:
            lines.append(f"\n{q_facts}")
            facts_used = True
        lines.append(f"\n\nQuestion: {ins}\nOptions:")
        for i, (k, d) in enumerate(opts):
            desc = f"{k}: {d}" if (d and d.lower() != k.lower() and not d.startswith("option ")) else k
            lines.append(f"{SYMBOLS[i]}. {desc}")
        lines.append("\nRespond with only the single option letter or digit.")

        s_ids = self.tok.encode(st, add_special_tokens=False)
        t_ids = self.tok.encode("\n".join(lines), add_special_tokens=False)
        room = max(16, ml - len(self.prefix_ids) - len(self.suffix_ids) - len(t_ids))
        truncated = len(s_ids) > room
        original_tokens = len(self.prefix_ids) + len(s_ids) + len(t_ids) + len(self.suffix_ids)
        prefix = self.prefix_ids + self._truncate_state(s_ids, room)
        tail = t_ids + self.suffix_ids
        return prefix, tail, [k for k, _ in opts], facts_used, original_tokens, truncated

    def encode_split(self, rec: dict[str, Any], *, max_len: int | None = None) -> tuple[list[int], list[int], list[str], bool]:
        """Split prompt into `(prefix_ids, tail_ids, labels, facts_used)` for exact prefix caching."""
        prefix, tail, labels, facts_used, _, _ = self.encode_split_with_meta(rec, max_len=max_len)
        return prefix, tail, labels, facts_used

    def encode_record(self, rec: dict[str, Any], *, max_len: int | None = None) -> tuple[list[int], list[str], bool]:
        prefix, tail, labels, facts_used = self.encode_split(rec, max_len=max_len)
        return prefix + tail, labels, facts_used

    def collate(self, items: list[dict[str, Any]], device: str = "cuda") -> dict[str, torch.Tensor]:
        bsz = len(items)
        max_l = max(len(it["ids"]) for it in items)
        max_k = max(it["n_options"] for it in items)
        input_ids = torch.full((bsz, max_l), self.pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_l), dtype=torch.long)
        last_pos = torch.zeros(bsz, dtype=torch.long)
        opt_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
        targets = torch.zeros((bsz, max_k), dtype=torch.float32)
        qtypes = torch.zeros(bsz, dtype=torch.long)

        for b, it in enumerate(items):
            n = len(it["ids"])
            input_ids[b, :n] = torch.tensor(it["ids"], dtype=torch.long)
            attn_mask[b, :n] = 1
            last_pos[b] = n - 1
            k = it["n_options"]
            opt_mask[b, :k] = True
            targets[b, :k] = torch.tensor(it["target"], dtype=torch.float32)
            qtypes[b] = int(it["qtype"])

        return {
            "input_ids": input_ids.to(device),
            "attention_mask": attn_mask.to(device),
            "last_pos": last_pos.to(device),
            "opt_mask": opt_mask.to(device),
            "targets": targets.to(device),
            "qtypes": qtypes.to(device),
        }


def load_ouro_causal_lm(model_name: str = OURO_MODEL_ID) -> nn.Module:
    """Load ByteDance/Ouro-2.6B in bf16 on CPU with transformers 4.5x/5.x compatibility shim."""
    if "default" not in ROPE_INIT_FUNCTIONS:
        def _default_rope_init(config, device=None, seq_len=None, **kwargs):
            base = float(getattr(config, "rope_theta", 1000000.0))
            partial = float(getattr(config, "partial_rotary_factor", 1.0))
            head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
            dim = int(head_dim * partial)
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float32) / dim))
            return inv_freq, 1.0

        ROPE_INIT_FUNCTIONS["default"] = _default_rope_init

    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    cfg.use_cache = False
    cfg._attn_implementation = "sdpa"
    if not hasattr(cfg, "pad_token_id") or cfg.pad_token_id is None:
        cfg.pad_token_id = 0
    cls = get_class_from_dynamic_module("modeling_ouro.OuroForCausalLM", model_name)
    if isinstance(getattr(cls, "_tied_weights_keys", None), list):
        cls._tied_weights_keys = {}
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, config=cfg, trust_remote_code=True, dtype=torch.bfloat16,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, config=cfg, trust_remote_code=True, torch_dtype=torch.bfloat16,
        )
    return model


def _resolve_adapter_dir(adapter_dir: str | Path, revision: str | None = None) -> Path:
    """Resolve a local adapter directory or download a Hugging Face Hub repo snapshot."""
    p = Path(adapter_dir)
    if p.is_dir():
        return p
    s = str(adapter_dir)
    if "/" in s and not s.startswith(("/", ".", "~")):
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(repo_id=s, revision=revision)
        return Path(local_dir)
    raise FileNotFoundError(f"Adapter directory not found locally and not a valid Hub repo ID: {adapter_dir!r}")


class _ChunkedMLP(nn.Module):
    """Exact position-wise MLP wrapper that bounds activation peaks on long prompts (inference only)."""

    def __init__(self, mlp: nn.Module, chunk_size: int = 4096):
        super().__init__()
        self.mlp = mlp
        self.chunk_size = max(1, int(chunk_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] <= self.chunk_size or torch.is_grad_enabled():
            return self.mlp(x)
        c = self.chunk_size
        return torch.cat([self.mlp(x[:, i : i + c, :]) for i in range(0, x.shape[1], c)], dim=1)


def _install_chunked_mlp(base_m: Any, chunk_size: int = 4096) -> int:
    n = 0
    for layer in base_m.layers:
        if not isinstance(layer.mlp, _ChunkedMLP):
            layer.mlp = _ChunkedMLP(layer.mlp, chunk_size)
            n += 1
    return n


def _exit_decision(
    lg: torch.Tensor,
    gt: torch.Tensor,
    current_ut: int,
    early_exit_conf: float | None,
    early_exit_temp: float | list[float],
    early_exit_gate_thr: float | None,
    stability_kl: float | None,
    require_same_argmax: bool,
    prev_p: torch.Tensor | None,
) -> tuple[str | None, torch.Tensor | None]:
    """Decide whether to stop looping after `current_ut`. Returns `(exit_reason | None, p_current)`."""
    if early_exit_conf is not None:
        t_u = (
            float(early_exit_temp[current_ut])
            if isinstance(early_exit_temp, (list, tuple))
            else float(early_exit_temp)
        )
        p = F.softmax(lg[0].float() / max(t_u, 1e-3), dim=-1)
        if float(p.max().item()) >= early_exit_conf:
            if current_ut == 0 or stability_kl is None or prev_p is None:
                return "confidence_threshold", p
            same = (not require_same_argmax) or int(p.argmax().item()) == int(prev_p.argmax().item())
            kl = float((p * (p.clamp(min=1e-12).log() - prev_p.clamp(min=1e-12).log())).sum().item())
            if same and kl <= stability_kl:
                return "confidence_stability", p
        return None, p
    if early_exit_gate_thr is not None and float(torch.sigmoid(gt[0]).item()) >= early_exit_gate_thr:
        return "early_exit_gate", None
    return None, None


class FoveaModel(nn.Module):
    """0-output-token adaptive-depth looped decision model over ByteDance/Ouro-2.6B."""

    def __init__(
        self,
        model_name: str = OURO_MODEL_ID,
        *,
        use_lora: bool = True,
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.05,
        train_gate: bool = False,
        device: str = "cuda",
    ):
        super().__init__()
        self.model_name = model_name
        self.use_lora = use_lora
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self._fp8_layers = 0

        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        sym_ids = [tok.encode(s, add_special_tokens=False)[0] for s in SYMBOLS]

        base = load_ouro_causal_lm(model_name)
        base_rows = base.lm_head.weight.detach()[sym_ids].float().clone()
        self.opt_head = nn.Parameter(base_rows)
        ouro_model = base.model
        del base

        if use_lora:
            for p in ouro_model.parameters():
                p.requires_grad_(False)
            lcfg = LoraConfig(
                r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                bias="none", target_modules=OURO_LORA_TARGETS,
            )
            self.backbone: nn.Module = get_peft_model(ouro_model, lcfg)
            self._merged = False
            if train_gate:
                for p in self._ouro_model.early_exit_gate.parameters():
                    p.data = p.data.float()
                    p.requires_grad_(True)
        else:
            self.backbone = ouro_model
            self._merged = True

        self.to(device)

    @property
    def _ouro_model(self) -> Any:
        if isinstance(self.backbone, PeftModel):
            return self.backbone.base_model.model
        return self.backbone

    def _run_chunk(
        self,
        layers: Any,
        h: torch.Tensor,
        causal_mask: Any,
        position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        current_ut: int,
        past_key_value: Any = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        for layer in layers:
            h = layer(
                h,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                use_cache=use_cache,
                cache_position=position_ids[0],
                position_embeddings=position_embeddings,
                current_ut=current_ut,
            )
        return h

    def _make_causal_mask(
        self,
        base_m: Any,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        past_key_values: Any = None,
    ) -> Any:
        try:
            return create_causal_mask(
                config=base_m.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=past_key_values,
                position_ids=position_ids,
            )
        except TypeError:
            return create_causal_mask(
                config=base_m.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )

    def forward_ut(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        last_pos: torch.Tensor,
        *,
        k_ut: int = 4,
        n_options: int | None = None,
        use_ckpt: bool = False,
        ckpt_chunk_size: int = 6,
        bptt_steps: int | None = None,
        early_exit_conf: float | None = None,
        early_exit_temp: float | list[float] = 1.0,
        early_exit_gate_thr: float | None = None,
        early_exit_stability_kl: float | None = None,
        early_exit_require_same_argmax: bool = True,
    ) -> dict[str, Any]:
        """Run 1..k_ut native Universal Transformer loops with optional true dynamic early exit (batch=1)."""
        base_m = self._ouro_model
        dev = input_ids.device
        bsz, seq_len = input_ids.shape
        if attention_mask is not None and bsz == 1 and bool(attention_mask.all()):
            attention_mask = None
        head_w = self.opt_head if n_options is None else self.opt_head[:n_options]
        prev_p: torch.Tensor | None = None

        with torch.autocast("cuda", dtype=torch.bfloat16):
            inputs_embeds = base_m.embed_tokens(input_ids)
            position_ids = torch.arange(seq_len, device=dev).unsqueeze(0).expand(bsz, -1)
            causal_mask = self._make_causal_mask(base_m, inputs_embeds, attention_mask, position_ids)
            position_embeddings = base_m.rotary_emb(inputs_embeds, position_ids)

            h = inputs_embeds
            logits_steps: list[torch.Tensor] = []
            gate_steps: list[torch.Tensor] = []
            exit_reason = "max_loops"
            batch_idx = torch.arange(bsz, device=dev)
            n_layers = len(base_m.layers)
            chunk_sz = max(1, int(ckpt_chunk_size))

            for current_ut in range(k_ut):
                grad_this = torch.is_grad_enabled() and (bptt_steps is None or current_ut >= (k_ut - bptt_steps))
                if torch.is_grad_enabled() and not grad_this:
                    with torch.no_grad():
                        h = self._run_chunk(base_m.layers, h, causal_mask, position_ids, position_embeddings, current_ut)
                        h = base_m.norm(h)
                        h_last = h[batch_idx, last_pos, :]
                        lg = F.linear(h_last.float(), head_w).float()
                        gt = base_m.early_exit_gate(h_last.to(base_m.early_exit_gate.weight.dtype)).float().squeeze(-1)
                    h = h.detach()
                    logits_steps.append(lg)
                    gate_steps.append(gt)
                    continue

                if use_ckpt and grad_this:
                    for start in range(0, n_layers, chunk_sz):
                        chunk = base_m.layers[start : start + chunk_sz]
                        h = checkpoint(
                            lambda hs, _ch=chunk, _ut=current_ut: self._run_chunk(
                                _ch, hs, causal_mask, position_ids, position_embeddings, _ut,
                            ),
                            h,
                            use_reentrant=False,
                        )
                else:
                    h = self._run_chunk(base_m.layers, h, causal_mask, position_ids, position_embeddings, current_ut)

                h = base_m.norm(h)
                h_last = h[batch_idx, last_pos, :]
                lg = F.linear(h_last.float(), head_w).float()
                gt = base_m.early_exit_gate(h_last.to(base_m.early_exit_gate.weight.dtype)).float().squeeze(-1)
                logits_steps.append(lg)
                gate_steps.append(gt)

                if not torch.is_grad_enabled() and bsz == 1 and current_ut < k_ut - 1:
                    reason, prev_p = _exit_decision(
                        lg, gt, current_ut, early_exit_conf, early_exit_temp, early_exit_gate_thr,
                        early_exit_stability_kl, early_exit_require_same_argmax, prev_p,
                    )
                    if reason is not None:
                        exit_reason = reason
                        break

        return {
            "logits_steps": logits_steps,
            "gate_steps": gate_steps,
            "steps_used": len(logits_steps),
            "exit_reason": exit_reason,
        }

    @torch.no_grad()
    def forward_ut_cached(
        self,
        prefix_ids: list[int],
        tail_ids: list[int],
        cache: LoopedPrefixCache,
        *,
        k_ut: int = 4,
        n_options: int | None = None,
        early_exit_conf: float | None = None,
        early_exit_temp: float | list[float] = 1.0,
        early_exit_gate_thr: float | None = None,
        early_exit_stability_kl: float | None = None,
        early_exit_require_same_argmax: bool = True,
    ) -> dict[str, Any]:
        """Run 1..k_ut loops reusing lazily cached per-loop KV states for `prefix_ids` (batch=1)."""
        base_m = self._ouro_model
        dev = self.opt_head.device
        n_layers = len(base_m.layers)
        head_w = self.opt_head if n_options is None else self.opt_head[:n_options]
        prev_p: torch.Tensor | None = None
        oversized = False

        key = tuple(prefix_ids)
        entry = cache.get(key)
        cache_hit = entry is not None

        with torch.autocast("cuda", dtype=torch.bfloat16):
            p_len = len(prefix_ids)
            t_len = len(tail_ids)

            if entry is None:
                p_t = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
                p_emb = base_m.embed_tokens(p_t)
                entry = LoopedPrefixEntry(prefix_len=p_len, h_in=p_emb)
                cache.put(key, entry)

            p_pos = torch.arange(p_len, device=dev).unsqueeze(0)
            p_rope = base_m.rotary_emb(entry.h_in, p_pos)
            p_mask = self._make_causal_mask(base_m, entry.h_in, None, p_pos)

            t_t = torch.tensor([tail_ids], dtype=torch.long, device=dev)
            h_tail = base_m.embed_tokens(t_t)
            t_pos = torch.arange(p_len, p_len + t_len, device=dev).unsqueeze(0)
            t_rope = base_m.rotary_emb(h_tail, t_pos)
            # Exact causal mask for tail queries [p_len .. p_len+t_len-1] over keys [0 .. p_len+t_len-1]
            q_idx = torch.arange(p_len, p_len + t_len, device=dev)[:, None]
            k_idx = torch.arange(p_len + t_len, device=dev)[None, :]
            t_mask = torch.where(k_idx <= q_idx, 0.0, float("-inf")).to(dtype=torch.bfloat16)[None, None, :, :]

            logits_steps: list[torch.Tensor] = []
            gate_steps: list[torch.Tensor] = []
            exit_reason = "max_loops"

            for current_ut in range(k_ut):
                # Lazily compute and cache prefix KV for this UT loop if not yet populated
                if current_ut >= len(entry.kv_per_ut):
                    w_cache = _OuroWriteCache(n_layers=n_layers, ut_idx=current_ut, kv_quant=cache.kv_quant)
                    h_p = self._run_chunk(
                        base_m.layers, entry.h_in, p_mask, p_pos, p_rope,
                        current_ut, past_key_value=w_cache, use_cache=True,
                    )
                    entry.h_in = base_m.norm(h_p).detach()
                    entry.kv_per_ut.append([kv for kv in w_cache.kv if kv is not None])
                    if not cache.sync(key):
                        oversized = True

                ro_cache = _OuroReadOnlyPrefixCache(entry.kv_per_ut[current_ut], n_layers=n_layers, ut_idx=current_ut)
                h_tail = self._run_chunk(
                    base_m.layers, h_tail, t_mask, t_pos, t_rope,
                    current_ut, past_key_value=ro_cache, use_cache=True,
                )
                h_tail = base_m.norm(h_tail)
                h_last = h_tail[:, -1, :]
                lg = F.linear(h_last.float(), head_w).float()
                gt = base_m.early_exit_gate(h_last.to(base_m.early_exit_gate.weight.dtype)).float().squeeze(-1)
                logits_steps.append(lg)
                gate_steps.append(gt)

                if current_ut < k_ut - 1:
                    reason, prev_p = _exit_decision(
                        lg, gt, current_ut, early_exit_conf, early_exit_temp, early_exit_gate_thr,
                        early_exit_stability_kl, early_exit_require_same_argmax, prev_p,
                    )
                    if reason is not None:
                        exit_reason = reason
                        break

        if oversized:
            cache.evict(key)

        return {
            "logits_steps": logits_steps,
            "gate_steps": gate_steps,
            "steps_used": len(logits_steps),
            "exit_reason": exit_reason,
            "prefix_cache_hit": cache_hit,
        }

    def save_adapter(self, out_dir: str | Path, extra_cfg: dict[str, Any] | None = None) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        if isinstance(self.backbone, PeftModel):
            self.backbone.save_pretrained(str(d))
        torch.save(self.opt_head.detach().float().cpu(), d / "opt_head.pt")
        gate_sd = {k: v.detach().float().cpu() for k, v in self._ouro_model.early_exit_gate.state_dict().items()}
        torch.save(gate_sd, d / "early_exit_gate.pt")
        cfg = {
            "model_name": self.model_name,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            **(extra_cfg or {}),
        }
        (d / "ouro_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    @classmethod
    def load_adapter(
        cls,
        adapter_dir: str | Path,
        *,
        revision: str | None = None,
        device: str = "cuda",
        merge: bool = True,
        fp8: bool = False,
        trainable: bool = False,
        train_gate: bool = False,
        mlp_chunk_size: int = 4096,
    ) -> "FoveaModel":
        d = _resolve_adapter_dir(adapter_dir, revision=revision)
        cfg = json.loads((d / "ouro_config.json").read_text(encoding="utf-8"))
        model_name = cfg.get("model_name", OURO_MODEL_ID)
        inst = cls.__new__(cls)
        nn.Module.__init__(inst)
        inst.model_name = model_name
        inst.use_lora = True
        inst.lora_r = int(cfg.get("lora_r", 32))
        inst.lora_alpha = int(cfg.get("lora_alpha", 64))
        inst._fp8_layers = 0

        base = load_ouro_causal_lm(model_name)
        ouro_model = base.model
        del base
        opt_rows = torch.load(d / "opt_head.pt", map_location="cpu", weights_only=True).float()
        inst.opt_head = nn.Parameter(opt_rows, requires_grad=trainable)

        gate_pt = d / "early_exit_gate.pt"
        if gate_pt.exists():
            gate_sd = torch.load(gate_pt, map_location="cpu", weights_only=True)
            ouro_model.early_exit_gate.load_state_dict({k: v.to(torch.bfloat16) for k, v in gate_sd.items()})

        if trainable:
            for p in ouro_model.parameters():
                p.requires_grad_(False)
            peft_m = PeftModel.from_pretrained(ouro_model, str(d), is_trainable=True)
            for n, p in peft_m.named_parameters():
                if "lora_" in n:
                    p.data = p.data.float()
                    p.requires_grad_(True)
            if train_gate:
                for p in ouro_model.early_exit_gate.parameters():
                    p.data = p.data.float()
                    p.requires_grad_(True)
            inst.backbone = peft_m
            inst._merged = False
            inst.to(device)
            inst.train()
            return inst

        peft_m = PeftModel.from_pretrained(ouro_model, str(d), is_trainable=False)
        if merge:
            # Merge on CPU first so FP8 never allocates 5 GB of bf16 weights on GPU
            merged = peft_m.merge_and_unload()
            inst.backbone = merged
            inst._merged = True
            if fp8 and is_fp8_supported(device):
                inst.opt_head = nn.Parameter(inst.opt_head.data.to(device), requires_grad=False)
                merged.embed_tokens.to(device)
                merged.norm.to(device)
                merged.rotary_emb.to(device)
                merged.early_exit_gate.to(device)
                replaced = 0
                for layer in merged.layers:
                    replaced += quantize_linear_fp8(layer)
                    layer.to(device)
                inst._fp8_layers = replaced
                gc.collect()
                torch.cuda.empty_cache()
            else:
                inst.to(device)
            if mlp_chunk_size and mlp_chunk_size > 0:
                _install_chunked_mlp(merged, mlp_chunk_size)
        else:
            inst.backbone = peft_m
            inst._merged = False
            inst.to(device)
        inst.eval()
        return inst
