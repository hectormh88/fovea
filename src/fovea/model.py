"""Adaptive-depth looped decision model over ByteDance/Ouro-2.6B with native dynamic early exit."""
from __future__ import annotations

import json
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
from .fp8 import is_fp8_supported, quantize_linear_fp8
from .types import question_parts, render_state

SYMBOLS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + list("123456")
OURO_MODEL_ID = "ByteDance/Ouro-2.6B"
OURO_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class FoveaCodec:
    """State-first prompt formatter and batch collator for Ouro-2.6B."""

    def __init__(self, model_name: str = OURO_MODEL_ID, max_len: int = 4096, universal_facts: bool = True):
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

    def encode_record(self, rec: dict[str, Any], *, max_len: int | None = None) -> tuple[list[int], list[str], bool]:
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
        ids = self.prefix_ids + self._truncate_state(s_ids, room) + t_ids + self.suffix_ids
        return ids, [k for k, _ in opts], facts_used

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
    """Load ByteDance/Ouro-2.6B in bf16 with transformers 4.5x/5.x compatibility shim."""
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
            model_name,
            config=cfg,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            config=cfg,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
    return model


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
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                target_modules=OURO_LORA_TARGETS,
            )
            self.backbone: nn.Module = get_peft_model(ouro_model, lcfg)
            self._merged = False
        else:
            self.backbone = ouro_model
            self._merged = True

        self.to(device)

    @property
    def _ouro_model(self) -> Any:
        if isinstance(self.backbone, PeftModel):
            return self.backbone.base_model.model
        return self.backbone

    def merge_for_inference(self, *, fp8: bool = False) -> int:
        if isinstance(self.backbone, PeftModel):
            self.backbone = self.backbone.merge_and_unload()
            self._merged = True
        replaced = 0
        if fp8 and is_fp8_supported(self.opt_head.device):
            replaced = quantize_linear_fp8(self.backbone.layers)
        self._fp8_layers = replaced
        self.eval()
        return replaced

    def _run_chunk(
        self,
        layers: Any,
        h: torch.Tensor,
        causal_mask: Any,
        position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        current_ut: int,
    ) -> torch.Tensor:
        for layer in layers:
            h = layer(
                h,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=None,
                use_cache=False,
                cache_position=position_ids[0],
                position_embeddings=position_embeddings,
                current_ut=current_ut,
            )
        return h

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
    ) -> dict[str, Any]:
        """Run 1..k_ut native Universal Transformer loops with optional true dynamic early exit (batch=1)."""
        base_m = self._ouro_model
        dev = input_ids.device
        bsz, seq_len = input_ids.shape
        head_w = self.opt_head if n_options is None else self.opt_head[:n_options]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            inputs_embeds = base_m.embed_tokens(input_ids)
            position_ids = torch.arange(seq_len, device=dev).unsqueeze(0).expand(bsz, -1)
            try:
                causal_mask = create_causal_mask(
                    config=base_m.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    cache=None,
                    position_ids=position_ids,
                )
            except TypeError:
                causal_mask = create_causal_mask(
                    config=base_m.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    past_key_values=None,
                    position_ids=position_ids,
                )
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
                        gt = base_m.early_exit_gate(h_last).float().squeeze(-1)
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
                gt = base_m.early_exit_gate(h_last).float().squeeze(-1)
                logits_steps.append(lg)
                gate_steps.append(gt)

                # True dynamic early exit for batch=1 inference (skips remaining UT loops!)
                if not torch.is_grad_enabled() and bsz == 1 and current_ut < k_ut - 1:
                    if early_exit_conf is not None:
                        t_u = (
                            float(early_exit_temp[current_ut])
                            if isinstance(early_exit_temp, (list, tuple))
                            else float(early_exit_temp)
                        )
                        p = F.softmax(lg[0] / max(t_u, 1e-3), dim=-1)
                        if float(p.max().item()) >= early_exit_conf:
                            exit_reason = "confidence_threshold"
                            break
                    elif early_exit_gate_thr is not None:
                        if float(torch.sigmoid(gt[0]).item()) >= early_exit_gate_thr:
                            exit_reason = "early_exit_gate"
                            break

        return {
            "logits_steps": logits_steps,
            "gate_steps": gate_steps,
            "steps_used": len(logits_steps),
            "exit_reason": exit_reason,
        }

    def save_adapter(self, out_dir: str | Path, extra_cfg: dict[str, Any] | None = None) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        if isinstance(self.backbone, PeftModel):
            self.backbone.save_pretrained(str(d))
        torch.save(self.opt_head.detach().float().cpu(), d / "opt_head.pt")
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
        device: str = "cuda",
        merge: bool = True,
        fp8: bool = False,
        trainable: bool = False,
    ) -> "FoveaModel":
        d = Path(adapter_dir)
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

        if trainable:
            for p in ouro_model.parameters():
                p.requires_grad_(False)
            peft_m = PeftModel.from_pretrained(ouro_model, str(d), is_trainable=True)
            for n, p in peft_m.named_parameters():
                if "lora_" in n:
                    p.data = p.data.float()
                    p.requires_grad_(True)
            inst.backbone = peft_m
            inst._merged = False
            inst.to(device)
            inst.train()
            return inst

        peft_m = PeftModel.from_pretrained(ouro_model, str(d), is_trainable=False)
        if merge:
            inst.backbone = peft_m.merge_and_unload()
            inst._merged = True
        else:
            inst.backbone = peft_m
            inst._merged = False
        inst.to(device)
        if fp8 and inst._merged and is_fp8_supported(device):
            inst._fp8_layers = quantize_linear_fp8(inst.backbone.layers)
        inst.eval()
        return inst
