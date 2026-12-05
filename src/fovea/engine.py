"""Thread-safe Fovea inference engine with adaptive-depth profiles, per-type length calibration, and prefix cache."""
from __future__ import annotations

import gc
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .metrics import effective_temperature
from .model import OURO_MODEL_ID, FoveaCodec, FoveaModel, LoopedPrefixCache, _resolve_adapter_dir
from .types import DecisionOutput, calibrated_probs, normalize_question

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "fovea-adaptive": {"max_loops": 4, "exit_threshold": "default", "stability_kl": "default"},
    "fovea-deep": {"max_loops": 4, "exit_threshold": None, "stability_kl": None},
    "fovea-fast": {"max_loops": 4, "exit_threshold": "fast", "stability_kl": None},
    "fovea-ut1": {"max_loops": 1, "exit_threshold": None, "stability_kl": None},
    "fovea-ut2": {"max_loops": 2, "exit_threshold": None, "stability_kl": None},
    "fovea-ut3": {"max_loops": 3, "exit_threshold": None, "stability_kl": None},
}


@dataclass
class FoveaConfig:
    adapter_dir: str = "weights/fovea-2.6b"
    adapter_revision: str | None = None
    calibration_path: str = "calibration.json"
    device: str = "cuda"
    max_len: int = 8192
    max_loops: int = 4
    exit_threshold: float | None = 0.95
    fast_exit_threshold: float = 0.85
    exit_gate_threshold: float | None = None
    fp8: bool = False
    universal_facts: bool = True
    default_profile: str = "fovea-adaptive"
    prefix_cache_size: int = 4
    prefix_cache_max_tokens: int = 16384
    prefix_cache_min_tokens: int = 128
    prefix_cache_mode: str = "multi"  # "multi" (only multi-question / explicit), "auto", "off"
    prefix_cache_max_mb: int | None = None  # None = auto (free-VRAM aware, <= 3 GiB); 0 disables
    kv_quant: str = "fp8"  # "fp8" | "bf16" storage for cached prefix KV
    mlp_chunk_size: int = 4096
    empty_cache_after_tokens: int = 4096
    stability_kl_max: float | None = 0.10
    per_type_exit_thresholds: dict[str, float] = field(default_factory=dict)


class Fovea:
    """Single-model adaptive-depth looped typed-decision engine."""

    def __init__(self, cfg: FoveaConfig | None = None):
        self.cfg = cfg or FoveaConfig()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

        self._lock = threading.Lock()
        self.temps: list[float] = [0.70, 0.75, 0.75, 0.75]
        self.per_type_temps: dict[str, list[float]] = {}
        self.length_alpha: float = 0.0
        self.length_pivot: int = 512
        self._resolved_adapter_dir = _resolve_adapter_dir(self.cfg.adapter_dir, revision=self.cfg.adapter_revision)
        self._load_calibration()

        self.model = FoveaModel.load_adapter(
            self._resolved_adapter_dir,
            device=self.cfg.device,
            merge=True,
            fp8=self.cfg.fp8,
            mlp_chunk_size=self.cfg.mlp_chunk_size,
        )
        self.codec = FoveaCodec(
            self.model.model_name,
            max_len=self.cfg.max_len,
            universal_facts=self.cfg.universal_facts,
        )
        cache_entries = 0 if self.cfg.prefix_cache_mode == "off" else self.cfg.prefix_cache_size
        self.prefix_cache = LoopedPrefixCache(
            max_entries=cache_entries,
            max_total_tokens=self.cfg.prefix_cache_max_tokens,
            max_bytes=None if self.cfg.prefix_cache_max_mb is None else int(self.cfg.prefix_cache_max_mb) * 1024 * 1024,
            kv_quant=self.cfg.kv_quant,
        )

    def _load_calibration(self) -> None:
        p = Path(self.cfg.calibration_path)
        if not p.exists():
            alt = self._resolved_adapter_dir / "calibration.json"
            if alt.exists():
                p = alt
            else:
                return
        data = json.loads(p.read_text(encoding="utf-8"))
        tmap = data.get("temperatures") or {}
        if tmap:
            self.temps = [float(tmap.get(f"ut{u}", 1.0)) for u in range(1, 5)]
        pt = data.get("per_type_temperatures") or {}
        for qt, qt_map in pt.items():
            if isinstance(qt_map, dict):
                self.per_type_temps[qt] = [float(qt_map.get(f"ut{u}", self.temps[u - 1])) for u in range(1, 5)]
        self.length_alpha = float(data.get("length_alpha", 0.0))
        self.length_pivot = int(data.get("length_pivot", 512))
        if self.cfg.exit_threshold is not None and "adaptive_exit_threshold" in data:
            self.cfg.exit_threshold = float(data["adaptive_exit_threshold"])
        if "fast_exit_threshold" in data:
            self.cfg.fast_exit_threshold = float(data["fast_exit_threshold"])
        if "adaptive_stability_kl_max" in data and self.cfg.stability_kl_max is not None:
            self.cfg.stability_kl_max = float(data["adaptive_stability_kl_max"])
        pte = data.get("per_type_exit_thresholds") or {}
        for qt, v in pte.items():
            self.cfg.per_type_exit_thresholds.setdefault(str(qt), float(v))

    def _temps_for_request(self, qtype: str, input_tokens: int, max_loops: int) -> list[float]:
        base = self.per_type_temps.get(qtype, self.temps)
        return [
            effective_temperature(
                base[min(u, len(base) - 1)],
                input_tokens,
                length_alpha=self.length_alpha,
                length_pivot=self.length_pivot,
            )
            for u in range(max_loops)
        ]

    def _resolve_profile(self, model: str | None) -> tuple[str, int, float | None, float | None]:
        name = model or self.cfg.default_profile
        if name not in MODEL_PROFILES:
            raise ValueError(f"Unknown model profile {name!r}. Valid profiles: {sorted(MODEL_PROFILES)}")
        spec = MODEL_PROFILES[name]
        max_loops = min(int(spec["max_loops"]), int(self.cfg.max_loops))
        thr_spec = spec["exit_threshold"]
        if thr_spec == "default":
            thr = self.cfg.exit_threshold
        elif thr_spec == "fast":
            thr = self.cfg.fast_exit_threshold
        else:
            thr = None
        kl_spec = spec.get("stability_kl")
        stab_kl = self.cfg.stability_kl_max if (kl_spec == "default" and thr is not None) else None
        return name, max_loops, thr, stab_kl

    def cache_stats(self) -> dict[str, Any]:
        return self.prefix_cache.stats()

    def _vram_mb(self) -> tuple[float, float]:
        if not (self.cfg.device.startswith("cuda") and torch.cuda.is_available()):
            return 0.0, 0.0
        return torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20

    @torch.no_grad()
    def decide(
        self,
        state: Any,
        question: dict[str, Any],
        *,
        labels: list[str] | None = None,
        model: str | None = None,
        use_prefix_cache: bool | None = None,
    ) -> DecisionOutput:
        profile_name, max_loops, exit_thr, stab_kl = self._resolve_profile(model)
        rec = normalize_question(state, question, labels=labels)
        qtype = rec["question"]["type"]
        prefix_ids, tail_ids, opt_labels, facts_used, original_tokens, truncated = self.codec.encode_split_with_meta(
            rec, max_len=self.cfg.max_len
        )
        total_tokens = len(prefix_ids) + len(tail_ids)
        temps_eff = self._temps_for_request(qtype, total_tokens, max_loops)

        if (
            MODEL_PROFILES[profile_name]["exit_threshold"] == "default"
            and exit_thr is not None
            and qtype in self.cfg.per_type_exit_thresholds
        ):
            exit_thr = float(self.cfg.per_type_exit_thresholds[qtype])

        cache_ok = (
            self.prefix_cache.enabled
            and len(prefix_ids) <= self.cfg.prefix_cache_max_tokens
            and len(tail_ids) > 0
        )
        if use_prefix_cache is True:
            allow_cache = cache_ok
        elif use_prefix_cache is False:
            allow_cache = False
        else:
            allow_cache = (
                cache_ok
                and self.cfg.prefix_cache_mode == "auto"
                and len(prefix_ids) >= self.cfg.prefix_cache_min_tokens
            )

        on_cuda = self.cfg.device.startswith("cuda") and torch.cuda.is_available()
        t0 = time.perf_counter()
        with self._lock:
            if on_cuda:
                torch.cuda.reset_peak_memory_stats()
            if allow_cache:
                out = self.model.forward_ut_cached(
                    prefix_ids,
                    tail_ids,
                    self.prefix_cache,
                    k_ut=max_loops,
                    n_options=len(opt_labels),
                    early_exit_conf=exit_thr,
                    early_exit_temp=temps_eff,
                    early_exit_gate_thr=self.cfg.exit_gate_threshold if exit_thr is None else None,
                    early_exit_stability_kl=stab_kl,
                )
                cache_hit = bool(out.get("prefix_cache_hit", False))
            else:
                ids = prefix_ids + tail_ids
                x = torch.tensor([ids], dtype=torch.long, device=self.cfg.device)
                lp = torch.tensor([len(ids) - 1], dtype=torch.long, device=self.cfg.device)
                out = self.model.forward_ut(
                    x,
                    None,
                    lp,
                    k_ut=max_loops,
                    n_options=len(opt_labels),
                    early_exit_conf=exit_thr,
                    early_exit_temp=temps_eff,
                    early_exit_gate_thr=self.cfg.exit_gate_threshold if exit_thr is None else None,
                    early_exit_stability_kl=stab_kl,
                )
                cache_hit = False
            peak_mb = 0.0
            if on_cuda:
                torch.cuda.synchronize()
                peak_mb = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                if (
                    total_tokens > self.cfg.empty_cache_after_tokens
                    and (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) > 512 * 2**20
                ):
                    torch.cuda.empty_cache()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        loops_used = int(out["steps_used"])
        logits_np = out["logits_steps"][-1][0].float().cpu().numpy()
        temp = temps_eff[min(loops_used - 1, len(temps_eff) - 1)]
        probs, label, conf = calibrated_probs(logits_np, opt_labels, temperature=temp)

        return DecisionOutput(
            label=label,
            confidence=conf,
            probabilities=probs,
            qtype=qtype,
            loops_used=loops_used,
            max_loops=max_loops,
            exit_reason=str(out["exit_reason"]),
            facts_used=facts_used,
            input_tokens=total_tokens,
            output_tokens=0,
            latency_ms=latency_ms,
            prefix_cache_hit=cache_hit,
            original_tokens=original_tokens,
            truncated=truncated,
            peak_vram_mb=peak_mb,
        )

    def decide_systemone(
        self,
        state: Any,
        questions: dict[str, dict[str, Any]],
        *,
        model: str | None = None,
        use_prefix_cache: bool | None = None,
    ) -> dict[str, Any]:
        if not isinstance(questions, dict) or not questions:
            raise ValueError("`questions` must be a non-empty object mapping question IDs to question specs")
        profile_name, max_loops, _, _ = self._resolve_profile(model)
        multi_q = len(questions) > 1

        answers: dict[str, Any] = {}
        loops_by_q: dict[str, int] = {}
        exit_by_q: dict[str, str] = {}
        trunc_by_q: dict[str, bool] = {}
        orig_by_q: dict[str, int] = {}
        cache_hits = 0
        total_in = 0
        total_ms = 0.0
        max_peak_mb = 0.0

        for qid, qspec in questions.items():
            res = self.decide(
                state, qspec, model=profile_name,
                use_prefix_cache=True if (multi_q and use_prefix_cache is not False) else use_prefix_cache,
            )
            answers[qid] = res.to_systemone_answer()
            loops_by_q[qid] = res.loops_used
            exit_by_q[qid] = res.exit_reason
            trunc_by_q[qid] = res.truncated
            orig_by_q[qid] = res.original_tokens
            cache_hits += int(res.prefix_cache_hit)
            total_in += res.input_tokens
            total_ms += res.latency_ms
            max_peak_mb = max(max_peak_mb, res.peak_vram_mb)

        return {
            "model": profile_name,
            "answers": answers,
            "usage": {"input_tokens": total_in, "output_tokens": 0},
            "metadata": {
                "backbone": OURO_MODEL_ID,
                "loops_used": loops_by_q,
                "max_loops": max_loops,
                "exit_reason": exit_by_q,
                "prefix_cache_hits": cache_hits,
                "latency_ms": round(total_ms, 2),
                "probs_source": "native",
                "truncated": trunc_by_q,
                "original_tokens": orig_by_q,
                "peak_vram_mb": max_peak_mb,
                "kv_cache_bytes": int(self.prefix_cache.stats()["cached_bytes"]),
            },
        }

    def close(self) -> None:
        if hasattr(self, "prefix_cache") and self.prefix_cache is not None:
            self.prefix_cache.clear()
        if hasattr(self, "model") and self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "Fovea":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
