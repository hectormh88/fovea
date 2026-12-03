"""Thread-safe Fovea inference engine with adaptive-depth routing profiles and per-loop calibration."""
from __future__ import annotations

import gc
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .model import OURO_MODEL_ID, FoveaCodec, FoveaModel
from .types import DecisionOutput, calibrated_probs, normalize_question

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "fovea-adaptive": {"max_loops": 4, "exit_threshold": "default"},
    "fovea-deep": {"max_loops": 4, "exit_threshold": None},
    "fovea-fast": {"max_loops": 4, "exit_threshold": "fast"},
    "fovea-ut1": {"max_loops": 1, "exit_threshold": None},
    "fovea-ut2": {"max_loops": 2, "exit_threshold": None},
    "fovea-ut3": {"max_loops": 3, "exit_threshold": None},
}


@dataclass
class FoveaConfig:
    adapter_dir: str = "weights/fovea-2.6b"
    calibration_path: str = "calibration.json"
    device: str = "cuda"
    max_len: int = 4096
    max_loops: int = 4
    exit_threshold: float | None = 0.95
    fast_exit_threshold: float = 0.85
    exit_gate_threshold: float | None = None
    fp8: bool = False
    universal_facts: bool = True
    default_profile: str = "fovea-adaptive"


class Fovea:
    """Single-model adaptive-depth looped typed-decision engine."""

    def __init__(self, cfg: FoveaConfig | None = None):
        self.cfg = cfg or FoveaConfig()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

        self._lock = threading.Lock()
        self.temps: list[float] = [0.70, 0.75, 0.75, 0.75]
        self._load_calibration()

        self.model = FoveaModel.load_adapter(
            self.cfg.adapter_dir,
            device=self.cfg.device,
            merge=True,
            fp8=self.cfg.fp8,
        )
        self.codec = FoveaCodec(
            self.model.model_name,
            max_len=self.cfg.max_len,
            universal_facts=self.cfg.universal_facts,
        )

    def _load_calibration(self) -> None:
        p = Path(self.cfg.calibration_path)
        if not p.exists():
            return
        data = json.loads(p.read_text(encoding="utf-8"))
        tmap = data.get("temperatures") or {}
        self.temps = [float(tmap.get(f"ut{u}", 1.0)) for u in range(1, 5)]
        if self.cfg.exit_threshold is not None and "adaptive_exit_threshold" in data:
            self.cfg.exit_threshold = float(data["adaptive_exit_threshold"])
        if "fast_exit_threshold" in data:
            self.cfg.fast_exit_threshold = float(data["fast_exit_threshold"])

    def _resolve_profile(self, model: str | None) -> tuple[str, int, float | None]:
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
        return name, max_loops, thr

    @torch.no_grad()
    def decide(
        self,
        state: Any,
        question: dict[str, Any],
        *,
        labels: list[str] | None = None,
        model: str | None = None,
    ) -> DecisionOutput:
        _, max_loops, exit_thr = self._resolve_profile(model)
        rec = normalize_question(state, question, labels=labels)
        ids, opt_labels, facts_used = self.codec.encode_record(rec, max_len=self.cfg.max_len)

        t0 = time.perf_counter()
        with self._lock:
            x = torch.tensor([ids], dtype=torch.long, device=self.cfg.device)
            m = torch.ones_like(x)
            lp = torch.tensor([len(ids) - 1], dtype=torch.long, device=self.cfg.device)
            out = self.model.forward_ut(
                x,
                m,
                lp,
                k_ut=max_loops,
                n_options=len(opt_labels),
                early_exit_conf=exit_thr,
                early_exit_temp=self.temps[:max_loops],
                early_exit_gate_thr=self.cfg.exit_gate_threshold if exit_thr is None else None,
            )
            if self.cfg.device.startswith("cuda"):
                torch.cuda.synchronize()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        loops_used = int(out["steps_used"])
        logits_np = out["logits_steps"][-1][0].float().cpu().numpy()
        temp = self.temps[min(loops_used - 1, len(self.temps) - 1)]
        probs, label, conf = calibrated_probs(logits_np, opt_labels, temperature=temp)

        return DecisionOutput(
            label=label,
            confidence=conf,
            probabilities=probs,
            qtype=rec["question"]["type"],
            loops_used=loops_used,
            max_loops=max_loops,
            exit_reason=str(out["exit_reason"]),
            facts_used=facts_used,
            input_tokens=len(ids),
            output_tokens=0,
            latency_ms=latency_ms,
        )

    def decide_systemone(
        self,
        state: Any,
        questions: dict[str, dict[str, Any]],
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(questions, dict) or not questions:
            raise ValueError("`questions` must be a non-empty object mapping question IDs to question specs")
        profile_name, max_loops, _ = self._resolve_profile(model)

        answers: dict[str, Any] = {}
        loops_by_q: dict[str, int] = {}
        exit_by_q: dict[str, str] = {}
        total_in = 0
        total_ms = 0.0

        for qid, qspec in questions.items():
            res = self.decide(state, qspec, model=profile_name)
            answers[qid] = res.to_systemone_answer()
            loops_by_q[qid] = res.loops_used
            exit_by_q[qid] = res.exit_reason
            total_in += res.input_tokens
            total_ms += res.latency_ms

        return {
            "model": profile_name,
            "answers": answers,
            "usage": {"input_tokens": total_in, "output_tokens": 0},
            "metadata": {
                "backbone": OURO_MODEL_ID,
                "loops_used": loops_by_q,
                "max_loops": max_loops,
                "exit_reason": exit_by_q,
                "latency_ms": round(total_ms, 2),
                "probs_source": "native",
            },
        }

    def close(self) -> None:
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
