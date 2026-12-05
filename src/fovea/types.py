"""Canonical typed-decision schemas, normalization, and exact-sum calibrated probabilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

TYPE_IDS = {"choice": 0, "score": 1, "noul": 2}
NOUL_FALSE = "no, the statement does not hold"
NOUL_TRUE = "yes, the statement holds"


@dataclass
class DecisionOutput:
    label: str
    confidence: float
    probabilities: dict[str, float]
    qtype: str
    loops_used: int
    max_loops: int
    exit_reason: str
    facts_used: bool
    input_tokens: int
    output_tokens: int
    latency_ms: float
    prefix_cache_hit: bool = False
    original_tokens: int = 0
    truncated: bool = False
    peak_vram_mb: float = 0.0

    def to_systemone_answer(self) -> dict[str, Any]:
        """Format answer strictly matching TypeSafe /v1/systemone and JevBench v1.5 contracts."""
        if self.qtype == "noul":
            p_yes = float(self.probabilities["yes"])
            return {
                "type": "noul",
                "noul": p_yes,
                "probabilities": {"no": round(1.0 - p_yes, 6), "yes": round(p_yes, 6)},
            }
        if self.qtype == "score":
            return {
                "type": "score",
                "score": int(self.label),
                "probabilities": self.probabilities,
            }
        return {
            "type": "choice",
            "choice": self.label,
            "probabilities": self.probabilities,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "type": self.qtype,
            "loops_used": self.loops_used,
            "max_loops": self.max_loops,
            "exit_reason": self.exit_reason,
            "facts_used": self.facts_used,
            "prefix_cache_hit": self.prefix_cache_hit,
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "original_tokens": self.original_tokens or self.input_tokens,
                "truncated": self.truncated,
            },
            "latency_ms": self.latency_ms,
            "peak_vram_mb": self.peak_vram_mb,
        }


def calibrated_probs(logits: np.ndarray, labels: list[str], temperature: float = 1.0) -> tuple[dict[str, float], str, float]:
    """Softmax with temperature scaling and exact-sum normalization (sum == 1.0 within 1e-6)."""
    t = max(float(temperature), 1e-3)
    x = np.asarray(logits, dtype=np.float64) / t
    x = x - np.max(x)
    e = np.exp(x)
    p = e / np.sum(e)

    # Lexicographic tie-break matching JevBench scoring.py
    order = sorted(range(len(labels)), key=lambda i: labels[i])
    best_i = max(order, key=lambda i: p[i])

    # Round to 6 decimals and adjust largest probability so exact sum == 1.0
    rounded = [round(float(v), 6) for v in p]
    diff = round(1.0 - sum(rounded), 6)
    rounded[best_i] = round(max(0.0, min(1.0, rounded[best_i] + diff)), 6)
    probs = {labels[i]: rounded[i] for i in range(len(labels))}
    return probs, labels[best_i], rounded[best_i]


def normalize_question(state: Any, question: dict[str, Any], labels: list[str] | None = None) -> dict[str, Any]:
    """Normalize incoming state + question into canonical internal record."""
    q = dict(question)
    qtype = q["type"]
    if qtype not in TYPE_IDS:
        raise ValueError(f"Unsupported question type: {qtype!r} (expected choice, noul, or score)")
    crit = q.get("criteria")
    if labels is None:
        if qtype == "noul":
            labels = ["no", "yes"]
            if not isinstance(crit, dict):
                q["criteria"] = {"false": NOUL_FALSE, "true": NOUL_TRUE}
        elif qtype == "score":
            if isinstance(crit, list):
                labels = [str(i) for i in range(len(crit))]
            elif isinstance(crit, dict):
                labels = [str(k) for k in crit.keys()]
            else:
                raise ValueError("score question requires `criteria` list or `labels`")
        elif isinstance(crit, dict):
            labels = [str(k) for k in crit.keys()]
        elif isinstance(crit, list):
            labels = [str(x) for x in crit]
            q["criteria"] = {str(x): "" for x in crit}
        else:
            raise ValueError("choice question requires `criteria` or `labels`")
    return {
        "state": state,
        "question": q,
        "labels": [str(x) for x in labels],
    }


def question_parts(rec: dict[str, Any]) -> tuple[str, list[tuple[str, str]]]:
    """Return (instructions, [(label, description), ...]) in canonical label order."""
    q = rec["question"]
    t = q["type"]
    crit = q.get("criteria")
    labels = list(rec.get("labels") or [])
    if t == "choice":
        if not labels:
            labels = list(crit.keys()) if isinstance(crit, dict) else []
        opts = [(k, str((crit or {}).get(k, "") or "")) for k in labels]
    elif t == "score":
        if isinstance(crit, list):
            opts = [(str(i), str(c)) for i, c in enumerate(crit)]
        elif isinstance(crit, dict):
            opts = [(str(k), str(crit.get(k, ""))) for k in labels]
        else:
            opts = [(str(k), "") for k in labels]
    else:
        c = crit if isinstance(crit, dict) else {}
        opts = [
            ("no", str(c.get("false") or NOUL_FALSE)),
            ("yes", str(c.get("true") or NOUL_TRUE)),
        ]
    opts = [(k, (d.strip() or f"option {k}")) for k, d in opts]
    return str(q.get("instructions", "")), opts


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if v is None:
        return "not specified"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def _flatten(obj: Any, prefix: str, out: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(obj, list):
        if obj and all(not isinstance(v, (dict, list)) for v in obj):
            out.append(f"{prefix}: " + "; ".join(_fmt(v) for v in obj))
        elif not obj:
            out.append(f"{prefix}: (none)")
        else:
            for i, v in enumerate(obj):
                _flatten(v, f"{prefix}[{i}]", out)
    else:
        out.append(f"{prefix}: {_fmt(obj)}")


def render_state(state: Any) -> str:
    """Render string or nested JSON state into readable text."""
    if isinstance(state, str):
        return state
    out: list[str] = []
    _flatten(state, "", out)
    return "\n".join(out)
