"""Self-contained dataset I/O, calibration metrics (accuracy, ECE, NLL), and temperature fitting."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .types import calibrated_probs, normalize_question


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a `.jsonl` or `.jsonl.gz` file into a list of dicts."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw dataset record into canonical `{state, question, labels}` form."""
    return normalize_question(raw["state"], raw["question"], labels=raw.get("labels"))


def expected_index(raw: dict[str, Any], labels: list[str]) -> int:
    """Resolve the gold label index from a raw dataset record."""
    exp = raw.get("expected")
    if isinstance(exp, bool):
        exp = "yes" if exp else "no"
    exp_s = str(exp)
    if exp_s in labels:
        return labels.index(exp_s)
    low = exp_s.lower()
    if low in ("true", "1", "yes") and "yes" in labels:
        return labels.index("yes")
    if low in ("false", "0", "no") and "no" in labels:
        return labels.index("no")
    for i, lab in enumerate(labels):
        if lab.lower() == low:
            return i
    raise ValueError(f"Expected label {exp!r} not found in {labels!r}")


def compute_metrics(
    logits_list: list[list[float]],
    labels_list: list[list[str]],
    expected_list: list[str],
    *,
    temperature: float = 1.0,
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute accuracy, Expected Calibration Error (ECE), and mean NLL."""
    n = len(logits_list)
    if n == 0:
        return {"acc": 0.0, "ece": 0.0, "nll": 0.0}

    confs = np.zeros(n, dtype=np.float64)
    correct = np.zeros(n, dtype=np.float64)
    nll_sum = 0.0

    for i, (lg, labs, exp) in enumerate(zip(logits_list, labels_list, expected_list)):
        probs, pred, conf = calibrated_probs(np.asarray(lg, dtype=np.float64), labs, temperature)
        confs[i] = conf
        correct[i] = 1.0 if pred == exp else 0.0
        p_gold = max(float(probs.get(exp, 0.0)), 1e-12)
        nll_sum += -math.log(p_gold)

    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(confs[mask].mean()))

    return {
        "acc": float(correct.mean()),
        "ece": float(ece),
        "nll": float(nll_sum / n),
    }


def fit_temperature_on_dev(
    logits_list: list[list[float]],
    labels_list: list[list[str]],
    expected_list: list[str],
    *,
    grid: list[float] | None = None,
) -> float:
    """Grid-search NLL-optimal softmax temperature on a held-out validation split."""
    temps = grid or [round(0.40 + 0.05 * i, 2) for i in range(33)]  # 0.40 .. 2.00
    best_t = 1.0
    best_nll = float("inf")
    for t in temps:
        m = compute_metrics(logits_list, labels_list, expected_list, temperature=t)
        if m["nll"] < best_nll:
            best_nll = m["nll"]
            best_t = t
    return best_t
