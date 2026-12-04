"""Self-contained dataset I/O, calibration metrics (accuracy, ECE, NLL), and per-type/length temperature fitting."""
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


def effective_temperature(
    base_temp: float,
    input_tokens: int,
    *,
    length_alpha: float = 0.0,
    length_pivot: int = 512,
) -> float:
    """Smooth length-aware temperature scaling above `length_pivot` tokens."""
    if length_alpha <= 0.0 or input_tokens <= length_pivot:
        return max(float(base_temp), 1e-3)
    scale = 1.0 + float(length_alpha) * math.log1p(max(0, input_tokens - length_pivot) / 1024.0)
    return max(float(base_temp) * scale, 1e-3)


def compute_metrics(
    logits_list: list[list[float]],
    labels_list: list[list[str]],
    expected_list: list[str],
    *,
    temperature: float | list[float] = 1.0,
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute accuracy, Expected Calibration Error (ECE), and mean NLL."""
    n = len(logits_list)
    if n == 0:
        return {"acc": 0.0, "ece": 0.0, "nll": 0.0}

    confs = np.zeros(n, dtype=np.float64)
    correct = np.zeros(n, dtype=np.float64)
    nll_sum = 0.0
    is_seq = isinstance(temperature, (list, tuple, np.ndarray))

    for i, (lg, labs, exp) in enumerate(zip(logits_list, labels_list, expected_list)):
        t_i = float(temperature[i]) if is_seq else float(temperature)
        probs, pred, conf = calibrated_probs(np.asarray(lg, dtype=np.float64), labs, t_i)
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
    temps = grid or [round(0.40 + 0.05 * i, 2) for i in range(33)]
    best_t = 1.0
    best_nll = float("inf")
    for t in temps:
        m = compute_metrics(logits_list, labels_list, expected_list, temperature=t)
        if m["nll"] < best_nll:
            best_nll = m["nll"]
            best_t = t
    return best_t


def fit_calibration_on_dev(
    logits_by_ut: dict[int, list[list[float]]],
    labels_list: list[list[str]],
    expected_list: list[str],
    qtypes_list: list[str],
    lengths_list: list[int],
    *,
    length_pivot: int = 512,
) -> dict[str, Any]:
    """Fit per-loop global temps, per-type (choice/noul/score) temps, and length_alpha strictly on dev."""
    k_ut = max(logits_by_ut.keys())
    global_temps: dict[str, float] = {}
    for u in range(1, k_ut + 1):
        global_temps[f"ut{u}"] = fit_temperature_on_dev(logits_by_ut[u], labels_list, expected_list)

    per_type: dict[str, dict[str, float]] = {}
    for qt in ("choice", "noul", "score"):
        idx = [i for i, q in enumerate(qtypes_list) if q == qt]
        if len(idx) < 20:
            per_type[qt] = dict(global_temps)
            continue
        per_type[qt] = {}
        for u in range(1, k_ut + 1):
            lgs_q = [logits_by_ut[u][i] for i in idx]
            labs_q = [labels_list[i] for i in idx]
            exps_q = [expected_list[i] for i in idx]
            per_type[qt][f"ut{u}"] = fit_temperature_on_dev(lgs_q, labs_q, exps_q)

    # Fit length_alpha on final UT step minimizing NLL
    best_alpha = 0.0
    best_nll = float("inf")
    lgs_fin = logits_by_ut[k_ut]
    for alpha in [round(0.05 * i, 2) for i in range(11)]:  # 0.00 .. 0.50
        t_vec = [
            effective_temperature(per_type[qtypes_list[i]][f"ut{k_ut}"], lengths_list[i], length_alpha=alpha, length_pivot=length_pivot)
            for i in range(len(lgs_fin))
        ]
        m = compute_metrics(lgs_fin, labels_list, expected_list, temperature=t_vec)
        if m["nll"] < best_nll - 1e-6:
            best_nll = m["nll"]
            best_alpha = alpha

    return {
        "temperatures": global_temps,
        "per_type_temperatures": per_type,
        "length_alpha": best_alpha,
        "length_pivot": length_pivot,
    }
