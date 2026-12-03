#!/usr/bin/env python
"""Standalone evaluation script for Fovea (per-loop metrics, true dynamic early exit, and FP8)."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fovea.metrics import compute_metrics, expected_index, fit_temperature_on_dev, normalize_record, read_jsonl
from fovea.model import OURO_MODEL_ID, FoveaCodec, FoveaModel
from fovea.types import calibrated_probs


@torch.no_grad()
def evaluate_dataset(
    adapter_dir: Path,
    dataset_path: Path,
    *,
    k_ut: int = 4,
    temp_per_ut: dict[str, float] | None = None,
    fit_temps: bool = False,
    early_exit_conf: float | None = None,
    fp8: bool = False,
    out_json: Path | None = None,
) -> dict[str, Any]:
    torch.cuda.reset_peak_memory_stats()
    model = FoveaModel.load_adapter(adapter_dir, device="cuda", merge=True, fp8=fp8)
    codec = FoveaCodec(OURO_MODEL_ID, max_len=4096, universal_facts=True)
    raws = read_jsonl(dataset_path)

    logits_by_ut: dict[int, list[list[float]]] = {k: [] for k in range(1, k_ut + 1)}
    adapt_logits: list[list[float]] = []
    adapt_steps: list[int] = []
    adapt_lat_ms: list[float] = []
    fixed_lat_ms: list[float] = []
    labels_all: list[list[str]] = []
    exp_all: list[str] = []
    n_toks_all: list[int] = []
    tiers_all: list[str] = []

    t_default = (temp_per_ut or {}).get(f"ut{k_ut}", 1.0)
    t_exit_list = [(temp_per_ut or {}).get(f"ut{u}", t_default) for u in range(1, k_ut + 1)]

    if raws:
        ids0, labels0, _ = codec.encode_record(normalize_record(raws[0]), max_len=4096)
        x0 = torch.tensor([ids0], dtype=torch.long, device="cuda")
        m0 = torch.ones_like(x0)
        lp0 = torch.tensor([len(ids0) - 1], dtype=torch.long, device="cuda")
        for _ in range(2):
            _ = model.forward_ut(x0, m0, lp0, k_ut=k_ut, n_options=len(labels0))
        torch.cuda.synchronize()

    for raw in raws:
        rec = normalize_record(raw)
        ids, labels, _ = codec.encode_record(rec, max_len=4096)
        exp_canon = labels[expected_index(raw, labels)]
        x = torch.tensor([ids], dtype=torch.long, device="cuda")
        m = torch.ones_like(x)
        lp = torch.tensor([len(ids) - 1], dtype=torch.long, device="cuda")

        torch.cuda.synchronize()
        ts = time.perf_counter()
        out = model.forward_ut(x, m, lp, k_ut=k_ut, n_options=len(labels))
        torch.cuda.synchronize()
        fixed_lat_ms.append((time.perf_counter() - ts) * 1000.0)
        for u in range(k_ut):
            logits_by_ut[u + 1].append([float(v) for v in out["logits_steps"][u][0].float().cpu().numpy()])

        if early_exit_conf is not None and k_ut > 1:
            torch.cuda.synchronize()
            ta = time.perf_counter()
            out_a = model.forward_ut(
                x, m, lp, k_ut=k_ut, n_options=len(labels),
                early_exit_conf=early_exit_conf, early_exit_temp=t_exit_list,
            )
            torch.cuda.synchronize()
            adapt_lat_ms.append((time.perf_counter() - ta) * 1000.0)
            adapt_logits.append([float(v) for v in out_a["logits_steps"][-1][0].float().cpu().numpy()])
            adapt_steps.append(int(out_a["steps_used"]))

        labels_all.append(labels)
        exp_all.append(exp_canon)
        n_toks_all.append(len(ids))
        tiers_all.append(str(raw.get("tier", "")))

    fitted_temps: dict[str, float] = dict(temp_per_ut or {})
    if fit_temps:
        for u in range(1, k_ut + 1):
            fitted_temps[f"ut{u}"] = fit_temperature_on_dev(logits_by_ut[u], labels_all, exp_all)

    per_ut: dict[str, Any] = {}
    for u in range(1, k_ut + 1):
        tu = fitted_temps.get(f"ut{u}", 1.0)
        m_u = compute_metrics(logits_by_ut[u], labels_all, exp_all, temperature=tu)
        per_ut[f"ut{u}"] = {"acc": round(m_u["acc"] * 100, 2), "ece": round(m_u["ece"], 4), "nll": round(m_u["nll"], 4), "temp": tu}

    final_lgs = logits_by_ut[k_ut]
    t_fin = fitted_temps.get(f"ut{k_ut}", 1.0)
    long_idx = [j for j, nt in enumerate(n_toks_all) if nt > 1024]
    long_m = compute_metrics([final_lgs[j] for j in long_idx], [labels_all[j] for j in long_idx], [exp_all[j] for j in long_idx], temperature=t_fin) if long_idx else None

    ut1_to_final = {}
    if k_ut > 1:
        p1 = [labels_all[j][int(np.argmax(logits_by_ut[1][j]))] for j in range(len(raws))]
        pf = [labels_all[j][int(np.argmax(final_lgs[j]))] for j in range(len(raws))]
        fixed = sum(1 for j in range(len(raws)) if p1[j] != exp_all[j] and pf[j] == exp_all[j])
        broke = sum(1 for j in range(len(raws)) if p1[j] == exp_all[j] and pf[j] != exp_all[j])
        changed = sum(1 for j in range(len(raws)) if p1[j] != pf[j])
        ut1_to_final = {"fixed": fixed, "broke": broke, "net": fixed - broke, "changed_pct": round(changed / len(raws) * 100, 2)}

    tier_breakdown = {}
    if any(tiers_all):
        for tr in ("easy", "standard", "hard"):
            idx_t = [j for j, t in enumerate(tiers_all) if t == tr]
            if idx_t:
                mt = compute_metrics([final_lgs[j] for j in idx_t], [labels_all[j] for j in idx_t], [exp_all[j] for j in idx_t], temperature=t_fin)
                tier_breakdown[tr] = {"n": len(idx_t), "acc": round(mt["acc"] * 100, 2), "ece": round(mt["ece"], 4)}

    adapt_summary: dict[str, Any] = {}
    if adapt_logits:
        ma = compute_metrics(adapt_logits, labels_all, exp_all, temperature=t_fin)
        adapt_summary = {
            "thr_conf": early_exit_conf,
            "acc": round(ma["acc"] * 100, 2),
            "ece": round(ma["ece"], 4),
            "nll": round(ma["nll"], 4),
            "mean_ut_steps": round(float(np.mean(adapt_steps)), 2),
            "lat_p50_ms": round(float(np.percentile(adapt_lat_ms, 50)), 1),
            "lat_mean_ms": round(float(np.mean(adapt_lat_ms)), 1),
        }
    elif fit_temps and k_ut > 1:
        sweep = {}
        for thr in (0.75, 0.85, 0.90, 0.95):
            sel_lgs, sel_steps = [], []
            for j in range(len(raws)):
                chosen_u = k_ut
                for u in range(1, k_ut + 1):
                    _, _, cf = calibrated_probs(np.asarray(logits_by_ut[u][j]), labels_all[j], fitted_temps.get(f"ut{u}", 1.0))
                    if cf >= thr:
                        chosen_u = u
                        break
                sel_lgs.append(logits_by_ut[chosen_u][j])
                sel_steps.append(chosen_u)
            ms = compute_metrics(sel_lgs, labels_all, exp_all, temperature=t_fin)
            sweep[str(thr)] = {"acc": round(ms["acc"] * 100, 2), "ece": round(ms["ece"], 4), "mean_ut": round(float(np.mean(sel_steps)), 2)}
        adapt_summary = {"dev_sweep": sweep}

    res = {
        "adapter": str(adapter_dir),
        "dataset": str(dataset_path),
        "k_ut": k_ut,
        "fp8": fp8,
        "n": len(raws),
        "per_ut": per_ut,
        "ut1_to_final": ut1_to_final,
        "long_gt1024": {"n": len(long_idx), "acc": round(long_m["acc"] * 100, 2), "ece": round(long_m["ece"], 4)} if long_m else None,
        "tier_breakdown": tier_breakdown,
        "adaptive": adapt_summary,
        "latency_ms": {
            "fixed_p50": round(float(np.percentile(fixed_lat_ms, 50)), 1),
            "fixed_p95": round(float(np.percentile(fixed_lat_ms, 95)), 1),
            "fixed_mean": round(float(np.mean(fixed_lat_ms)), 1),
        },
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Evaluate Fovea on a typed-decision JSONL dataset")
    ap.add_argument("--adapter", default="weights/fovea-2.6b")
    ap.add_argument("--dataset-jsonl", required=True)
    ap.add_argument("--k-ut", type=int, default=4)
    ap.add_argument("--temps-json", default="calibration.json")
    ap.add_argument("--fit-temps", action="store_true")
    ap.add_argument("--early-exit-conf", type=float, default=None)
    ap.add_argument("--fp8", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    temps = None
    if args.temps_json and not args.fit_temps and Path(args.temps_json).exists():
        d = json.loads(Path(args.temps_json).read_text(encoding="utf-8"))
        if "temperatures" in d:
            temps = {k: float(v) for k, v in d["temperatures"].items()}
        elif "per_ut" in d:
            temps = {k: float(v["temp"]) for k, v in d["per_ut"].items()}

    res = evaluate_dataset(
        Path(args.adapter),
        Path(args.dataset_jsonl),
        k_ut=args.k_ut,
        temp_per_ut=temps,
        fit_temps=args.fit_temps,
        early_exit_conf=args.early_exit_conf,
        fp8=args.fp8,
        out_json=Path(args.out) if args.out else None,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
