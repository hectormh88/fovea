#!/usr/bin/env python
"""Standalone evaluation script for Fovea (per-loop metrics, per-type/length calibration, adaptive early exit, and FP8)."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from fovea.metrics import (
    compute_metrics,
    effective_temperature,
    expected_index,
    fit_calibration_on_dev,
    normalize_record,
    read_jsonl,
)
from fovea.model import OURO_MODEL_ID, FoveaCodec, FoveaModel
from fovea.types import calibrated_probs


def _temps_vec_for_ut(
    u: int,
    qtypes_all: list[str],
    n_toks_all: list[int],
    cal: dict[str, Any],
) -> list[float]:
    g_temps = cal.get("temperatures") or {}
    pt_temps = cal.get("per_type_temperatures") or {}
    alpha = float(cal.get("length_alpha", 0.0))
    pivot = int(cal.get("length_pivot", 512))
    key = f"ut{u}"
    g_val = float(g_temps.get(key, 1.0))
    out: list[float] = []
    for qt, nt in zip(qtypes_all, n_toks_all):
        base = float((pt_temps.get(qt) or {}).get(key, g_val))
        out.append(effective_temperature(base, nt, length_alpha=alpha, length_pivot=pivot))
    return out


def _temps_for_example(qtype: str, n_toks: int, k_ut: int, cal: dict[str, Any]) -> list[float]:
    g_temps = cal.get("temperatures") or {}
    pt_temps = cal.get("per_type_temperatures") or {}
    alpha = float(cal.get("length_alpha", 0.0))
    pivot = int(cal.get("length_pivot", 512))
    out: list[float] = []
    for u in range(1, k_ut + 1):
        key = f"ut{u}"
        base = float((pt_temps.get(qtype) or {}).get(key, g_temps.get(key, 1.0)))
        out.append(effective_temperature(base, n_toks, length_alpha=alpha, length_pivot=pivot))
    return out


@torch.no_grad()
def evaluate_dataset(
    adapter_dir: Path,
    dataset_path: Path,
    *,
    k_ut: int = 4,
    calibration: dict[str, Any] | None = None,
    fit_temps: bool = False,
    early_exit_conf: float | None = None,
    early_exit_gate: float | None = None,
    adapt_latency_sample: int = 0,
    fp8: bool = False,
    write_calibration: Path | None = None,
    out_json: Path | None = None,
    max_len: int = 8192,
    stability_kl: float | None = None,
) -> dict[str, Any]:
    torch.cuda.reset_peak_memory_stats()
    model = FoveaModel.load_adapter(adapter_dir, device="cuda", merge=True, fp8=fp8)
    codec = FoveaCodec(OURO_MODEL_ID, max_len=max_len, universal_facts=True)
    raws = read_jsonl(dataset_path)

    cal: dict[str, Any] = dict(calibration or {})
    logits_by_ut: dict[int, list[list[float]]] = {k: [] for k in range(1, k_ut + 1)}
    gate_probs_by_ut: dict[int, list[float]] = {k: [] for k in range(1, k_ut + 1)}
    adapt_logits: list[list[float]] = []
    adapt_steps: list[int] = []
    adapt_temps_used: list[float] = []
    adapt_lat_ms: list[float] = []
    fixed_lat_ms: list[float] = []
    labels_all: list[list[str]] = []
    exp_all: list[str] = []
    qtypes_all: list[str] = []
    n_toks_all: list[int] = []
    tiers_all: list[str] = []
    families_all: list[str] = []

    lat_step = max(1, len(raws) // adapt_latency_sample) if adapt_latency_sample > 0 else 1

    if raws:
        ids0, labels0, _ = codec.encode_record(normalize_record(raws[0]), max_len=max_len)
        x0 = torch.tensor([ids0], dtype=torch.long, device="cuda")
        m0 = torch.ones_like(x0)
        lp0 = torch.tensor([len(ids0) - 1], dtype=torch.long, device="cuda")
        for _ in range(2):
            _ = model.forward_ut(x0, m0, lp0, k_ut=k_ut, n_options=len(labels0))
        torch.cuda.synchronize()

    t_start = time.perf_counter()
    for idx, raw in enumerate(raws, 1):
        rec = normalize_record(raw)
        qtype = str(rec["question"]["type"])
        ids, labels, _ = codec.encode_record(rec, max_len=max_len)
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
            gp = out.get("gate_steps")
            if gp and u < len(gp) and gp[u] is not None:
                gate_probs_by_ut[u + 1].append(float(torch.sigmoid(gp[u][0]).item()))
            else:
                gate_probs_by_ut[u + 1].append(0.0)

        if (early_exit_conf is not None or early_exit_gate is not None) and k_ut > 1:
            t_ex = _temps_for_example(qtype, len(ids), k_ut, cal)
            run_live = (adapt_latency_sample <= 0) or ((idx - 1) % lat_step == 0 and len(adapt_lat_ms) < adapt_latency_sample)
            if run_live:
                torch.cuda.synchronize()
                ta = time.perf_counter()
                out_a = model.forward_ut(
                    x, m, lp, k_ut=k_ut, n_options=len(labels),
                    early_exit_conf=early_exit_conf,
                    early_exit_temp=t_ex,
                    early_exit_gate_thr=early_exit_gate,
                    early_exit_stability_kl=stability_kl,
                )
                torch.cuda.synchronize()
                adapt_lat_ms.append((time.perf_counter() - ta) * 1000.0)
                steps_u = int(out_a["steps_used"])
                adapt_logits.append([float(v) for v in out_a["logits_steps"][-1][0].float().cpu().numpy()])
            else:
                chosen_u = k_ut
                prev_pp = None
                for u in range(k_ut - 1):
                    if early_exit_conf is not None:
                        p_u = F.softmax(out["logits_steps"][u][0].float() / max(float(t_ex[u]), 1e-3), dim=-1)
                        if float(p_u.max().item()) >= early_exit_conf:
                            if u == 0 or stability_kl is None or prev_pp is None:
                                chosen_u = u + 1
                                break
                            kl_u = float((p_u * (p_u.clamp(min=1e-12).log() - prev_pp.clamp(min=1e-12).log())).sum().item())
                            if int(p_u.argmax().item()) == int(prev_pp.argmax().item()) and kl_u <= stability_kl:
                                chosen_u = u + 1
                                break
                        prev_pp = p_u
                    elif early_exit_gate is not None:
                        if gate_probs_by_ut[u + 1][-1] >= early_exit_gate:
                            chosen_u = u + 1
                            break
                steps_u = chosen_u
                adapt_logits.append(logits_by_ut[chosen_u][-1])
            adapt_steps.append(steps_u)
            adapt_temps_used.append(t_ex[min(steps_u - 1, len(t_ex) - 1)])

        labels_all.append(labels)
        exp_all.append(exp_canon)
        qtypes_all.append(qtype)
        n_toks_all.append(len(ids))
        tiers_all.append(str(raw.get("tier", "")))
        families_all.append(str(raw.get("family", "")))

        if idx % 2000 == 0:
            el = (time.perf_counter() - t_start) / 60.0
            eta = el * (len(raws) - idx) / idx
            print(f"[fovea:eval] {idx}/{len(raws)} | elapsed={el:.1f}m ETA={eta:.1f}m", flush=True)

    if fit_temps:
        fitted = fit_calibration_on_dev(
            logits_by_ut, labels_all, exp_all, qtypes_all, n_toks_all, length_pivot=512
        )
        cal.update(fitted)

    per_ut: dict[str, Any] = {}
    for u in range(1, k_ut + 1):
        t_vec = _temps_vec_for_ut(u, qtypes_all, n_toks_all, cal)
        m_u = compute_metrics(logits_by_ut[u], labels_all, exp_all, temperature=t_vec)
        per_ut[f"ut{u}"] = {
            "acc": round(m_u["acc"] * 100, 2),
            "ece": round(m_u["ece"], 4),
            "nll": round(m_u["nll"], 4),
            "temp": float((cal.get("temperatures") or {}).get(f"ut{u}", 1.0)),
        }

    final_lgs = logits_by_ut[k_ut]
    t_fin_vec = _temps_vec_for_ut(k_ut, qtypes_all, n_toks_all, cal)

    long_idx = [j for j, nt in enumerate(n_toks_all) if nt > 1024]
    long_m = (
        compute_metrics(
            [final_lgs[j] for j in long_idx],
            [labels_all[j] for j in long_idx],
            [exp_all[j] for j in long_idx],
            temperature=[t_fin_vec[j] for j in long_idx],
        )
        if long_idx
        else None
    )

    per_type_breakdown: dict[str, Any] = {}
    for qt in ("choice", "noul", "score"):
        idx_q = [j for j, q in enumerate(qtypes_all) if q == qt]
        if idx_q:
            mq = compute_metrics(
                [final_lgs[j] for j in idx_q],
                [labels_all[j] for j in idx_q],
                [exp_all[j] for j in idx_q],
                temperature=[t_fin_vec[j] for j in idx_q],
            )
            per_type_breakdown[qt] = {"n": len(idx_q), "acc": round(mq["acc"] * 100, 2), "ece": round(mq["ece"], 4), "nll": round(mq["nll"], 4)}

    ut1_to_final = {}
    if k_ut > 1:
        p1 = [labels_all[j][int(np.argmax(logits_by_ut[1][j]))] for j in range(len(raws))]
        pf = [labels_all[j][int(np.argmax(final_lgs[j]))] for j in range(len(raws))]
        fixed = sum(1 for j in range(len(raws)) if p1[j] != exp_all[j] and pf[j] == exp_all[j])
        broke = sum(1 for j in range(len(raws)) if p1[j] == exp_all[j] and pf[j] != exp_all[j])
        changed = sum(1 for j in range(len(raws)) if p1[j] != pf[j])
        ut1_to_final = {"fixed": fixed, "broke": broke, "net": fixed - broke, "changed_pct": round(changed / len(raws) * 100, 2)}

    tier_breakdown = {}
    length_buckets: dict[str, Any] = {}
    for lo, hi in ((0, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 10**9)):
        idx_b = [j for j, nt in enumerate(n_toks_all) if lo < nt <= hi]
        if idx_b:
            mb = compute_metrics(
                [final_lgs[j] for j in idx_b],
                [labels_all[j] for j in idx_b],
                [exp_all[j] for j in idx_b],
                temperature=[t_fin_vec[j] for j in idx_b],
            )
            entry_b: dict[str, Any] = {"n": len(idx_b), "acc": round(mb["acc"] * 100, 2), "ece": round(mb["ece"], 4)}
            if adapt_logits:
                mba = compute_metrics(
                    [adapt_logits[j] for j in idx_b],
                    [labels_all[j] for j in idx_b],
                    [exp_all[j] for j in idx_b],
                    temperature=[adapt_temps_used[j] for j in idx_b],
                )
                entry_b["adapt_acc"] = round(mba["acc"] * 100, 2)
                entry_b["adapt_mean_ut"] = round(float(np.mean([adapt_steps[j] for j in idx_b])), 2)
            length_buckets[f"{lo}-{hi if hi < 10**8 else 'inf'}"] = entry_b
    if any(tiers_all):
        for tr in ("easy", "standard", "hard"):
            idx_t = [j for j, t in enumerate(tiers_all) if t == tr]
            if idx_t:
                mt = compute_metrics(
                    [final_lgs[j] for j in idx_t],
                    [labels_all[j] for j in idx_t],
                    [exp_all[j] for j in idx_t],
                    temperature=[t_fin_vec[j] for j in idx_t],
                )
                tier_breakdown[tr] = {"n": len(idx_t), "acc": round(mt["acc"] * 100, 2), "ece": round(mt["ece"], 4)}

    suite_breakdown: dict[str, Any] = {}
    if any(f.startswith("db_") for f in families_all):
        for sname, cond in [("applied", lambda f: f != "db_reasoning"), ("reasoning", lambda f: f == "db_reasoning")]:
            idx_s = [j for j, f in enumerate(families_all) if cond(f)]
            if idx_s:
                ms = compute_metrics(
                    [final_lgs[j] for j in idx_s],
                    [labels_all[j] for j in idx_s],
                    [exp_all[j] for j in idx_s],
                    temperature=[t_fin_vec[j] for j in idx_s],
                )
                entry: dict[str, Any] = {"n": len(idx_s), "acc": round(ms["acc"] * 100, 2), "ece": round(ms["ece"], 4)}
                if adapt_logits:
                    msa = compute_metrics(
                        [adapt_logits[j] for j in idx_s],
                        [labels_all[j] for j in idx_s],
                        [exp_all[j] for j in idx_s],
                        temperature=[adapt_temps_used[j] for j in idx_s],
                    )
                    entry["adapt_acc"] = round(msa["acc"] * 100, 2)
                    entry["adapt_ece"] = round(msa["ece"], 4)
                    entry["adapt_mean_ut"] = round(float(np.mean([adapt_steps[j] for j in idx_s])), 2)
                suite_breakdown[sname] = entry

    adapt_summary: dict[str, Any] = {}
    if adapt_logits:
        ma = compute_metrics(adapt_logits, labels_all, exp_all, temperature=adapt_temps_used)
        adapt_tiers: dict[str, Any] = {}
        if any(tiers_all):
            for tr in ("easy", "standard", "hard"):
                idx_t = [j for j, t in enumerate(tiers_all) if t == tr]
                if idx_t:
                    mta = compute_metrics(
                        [adapt_logits[j] for j in idx_t],
                        [labels_all[j] for j in idx_t],
                        [exp_all[j] for j in idx_t],
                        temperature=[adapt_temps_used[j] for j in idx_t],
                    )
                    adapt_tiers[tr] = {
                        "n": len(idx_t),
                        "acc": round(mta["acc"] * 100, 2),
                        "ece": round(mta["ece"], 4),
                        "mean_ut": round(float(np.mean([adapt_steps[j] for j in idx_t])), 2),
                    }
        adapt_summary = {
            "thr_conf": early_exit_conf,
            "thr_gate": early_exit_gate,
            "acc": round(ma["acc"] * 100, 2),
            "ece": round(ma["ece"], 4),
            "nll": round(ma["nll"], 4),
            "mean_ut_steps": round(float(np.mean(adapt_steps)), 2),
            "lat_p50_ms": round(float(np.percentile(adapt_lat_ms, 50)), 1),
            "lat_mean_ms": round(float(np.mean(adapt_lat_ms)), 1),
            "lat_sample_n": len(adapt_lat_ms),
            "tier_breakdown": adapt_tiers,
        }
    elif fit_temps and k_ut > 1:
        t_vecs = {u: _temps_vec_for_ut(u, qtypes_all, n_toks_all, cal) for u in range(1, k_ut + 1)}
        conf_sweep: dict[str, Any] = {}
        for thr in (0.75, 0.80, 0.85, 0.90, 0.92, 0.95):
            sel_lgs, sel_steps, sel_ts = [], [], []
            for j in range(len(raws)):
                chosen_u = k_ut
                for u in range(1, k_ut + 1):
                    _, _, cf = calibrated_probs(np.asarray(logits_by_ut[u][j]), labels_all[j], t_vecs[u][j])
                    if cf >= thr:
                        chosen_u = u
                        break
                sel_lgs.append(logits_by_ut[chosen_u][j])
                sel_steps.append(chosen_u)
                sel_ts.append(t_vecs[chosen_u][j])
            ms = compute_metrics(sel_lgs, labels_all, exp_all, temperature=sel_ts)
            conf_sweep[str(thr)] = {"acc": round(ms["acc"] * 100, 2), "ece": round(ms["ece"], 4), "nll": round(ms["nll"], 4), "mean_ut": round(float(np.mean(sel_steps)), 2)}

        gate_sweep: dict[str, Any] = {}
        if any(g > 0.0 for g in gate_probs_by_ut[1]):
            for gthr in (0.50, 0.65, 0.75, 0.85, 0.90):
                sel_lgs, sel_steps, sel_ts = [], [], []
                for j in range(len(raws)):
                    chosen_u = k_ut
                    for u in range(1, k_ut):
                        if gate_probs_by_ut[u][j] >= gthr:
                            chosen_u = u
                            break
                    sel_lgs.append(logits_by_ut[chosen_u][j])
                    sel_steps.append(chosen_u)
                    sel_ts.append(t_vecs[chosen_u][j])
                ms = compute_metrics(sel_lgs, labels_all, exp_all, temperature=sel_ts)
                gate_sweep[str(gthr)] = {"acc": round(ms["acc"] * 100, 2), "ece": round(ms["ece"], 4), "nll": round(ms["nll"], 4), "mean_ut": round(float(np.mean(sel_steps)), 2)}

        adapt_summary = {"dev_sweep": conf_sweep, "gate_sweep": gate_sweep}

        if write_calibration is not None:
            ut4_acc = per_ut[f"ut{k_ut}"]["acc"]
            best_thr = 0.95
            best_mean = float(k_ut)
            for thr_s, st in conf_sweep.items():
                if st["acc"] >= ut4_acc - 0.30 and st["mean_ut"] < best_mean:
                    best_mean = st["mean_ut"]
                    best_thr = float(thr_s)
            cal_out = {
                "fitted_on": "internal_validation_split",
                "n_dev": len(raws),
                "temperatures": cal["temperatures"],
                "per_type_temperatures": cal["per_type_temperatures"],
                "length_alpha": cal["length_alpha"],
                "length_pivot": cal["length_pivot"],
                "adaptive_exit_threshold": best_thr,
                "fast_exit_threshold": min(0.85, best_thr),
            }
            write_calibration.parent.mkdir(parents=True, exist_ok=True)
            write_calibration.write_text(json.dumps(cal_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    res = {
        "adapter": str(adapter_dir),
        "dataset": str(dataset_path),
        "k_ut": k_ut,
        "fp8": fp8,
        "n": len(raws),
        "per_ut": per_ut,
        "per_type_breakdown": per_type_breakdown,
        "ut1_to_final": ut1_to_final,
        "long_gt1024": {"n": len(long_idx), "acc": round(long_m["acc"] * 100, 2), "ece": round(long_m["ece"], 4)} if long_m else None,
        "tier_breakdown": tier_breakdown,
        "length_buckets": length_buckets,
        "max_len": max_len,
        "stability_kl": stability_kl,
        "suite_breakdown": suite_breakdown,
        "adaptive": adapt_summary,
        "calibration_used": {
            "temperatures": cal.get("temperatures"),
            "per_type_temperatures": cal.get("per_type_temperatures"),
            "length_alpha": cal.get("length_alpha", 0.0),
            "length_pivot": cal.get("length_pivot", 512),
        },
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
    ap.add_argument("--write-calibration", default=None)
    ap.add_argument("--early-exit-conf", type=float, default=None)
    ap.add_argument("--early-exit-gate", type=float, default=None)
    ap.add_argument("--adapt-latency-sample", type=int, default=0)
    ap.add_argument("--fp8", action="store_true")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--stability-kl-max", type=float, default=None, help="Stability-gated early exit: max KL(p_u || p_{u-1}) at loops 2-3")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cal: dict[str, Any] | None = None
    if args.temps_json and not args.fit_temps and Path(args.temps_json).exists():
        d = json.loads(Path(args.temps_json).read_text(encoding="utf-8"))
        if "temperatures" in d:
            cal = d
        elif "per_ut" in d:
            cal = {"temperatures": {k: float(v["temp"]) for k, v in d["per_ut"].items()}}

    res = evaluate_dataset(
        Path(args.adapter),
        Path(args.dataset_jsonl),
        k_ut=args.k_ut,
        calibration=cal,
        fit_temps=args.fit_temps,
        early_exit_conf=args.early_exit_conf,
        early_exit_gate=args.early_exit_gate,
        adapt_latency_sample=args.adapt_latency_sample,
        fp8=args.fp8,
        write_calibration=Path(args.write_calibration) if args.write_calibration else None,
        out_json=Path(args.out) if args.out else None,
        max_len=args.max_len,
        stability_kl=args.stability_kl_max,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
