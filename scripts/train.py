#!/usr/bin/env python
"""Standalone training script for Fovea (Ouro-2.6B adaptive-depth looped typed-decision model)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from fovea.metrics import compute_metrics, expected_index, normalize_record, read_jsonl
from fovea.model import OURO_MODEL_ID, FoveaCodec, FoveaModel
from fovea.types import TYPE_IDS


def _rotate_options(rec: dict[str, Any], raw: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    if rec["question"]["type"] != "choice":
        return rec
    crit = rec["question"].get("criteria")
    if not isinstance(crit, dict) or len(crit) <= 1:
        return rec
    tp = raw.get("probs") or raw.get("teacher_probs")
    if isinstance(tp, dict) and tp and not any(k in tp for k in crit.keys()):
        return rec
    items = list(crit.items())
    rng.shuffle(items)
    new_rec = dict(rec)
    new_rec["question"] = dict(rec["question"])
    new_rec["question"]["criteria"] = {k: v for k, v in items}
    new_rec["labels"] = [k for k, _ in items]
    return new_rec


def _target_vector(raw: dict[str, Any], labels: list[str]) -> list[float]:
    tp = raw.get("probs") or raw.get("teacher_probs")
    if isinstance(tp, dict) and tp:
        vec = [max(0.0, float(tp.get(l, tp.get(str(i), 0.0)))) for i, l in enumerate(labels)]
        s = sum(vec)
        if s > 0.0:
            return [v / s for v in vec]
    idx = expected_index(raw, labels)
    vec = [0.0] * len(labels)
    vec[idx] = 1.0
    return vec


def encode_dataset(
    codec: FoveaCodec,
    records: list[dict[str, Any]],
    max_len: int,
    *,
    rotate_opts: bool = False,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed + 13)
    items: list[dict[str, Any]] = []
    for r in records:
        rec = normalize_record(r)
        if rotate_opts:
            rec = _rotate_options(rec, r, rng)
        ids, labels, _ = codec.encode_record(rec, max_len=max_len)
        exp_idx = expected_index(r, labels)
        items.append({
            "id": str(r.get("id", "")),
            "ids": ids,
            "labels": labels,
            "expected": labels[exp_idx],
            "n_options": len(labels),
            "target": _target_vector(r, labels),
            "qtype": TYPE_IDS[rec["question"]["type"]],
        })
    return items


def make_length_bucketed_batches(
    items: list[dict[str, Any]],
    *,
    max_tokens: int = 2048,
    max_examples: int = 8,
    seed: int = 42,
) -> list[list[dict[str, Any]]]:
    rng = random.Random(seed)
    noisy = sorted(items, key=lambda it: len(it["ids"]) + rng.randint(-32, 32))
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_max_l = 0
    for it in noisy:
        l = len(it["ids"])
        nxt_max = max(cur_max_l, l)
        if cur and (len(cur) >= max_examples or nxt_max * (len(cur) + 1) > max_tokens):
            batches.append(cur)
            cur = [it]
            cur_max_l = l
        else:
            cur.append(it)
            cur_max_l = nxt_max
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def soft_ce_loss(logits: torch.Tensor, targets: torch.Tensor, opt_mask: torch.Tensor) -> torch.Tensor:
    k_max = opt_mask.shape[1]
    lg = logits[:, :k_max].masked_fill(~opt_mask, -1e4)
    log_p = F.log_softmax(lg, dim=-1)
    return -(targets * log_p).sum(dim=-1).mean()


@torch.no_grad()
def eval_dev(model: FoveaModel, codec: FoveaCodec, dev_items: list[dict[str, Any]], k_ut: int) -> dict[str, Any]:
    model.eval()
    batches = make_length_bucketed_batches(dev_items, max_tokens=4096, max_examples=8, seed=0)
    logits_per_ut: dict[int, list[list[float]]] = {k: [] for k in range(1, k_ut + 1)}
    labels_all: list[list[str]] = []
    exp_all: list[str] = []

    for batch_items in batches:
        b = codec.collate(batch_items, device="cuda")
        out = model.forward_ut(b["input_ids"], b["attention_mask"], b["last_pos"], k_ut=k_ut, use_ckpt=False)
        for idx, it in enumerate(batch_items):
            n_opt = it["n_options"]
            labels_all.append(it["labels"])
            exp_all.append(it["expected"])
            for ut_i in range(k_ut):
                lg_np = out["logits_steps"][ut_i][idx, :n_opt].float().cpu().numpy()
                logits_per_ut[ut_i + 1].append([float(x) for x in lg_np])

    per_ut: dict[str, Any] = {}
    for ut_k in range(1, k_ut + 1):
        m = compute_metrics(logits_per_ut[ut_k], labels_all, exp_all, temperature=1.0)
        per_ut[f"ut{ut_k}"] = {"acc": round(m["acc"] * 100, 2), "ece": round(m["ece"], 4), "nll": round(m["nll"], 4)}
    model.train()
    return {
        "acc": per_ut[f"ut{k_ut}"]["acc"] / 100.0,
        "nll": per_ut[f"ut{k_ut}"]["nll"],
        "ece": per_ut[f"ut{k_ut}"]["ece"],
        "per_ut": per_ut,
    }


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Train Fovea adaptive-depth looped typed-decision model")
    ap.add_argument("--train-jsonl", required=True, help="Path to training .jsonl or .jsonl.gz")
    ap.add_argument("--dev-jsonl", required=True, help="Path to held-out validation .jsonl or .jsonl.gz")
    ap.add_argument("--out-dir", required=True, help="Output directory for checkpoints and train_history.json")
    ap.add_argument("--init-adapter", default=None, help="Optional adapter directory to warm-start Stage 2")
    ap.add_argument("--ut-steps", type=int, default=4, choices=[1, 2, 3, 4])
    ap.add_argument("--bptt-steps", type=int, default=None, help="Truncated BPTT steps (e.g. 2); None = full BPTT")
    ap.add_argument("--ut-weights", default=None, help="Comma-separated loss weights per UT step")
    ap.add_argument("--max-train-len", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-examples", type=int, default=8)
    ap.add_argument("--accum-examples", type=int, default=64)
    ap.add_argument("--no-ckpt", action="store_true")
    ap.add_argument("--ckpt-chunk-size", type=int, default=12)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--train-gate", action="store_true", help="Also fine-tune Ouro native early_exit_gate with BCE loss")
    ap.add_argument("--gate-weight", type=float, default=0.15)
    ap.add_argument("--no-rotate-options", action="store_true")
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--lr-head", type=float, default=4e-5)
    ap.add_argument("--eval-every", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    codec = FoveaCodec(OURO_MODEL_ID, max_len=4096, universal_facts=True)
    dev_items = encode_dataset(codec, read_jsonl(args.dev_jsonl), max_len=4096)
    train_raw = read_jsonl(args.train_jsonl)
    random.Random(args.seed).shuffle(train_raw)
    rotate_opts = not args.no_rotate_options
    train_items = encode_dataset(codec, train_raw, max_len=args.max_train_len, rotate_opts=rotate_opts, seed=args.seed)
    batches = make_length_bucketed_batches(
        train_items, max_tokens=args.max_tokens, max_examples=args.max_examples, seed=args.seed,
    )
    total_opt_steps = max(1, len(train_items) // args.accum_examples)
    print(
        f"[fovea:train] n_train={len(train_items)} | n_dev={len(dev_items)} | "
        f"micro_batches={len(batches)} | opt_steps={total_opt_steps} | ut_steps={args.ut_steps}",
        flush=True,
    )

    if args.init_adapter:
        model = FoveaModel.load_adapter(args.init_adapter, device="cuda", merge=False, trainable=True, train_gate=args.train_gate)
    else:
        model = FoveaModel(
            OURO_MODEL_ID, use_lora=True, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, train_gate=args.train_gate, device="cuda",
        )

    lora_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad and "early_exit_gate" not in n]
    gate_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad and "early_exit_gate" in n]
    opt_groups = [{"params": lora_params, "lr": args.lr}, {"params": [model.opt_head], "lr": args.lr_head}]
    if gate_params:
        opt_groups.append({"params": gate_params, "lr": 5e-4})
    try:
        optimizer = torch.optim.AdamW(opt_groups, weight_decay=0.01, fused=True)
    except Exception:
        optimizer = torch.optim.AdamW(opt_groups, weight_decay=0.01)

    warmup_steps = max(10, int(total_opt_steps * 0.05))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup_steps)
        if s < warmup_steps
        else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_opt_steps - warmup_steps)))),
    )

    if args.ut_weights:
        ut_weights = [float(x) for x in args.ut_weights.split(",")]
        assert len(ut_weights) == args.ut_steps
    else:
        ut_weights = [1.0] if args.ut_steps == 1 else ([0.10, 0.15, 0.15, 0.60] if args.ut_steps == 4 else [1.0 / args.ut_steps] * args.ut_steps)

    best_acc, best_nll = -1.0, float("inf")
    history: list[dict[str, Any]] = []
    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = seen_in_accum = loss_n = 0
    loss_sum = 0.0
    t0 = time.perf_counter()

    for b_idx, batch_items in enumerate(batches, 1):
        b = codec.collate(batch_items, device="cuda")
        bsz = len(batch_items)
        use_ckpt_cur = not args.no_ckpt
        try:
            out = model.forward_ut(
                b["input_ids"], b["attention_mask"], b["last_pos"],
                k_ut=args.ut_steps, use_ckpt=use_ckpt_cur, ckpt_chunk_size=args.ckpt_chunk_size,
                bptt_steps=args.bptt_steps,
            )
            loss = sum(w * soft_ce_loss(out["logits_steps"][u], b["targets"], b["opt_mask"]) for u, w in enumerate(ut_weights) if w > 0.0)
            if args.train_gate and args.ut_steps > 1 and gate_params:
                gold_idx = b["targets"].argmax(dim=-1)
                k_max = b["opt_mask"].shape[1]
                gate_losses = []
                for u in range(args.ut_steps - 1):
                    lg_u = out["logits_steps"][u][:, :k_max].detach().masked_fill(~b["opt_mask"], -1e4)
                    probs_u = F.softmax(lg_u, dim=-1)
                    pred_u = probs_u.argmax(dim=-1)
                    p_gold = probs_u.gather(1, gold_idx.unsqueeze(1)).squeeze(1)
                    g_tgt = ((pred_u == gold_idx) & (p_gold >= 0.70)).float()
                    gate_losses.append(F.binary_cross_entropy_with_logits(out["gate_steps"][u], g_tgt))
                loss = loss + args.gate_weight * (sum(gate_losses) / len(gate_losses))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step={opt_step}: {loss}")
            (loss * (bsz / float(args.accum_examples))).backward()
        except torch.cuda.OutOfMemoryError:
            if not use_ckpt_cur:
                torch.cuda.empty_cache()
                out = model.forward_ut(
                    b["input_ids"], b["attention_mask"], b["last_pos"],
                    k_ut=args.ut_steps, use_ckpt=True, ckpt_chunk_size=args.ckpt_chunk_size,
                    bptt_steps=args.bptt_steps,
                )
                loss = sum(w * soft_ce_loss(out["logits_steps"][u], b["targets"], b["opt_mask"]) for u, w in enumerate(ut_weights) if w > 0.0)
                (loss * (bsz / float(args.accum_examples))).backward()
            else:
                raise

        loss_sum += float(loss.item()) * bsz
        loss_n += bsz
        seen_in_accum += bsz

        if seen_in_accum >= args.accum_examples or b_idx == len(batches):
            torch.nn.utils.clip_grad_norm_(lora_params + [model.opt_head], max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            seen_in_accum = 0

            if opt_step % 25 == 0:
                el = (time.perf_counter() - t0) / 60.0
                eta = el * max(0, total_opt_steps - opt_step) / max(1, opt_step)
                print(
                    f"[fovea:train] step={opt_step}/{total_opt_steps} | loss={loss_sum/max(1,loss_n):.4f} | "
                    f"lr={scheduler.get_last_lr()[0]:.2e} | elapsed={el:.1f}m ETA={eta:.1f}m",
                    flush=True,
                )
                loss_sum, loss_n = 0.0, 0

            if opt_step % args.eval_every == 0 or b_idx == len(batches):
                ev = eval_dev(model, codec, dev_items, k_ut=args.ut_steps)
                history.append({"step": opt_step, **ev})
                improved = (ev["acc"] > best_acc + 1e-6) or (abs(ev["acc"] - best_acc) <= 1e-6 and ev["nll"] < best_nll)
                mark = " *BEST*" if improved else ""
                print(f"[fovea:eval] step={opt_step} | dev acc={ev['acc']*100:.2f}% nll={ev['nll']:.4f} per_ut={ev['per_ut']}{mark}", flush=True)
                if improved:
                    best_acc, best_nll = ev["acc"], ev["nll"]
                    model.save_adapter(out_dir / "best", extra_cfg={"ut_steps": args.ut_steps, "best_step": opt_step})

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    (out_dir / "train_history.json").write_text(
        json.dumps({"best_acc": best_acc, "best_nll": best_nll, "peak_vram_gb": round(peak_gb, 2), "history": history}, indent=2),
        encoding="utf-8",
    )
    print(f"[fovea:done] best dev acc={best_acc*100:.2f}% nll={best_nll:.4f} | peak VRAM={peak_gb:.2f} GB", flush=True)
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
