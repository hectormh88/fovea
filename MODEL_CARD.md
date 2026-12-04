# Model Card — Fovea v0.2

This model card documents the architecture, training data provenance, anti-contamination methodology, deterministic helpers, per-type and length-aware calibration, and complete bf16 + FP8 benchmark results of **Fovea v0.2** for transparent evaluation under **JevBench v1.5** and **DecisionBench**.

## 1. System Overview

**Fovea** is a single-model, adaptive-depth looped typed-decision engine that produces native calibrated probability distributions over `choice`, `noul` (boolean), and `score` (ordinal) questions via a TypeSafe-compatible `/v1/systemone` API with **zero generated output tokens**.

| Component | Specification |
|---|---|
| **Base Model** | `ByteDance/Ouro-2.6B` (Apache-2.0, 48 shared Transformer layers, `hidden_size=2048`, 64k RoPE context) |
| **Recurrent Depth** | 1 to 4 native Universal Transformer loops (`48` to `192` effective layers) |
| **Adaptation** | LoRA (`r=32, alpha=64` across `q/k/v/o/gate/up/down_proj`, merged at load) + compact 32-symbol (`A..Z`, `1..6`) readout head + fine-tuned native `early_exit_gate` |
| **Early Exit** | True dynamic `break` at loops 1–3 when calibrated max probability `>= exit_threshold` (or via Ouro's native `early_exit_gate`) |
| **Prefix Caching** | Lazy per-loop GPU KV cache (`LoopedPrefixCache`, LRU bounded by `max_entries=4`, `max_total_tokens=4096`), delivering `2.94×–3.22×` speedup on 5-question multi-query requests |
| **Output Tokens** | `0` on every request |
| **Memory Footprint** | **`2.79–2.91 GB`** peak VRAM in native FP8 (CPU-merged layer-by-layer loader) or `4.94–5.07 GB` in bf16 |

## 2. Operating Profiles

- **`fovea-adaptive` (default):** Runs 1–4 loops with calibrated confidence early exit (`adaptive_exit_threshold = 0.90` in `calibration.json`).
- **`fovea-deep`:** Always executes all 4 loops (`192` effective layers) for maximum accuracy and calibration.
- **`fovea-fast`:** Aggressive early exit (`fast_exit_threshold = 0.85`) for lower latency.
- **`fovea-ut1` / `ut2` / `ut3`:** Fixed-depth 1, 2, or 3 loop execution.

## 3. Deterministic Helper Transparency

Fovea makes **zero external API calls** and **zero network requests** at inference time. It includes one strictly local, deterministic, domain-agnostic helper (`src/fovea/facts.py`, `< 0.5 ms` CPU):
- Extracts ISO, natural-language, and `MM/DD/YYYY` dates with weekdays, calendar/business-day intervals, and explicit `+/- N` day offsets.
- Summarizes count, sum, min, max, and differences for shared-currency monetary amounts.
- Computes exact sentence, word, list, line-item, and citation counts for structured `{request, response}` verification payloads.
- Returns `None` (no injection) when no verifiable date, currency, or response structure is present.

## 4. Training Data Provenance & Anti-Contamination

No proprietary Jev/TypeSafe outputs, no JevBench items, and no private evaluation splits were used during training or calibration. All training data comes from publicly available, commercially permissive corpora (Apache-2.0 / MIT / CC-BY-4.0 / BSD):

- **Stage 1 (`32,000` unique records):** Balanced multi-family typed-decision mix (`choice`, `noul`, `score`) with state-first prompt formatting, option-order rotation, and soft-label distillation. Initialized with full 4-step BPTT (`8,000` records, `[0.10, 0.15, 0.15, 0.60]`) followed by `24,000` unseen records (`bptt_steps=2`, `[0, 0, 0.25, 0.75]`, `max_train_len=1536`).
- **Stage 2 (`6,000` unique long-context records):** Low-LR (`2.5e-5`) polish up to `max_train_len=2560` (`bptt_steps=2`, `[0, 0, 0.20, 0.80]`).
- **Stage 3 (`18,000` brand-new unseen diverse + long-context records):** Expanded diversity and `max_train_len=3584` (`8,330` long documents `>3.5k` chars, `bptt_steps=2`, `[0, 0, 0.25, 0.75]`, `lr=4e-5`).
- **Stage 3 Early-Exit Polish (`3,600` balanced records):** Full 4-step BPTT (`[0.15, 0.20, 0.20, 0.45]`) + BCE supervision on Ouro's native `early_exit_gate` (`gate_weight=0.15`, `lr=1.5e-5`) to sharpen loops 1–3 and reduce adaptive mean loops.
- **Anti-Contamination Screening:** Exact ID deduplication, normalized-text hashing, and **8-gram overlap filtering** were enforced against the entire JevBench public split, DecisionBench, and the held-out validation split (`0` overlaps verified).

## 5. Calibration Methodology

Option probabilities are computed natively from the compact 32-symbol readout head via per-type (`choice` / `noul` / `score`), per-loop (`ut1..ut4`), and length-aware temperature-scaled softmax with lexicographic tie-breaking and exact-sum rounding (`sum(probs) == 1.0 ± 1e-6`, `probs_source = "native"`).

All calibration parameters and the adaptive early-exit threshold were fitted strictly on the held-out realistic validation split (`RealVal-dev`, `n = 1,001`, zero benchmark overlap) and stored in `calibration.json`:
- Global temperatures: `ut1: 0.85`, `ut2: 0.85`, `ut3: 0.80`, `ut4: 0.80` (`length_alpha: 0.0`, `length_pivot: 512`).
- Per-type temperatures: `choice` (`0.85 / 0.90 / 0.80 / 0.80`), `noul` (`0.85 / 0.80 / 0.80 / 0.80`), `score` (`0.80 / 0.85 / 0.80 / 0.80`).
- Default adaptive exit threshold: `0.90` (`RealVal-dev = 84.72%` vs `84.72%` fixed `ut4` — `0.00 pp` drop — at `2.91` mean loops, `ECE = 0.0279`).

## 6. Benchmark Results (RTX 4070 Ti SUPER)

### JevBench v1 Public Split (`n = 231`, one-shot)

| Configuration | Output Tokens | Overall | Easy (`48`) | Standard (`72`) | Hard (`111`) | Overall ECE | Live `p50` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fovea-deep` (`bf16`, 4 loops)** | `0` | **87.88%** | **100.0%** | **97.22%** | `76.58%` | **0.0331** | `85.8 ms` | `5.00 GB` |
| **`fovea-adaptive` (`bf16`, `thr=0.90`)** | `0` | **86.58%** | `2.56` mean loops | `2.56` mean loops | `2.56` mean loops | **0.0318** | `71.2 ms` | `5.00 GB` |
| **`fovea-deep` (`FP8`, 4 loops)** | `0` | **87.88%** | **100.0%** | **97.22%** | `76.58%` | `0.0568` | `77.6 ms` | **`2.85 GB`** |
| **`fovea-adaptive` (`FP8`, `thr=0.90`)** | `0` | **86.15%** | `2.56` mean loops | `2.56` mean loops | `2.56` mean loops | `0.0638` | **58.0 ms** | **`2.85 GB`** |

### External Generalization & Realistic Traffic

- **Held-out Realistic Test (`RealVal-test`, `n = 1,532`):**
  - `fovea-deep` (`bf16`): **84.07%** (`ECE = 0.0150`, `>1k` tok `n=211`: **91.00%**, `p50 = 149.2 ms`, `4.94 GB` VRAM).
  - `fovea-adaptive` (`bf16`, `thr=0.90`): **83.36%** (`ECE = 0.0123`, `2.94` mean loops, `p50 = 89.3 ms`).
  - `fovea-deep` (`FP8`): **84.20%** (`ECE = 0.0215`, `>1k` tok: `89.10%`, `p50 = 104.0 ms`, **`2.79 GB`** VRAM).
  - `fovea-adaptive` (`FP8`, `thr=0.90`): **83.62%** (`ECE = 0.0268`, `2.96` mean loops, `p50 = 77.6 ms`).
- **DecisionBench (`n = 5,000`, zero-shot):**
  - `fovea-deep` (`bf16`): **71.18%** (`ut1 → ut4` Fixed `1,202` / Broke `250`, net **+952**, `p50 = 152.2 ms`, `5.07 GB` VRAM).
  - `fovea-adaptive` (`bf16`, `thr=0.90`): **70.80%** (`2.93` mean loops, `p50 = 128.7 ms`).
  - `fovea-deep` (`FP8`): **70.78%** (`p50 = 107.4 ms`, **`2.91 GB`** VRAM).
  - `fovea-adaptive` (`FP8`, `thr=0.90`): **70.56%** (`2.97` mean loops, `p50 = 93.3 ms`).
- **Multi-Question Prefix Caching (`5` questions on `8,277`-char state):**
  - `bf16`: `5,202.0 ms → 1,615.5 ms` (**`3.22×` speedup**, `4/5` cache hits).
  - `FP8`: `3,733.8 ms → 1,269.5 ms` (**`2.94×` speedup**, `4/5` cache hits).

## 7. Known Limitations

- Context window is truncated to 4,096 tokens (75% head + 25% tail preservation). Very long documents beyond 4k tokens should be chunked upstream.
- Because `fovea-deep` executes 192 effective Transformer layers, fixed-depth latency (`~86–152 ms` p50 in bf16) is higher than shallow single-pass models; enabling `--fp8`, `fovea-adaptive`, and Prefix Caching reduces latency substantially (`~58–78 ms` p50 single-question, `~3×` faster on multi-question requests).
- Deterministic facts cover standard Gregorian dates and common currencies (`$`, `€`, `£`, `¥`, `USD`, `EUR`, `GBP`, `CAD`, `AUD`, `CHF`); domain-specific holiday calendars are not hardcoded.

## 8. License & Attribution

Code, adapter weights, and documentation are released under the **Apache-2.0** license, matching the upstream `ByteDance/Ouro-2.6B` base model. Fovea is an independent project and is not affiliated with or endorsed by ByteDance.
