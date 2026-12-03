# Model Card — Fovea v0.1

This model card documents the architecture, training data provenance, anti-contamination methodology, deterministic helpers, per-loop calibration, and benchmark results of **Fovea v0.1** for transparent evaluation under **JevBench v1.5** and **DecisionBench**.

## 1. System Overview

**Fovea** is a single-model, adaptive-depth looped typed-decision engine that produces native calibrated probability distributions over `choice`, `noul` (boolean), and `score` (ordinal) questions via a TypeSafe-compatible `/v1/systemone` API with **zero generated output tokens**.

| Component | Specification |
|---|---|
| **Base Model** | `ByteDance/Ouro-2.6B` (Apache-2.0, 48 shared Transformer layers, `hidden_size=2048`, 64k RoPE context) |
| **Recurrent Depth** | 1 to 4 native Universal Transformer loops (`48` to `192` effective layers) |
| **Adaptation** | LoRA (`r=32, alpha=64` across `q/k/v/o/gate/up/down_proj`, merged at load) + compact 32-symbol (`A..Z`, `1..6`) readout head |
| **Early Exit** | True dynamic `break` at loops 1–3 when calibrated max probability `>= exit_threshold` (or via Ouro's native `early_exit_gate`) |
| **Output Tokens** | `0` on every request |
| **Memory Footprint** | `~5.0 GB` VRAM in bf16 (fits easily on 8–16 GB consumer GPUs; native FP8 linear quantization supported on SM 8.9+) |

## 2. Operating Profiles

- **`fovea-adaptive` (default):** Runs 1–4 loops with calibrated confidence early exit (`exit_threshold = 0.95` in `calibration.json`).
- **`fovea-deep`:** Always executes all 4 loops (`192` effective layers) for maximum accuracy and calibration.
- **`fovea-fast`:** Aggressive early exit (`exit_threshold = 0.85`) for lower latency.
- **`fovea-ut1` / `fovea-ut2` / `fovea-ut3`:** Fixed-depth 1, 2, or 3 loop execution.

## 3. Deterministic Helper Transparency

Fovea makes **zero external API calls** and **zero network requests** at inference time. It includes one strictly local, deterministic, domain-agnostic helper (`src/fovea/facts.py`, `< 0.5 ms` CPU):
- Extracts ISO, natural-language, and `MM/DD/YYYY` dates with weekdays, calendar/business-day intervals, and explicit `+/- N` day offsets.
- Summarizes count, sum, min, max, and differences for shared-currency monetary amounts.
- Computes exact sentence, word, list, line-item, and citation counts for structured `{request, response}` verification payloads.
- Returns `None` (no injection) when no verifiable date, currency, or response structure is present.

## 4. Training Data Provenance & Anti-Contamination

No proprietary Jev/TypeSafe outputs, no JevBench items, and no private evaluation splits were used during training or calibration. All training data comes from publicly available, commercially permissive corpora (Apache-2.0 / MIT / CC-BY-4.0 / BSD):

- **Stage 1 (`32,000` unique records):** Balanced multi-family typed-decision mix (`choice`, `noul`, `score`) with state-first prompt formatting, option-order rotation, and soft-label distillation. Initialized with full 4-step BPTT (`8,000` records, progressive deep supervision `[0.10, 0.15, 0.15, 0.60]`) followed by `24,000` unseen records (`bptt_steps=2`, `[0, 0, 0.25, 0.75]`, `max_train_len=1536`).
- **Stage 2 (`6,000` unique long-context records):** Low-LR (`2.5e-5`) polish up to `max_train_len=2560` (`bptt_steps=2`, `[0, 0, 0.20, 0.80]`) focused on multi-rule policy, verification, and long-document calibration.
- **Anti-Contamination Screening:** Exact ID deduplication, normalized-text hashing, and **8-gram overlap filtering** were enforced against the entire JevBench public split, DecisionBench, and the held-out validation split (`0` overlaps verified).

## 5. Calibration Methodology

Option probabilities are computed natively from the compact 32-symbol readout head via per-loop temperature-scaled softmax with lexicographic tie-breaking and exact-sum rounding (`sum(probs) == 1.0 ± 1e-6`, `probs_source = "native"`).

Per-loop temperatures and the adaptive early-exit threshold were fitted strictly on the held-out realistic validation split (`n = 1,001`, zero benchmark overlap) and stored in `calibration.json`:
- `ut1`: `0.70` · `ut2`: `0.75` · `ut3`: `0.75` · `ut4`: `0.75`
- Default adaptive exit threshold: `0.95` (`RealVal-dev = 84.92%` vs `85.01%` fixed `ut4`, `ECE = 0.0190`).

## 6. Benchmark Results (RTX 4070 Ti SUPER)

### JevBench v1 Public Split (`n = 231`, one-shot)

| Configuration | Output Tokens | Overall | Easy (`48`) | Standard (`72`) | Hard (`111`) | Overall ECE | Live `p50` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`fovea-deep` (`bf16`, 4 loops)** | `0` | **89.18%** | **100.0%** | **95.83%** | **80.18%** | **0.0354** | `85.7 ms` |
| **`fovea-adaptive` (`bf16`, `thr=0.95`)** | `0` | **88.31%** | — | — | — | 0.0515 | **74.6 ms** (`2.87` loops) |

### External Generalization & Realistic Traffic

- **Held-out Realistic Test (`RealVal-test`, `n = 1,532`):**
  - `fovea-deep` (`bf16`): **84.53%** (`ECE = 0.0269`, `>1k` tok `n=211`: **91.00%**, `p50 = 149.3 ms`).
  - `fovea-adaptive` (`bf16`, `thr=0.95`): **84.27%** (`ECE = 0.0221`, `3.29` mean loops, `p50 = 104.3 ms`).
  - `fovea-deep` (`FP8`): **84.40%** (`ECE = 0.0217`, `>1k` tok: **91.00%**, `p50 = 104.7 ms`).
  - `fovea-adaptive` (`FP8`, `thr=0.95`): **84.27%** (`ECE = 0.0168`, `3.30` mean loops, `p50 = 83.1 ms`).
- **DecisionBench (`n = 5,000`, zero-shot):**
  - `fovea-deep` (`bf16`): **70.90%** (`ut1 → ut4` Fixed `1,287` / Broke `270`, net **+1,017**).
  - `fovea-adaptive` (`bf16`, `thr=0.95`): **70.84%** (`3.36` mean loops).

## 7. Known Limitations

- Context window is truncated to 4,096 tokens (75% head + 25% tail preservation). Very long documents beyond 4k tokens should be chunked upstream.
- Because `fovea-deep` executes 192 effective Transformer layers, fixed-depth latency (`~86–149 ms` p50 in bf16) is higher than shallow single-pass models; enabling `--fp8` and `fovea-adaptive` reduces latency substantially (`~75–83 ms` p50).
- Deterministic facts cover standard Gregorian dates and common currencies (`$`, `€`, `£`, `¥`, `USD`, `EUR`, `GBP`, `CAD`, `AUD`, `CHF`); domain-specific holiday calendars are not hardcoded.

## 8. License & Attribution

Code, adapter weights, and documentation are released under the **Apache-2.0** license, matching the upstream `ByteDance/Ouro-2.6B` base model. Fovea is an independent project and is not affiliated with or endorsed by ByteDance.
