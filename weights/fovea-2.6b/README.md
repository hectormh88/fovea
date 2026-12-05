---
license: apache-2.0
language:
- en
base_model: ByteDance/Ouro-2.6B
library_name: peft
tags:
- base_model:adapter:ByteDance/Ouro-2.6B
- lora
- universal-transformer
- looped-transformer
- typed-decisions
- decision-model
- systemone
- fp8
datasets:
- totum-labs/plumb-decisions
- mghafiri/decision-model-scenarios-v2
- amyrmahdy/decima-system-one-tasks
- caiovicentino1/eikos-decisions
- decisionmodels/sn92-generalist-train
- totum-labs/plumb-data
---

# Model Card — Fovea v0.2

This model card documents the architecture, training data provenance, anti-contamination methodology, deterministic helpers, calibration methodology, and complete public `bf16` + `FP8` benchmark results of **Fovea v0.2**.

## 1. System Overview

**Fovea** is a single-model, adaptive-depth looped typed-decision engine that produces native calibrated probability distributions over `choice`, `noul` (boolean), and `score` (ordinal) questions via a TypeSafe-compatible `/v1/systemone` API with **zero generated output tokens**.

| Component | Specification |
|---|---|
| **Base Model** | `ByteDance/Ouro-2.6B` (Apache-2.0, 48 shared Transformer layers, `hidden_size=2048`, 64k RoPE context) |
| **Recurrent Depth** | 1 to 4 native Universal Transformer loops (`48` to `192` effective layers) |
| **Adaptation** | LoRA (`r=32, alpha=64` across `q/k/v/o/gate/up/down_proj`, merged at load) + compact 32-symbol (`A..Z`, `1..6`) readout head + fine-tuned native `early_exit_gate` |
| **Early Exit** | True dynamic `break` at loops 1–3 when calibrated max probability `>= exit_threshold` (or via Ouro's native `early_exit_gate`) |
| **Prefix Caching** | Lazy per-loop GPU KV cache (`LoopedPrefixCache`, LRU bounded by `max_entries=4`, `max_total_tokens=4096`), delivering `2.24×–2.62×` speedup on 5-question multi-query requests over a `7.25k`-char public document |
| **Output Tokens** | `0` on every request |
| **Logical Parameters** | `2.6B` (applies to both `bf16` and `FP8` variants) |
| **Memory Footprint** | **`2.85–2.91 GB`** peak VRAM in native FP8 (CPU-merged layer-by-layer loader) or `5.00–5.07 GB` in bf16 |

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

No proprietary Jev/TypeSafe outputs, no JevBench items, no DecisionBench items, and no private evaluation splits were used during training or calibration. All training data comes from publicly available, commercially permissive corpora (Apache-2.0 / MIT / CC-BY-4.0 / BSD):

- **Stage 1 (`32,000` unique records):** Balanced multi-family typed-decision mix (`choice`, `noul`, `score`) with state-first prompt formatting, option-order rotation, and soft-label distillation. Initialized with full 4-step BPTT (`8,000` records, `[0.10, 0.15, 0.15, 0.60]`) followed by `24,000` unseen records (`bptt_steps=2`, `[0, 0, 0.25, 0.75]`, `max_train_len=1536`).
- **Stage 2 (`6,000` unique long-context records):** Low-LR (`2.5e-5`) polish up to `max_train_len=2560` (`bptt_steps=2`, `[0, 0, 0.20, 0.80]`).
- **Stage 3 (`18,000` brand-new unseen diverse + long-context records):** Expanded diversity and `max_train_len=3584` (`8,330` long documents `>3.5k` chars, `bptt_steps=2`, `[0, 0, 0.25, 0.75]`, `lr=4e-5`).
- **Stage 3 Early-Exit Polish (`3,600` balanced records):** Full 4-step BPTT (`[0.15, 0.20, 0.20, 0.45]`) + BCE supervision on Ouro's native `early_exit_gate` (`gate_weight=0.15`, `lr=1.5e-5`) to sharpen loops 1–3 and reduce adaptive mean loops.
- **Public Source Corpora:**
  - `totum-labs/plumb-decisions` (Apache-2.0)
  - `procedural-typed-decisions` (Apache-2.0)
  - `tasksource-jev-typed-decisions` (commercial-licensed human NLP tasks formatted to typed-decision JSON; ~3% of Stage 1 only, 0% in Stages 2–3 & Polish; zero proprietary Jev model outputs)
  - `mghafiri/decision-model-scenarios-v2` (MIT)
  - `amyrmahdy/decima-system-one-tasks` (CC-BY-4.0)
  - `caiovicentino1/eikos-decisions` (CC-BY-4.0)
  - `decisionmodels/sn92-generalist-train` (CC-BY-4.0)
  - `totum-labs/plumb-data` (`kev_hard`, Apache-2.0)
  - Programmatic rule, policy, and verification synthetic records (Apache-2.0)
- **Anti-Contamination Screening:**
  - **JevBench public `en/` (`231` cases):** `0` exact ID, `0` normalized-state, and `0` **8-gram** overlaps verified across all trained records.
  - **DecisionBench full corpus (`23,900` rows):** `0` exact ID and `0` normalized-state overlaps verified across all source pools (`293,054` records); isolated raw-pool 8-gram matches (`0.19%`) were inspected and confirmed to be generic legal/network/financial boilerplate phrases (e.g., *"governed by the laws of the state of"*), not leaked benchmark items.
  - *Upstream base caveat:* As with any pretrained LLM, upstream base pretraining exposure of `ByteDance/Ouro-2.6B` cannot be audited retroactively.

## 5. Calibration Methodology

Option probabilities are computed natively from the compact 32-symbol readout head via per-type (`choice` / `noul` / `score`), per-loop (`ut1..ut4`), and length-aware temperature-scaled softmax with lexicographic tie-breaking and exact-sum rounding (`sum(probs) == 1.0 ± 1e-6`, `probs_source = "native"`).

All calibration parameters and the adaptive early-exit threshold were fitted strictly on a separate **internal held-out validation split (`n = 1,001`)** that has zero overlap with any public benchmark (and is intentionally excluded from the public benchmark tables below), then frozen in `calibration.json`:
- Global temperatures: `ut1: 0.85`, `ut2: 0.85`, `ut3: 0.80`, `ut4: 0.80` (`length_alpha: 0.0`, `length_pivot: 512`).
- Per-type temperatures: `choice` (`0.85 / 0.90 / 0.80 / 0.80`), `noul` (`0.85 / 0.80 / 0.80 / 0.80`), `score` (`0.80 / 0.85 / 0.80 / 0.80`).
- Default adaptive exit threshold: `0.90` (`fast_exit_threshold: 0.85`).

## 6. Public Benchmark Results (RTX 4070 Ti SUPER)

### Benchmark Scope

| Benchmark | Coverage | Split / Size | Notes |
|---|---|---|---|
| **DecisionBench** ([HF](https://huggingface.co/datasets/Hanno-Labs/decision-bench) · [GitHub](https://github.com/Hanno-Labs/decision-bench)) | **Full public corpus** | `23,900 / 23,900` rows (`22,700` Applied Suite + `1,200` Reasoning Track) | Zero-shot across all 43 tasks, 27 families, 28 domains; self-reported local evaluation via `scripts/evaluate.py` (4,096-token truncation), not run through the official `Hanno-Labs/decision-bench` harness or leaderboard (repos archived Nov 25, 2026) |
| **JevBench v1 (`en/`)** | **Public English split only** | `231` cases (`48` Easy, `72` Original/Standard, `111` Hard) | One-shot; **does not include the private/hidden JevBench v1.5 leaderboard split** (reserved for external evaluation by benchmark maintainers) |

### DecisionBench — Full Public Corpus (`n = 23,900`, zero-shot)

| Configuration | Output Tokens | Overall (`23,900`) | Applied Suite (`22,700`) | Reasoning Track (`1,200`) | Overall ECE | Mean Loops | Live `p50` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fovea-deep` (`bf16`, 4 loops)** | `0` | **73.61%** | **74.22%** | **62.17%** | `0.0826` | `4.00` | `150.2 ms` | `5.07 GB` |
| **`fovea-adaptive` (`bf16`, `thr=0.90`)** | `0` | **73.51%** | `74.17%` | `61.17%` | `0.0817` | `2.96` | `114.8 ms` | `5.07 GB` |
| **`fovea-deep` (`FP8`, 4 loops)** | `0` | **73.36%** | `73.98%` | `61.75%` | `0.0822` | `4.00` | `105.5 ms` | **`2.91 GB`** |
| **`fovea-adaptive` (`FP8`, `thr=0.90`)** | `0` | **73.34%** | `73.98%` | `61.25%` | **0.0799** | `2.98` | **85.2 ms** | **`2.91 GB`** |

*Latent loop scaling on DecisionBench (`bf16`): `ut1 = 55.10%` → `ut2 = 69.71%` → `ut3 = 72.52%` → **`ut4 = 73.61%`** (`5,673` fixed / `1,081` broke, **+4,592 net**). Live adaptive `p50` measured on a 1,000-example evenly-spaced GPU sample; accuracy, ECE, and mean loops are exact across all 23,900 rows.*

### JevBench v1 — Public English Split (`n = 231`, one-shot)

| Configuration | Output Tokens | Overall (`231`) | Easy (`48`) | Standard (`72`) | Hard (`111`) | Overall ECE | Mean Loops | Live `p50` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fovea-deep` (`bf16`, 4 loops)** | `0` | **87.88%** | **100.0%** | **97.22%** | **76.58%** | **0.0331** | `4.00` | `85.8 ms` | `5.00 GB` |
| **`fovea-adaptive` (`bf16`, `thr=0.90`)** | `0` | **86.58%** | **100.0%** (`1.31`L) | **97.22%** (`2.82`L) | `73.87%` (`2.93`L) | **0.0318** | `2.56` | `70.9 ms` | `5.00 GB` |
| **`fovea-deep` (`FP8`, 4 loops)** | `0` | **87.88%** | **100.0%** | **97.22%** | **76.58%** | `0.0568` | `4.00` | `77.5 ms` | **`2.85 GB`** |
| **`fovea-adaptive` (`FP8`, `thr=0.90`)** | `0` | **86.15%** | **100.0%** (`1.38`L) | **97.22%** (`2.81`L) | `72.97%` (`2.92`L) | `0.0638` | `2.56` | **58.0 ms** | **`2.85 GB`** |

*Latent loop scaling on JevBench (`bf16`): `ut1 = 58.44%` → `ut2 = 82.68%` → `ut3 = 84.85%` → **`ut4 = 87.88%`** (`73` fixed / `4` broke, **+69 net**).*

### Multi-Question Prefix Caching (Public DecisionBench Document)

Measured on public DecisionBench document `document-workflow-corporate_lobbying-000075` (`7,250` chars, `5` distinct typed questions):
- **`bf16` (`fovea-deep`):** `2,325.6 ms → 886.2 ms` (**`2.62×` speedup**, `4/5` cache hits).
- **`FP8` (`fovea-deep`):** `1,608.3 ms → 718.1 ms` (**`2.24×` speedup**, `4/5` cache hits).

## 7. Known Limitations

- Context window is truncated to 4,096 tokens (75% head + 25% tail preservation). Very long documents beyond 4k tokens should be chunked upstream.
- Because `fovea-deep` executes 192 effective Transformer layers, fixed-depth latency (`~86–150 ms` p50 in bf16) is higher than shallow single-pass models; enabling `--fp8`, `fovea-adaptive`, and Prefix Caching reduces latency substantially (`~58–85 ms` p50 single-question, `~2.2×–2.6×` faster on multi-question requests).
- Deterministic facts cover standard Gregorian dates and common currencies (`$`, `€`, `£`, `¥`, `USD`, `EUR`, `GBP`, `CAD`, `AUD`, `CHF`); domain-specific holiday calendars are not hardcoded.
- DecisionBench numbers are self-reported local evaluations over the full `23,900`-row public dataset via `scripts/evaluate.py` (with 4,096-token truncation), not official submissions run through the `Hanno-Labs/decision-bench` harness (both `Hanno-Labs/decision-bench` and `Hanno-Labs/decision-bench-results` were archived read-only on Nov 25, 2026).
- Public JevBench evaluation covers the `231`-case public English split only; private/hidden JevBench v1.5 splits are not accessible locally and require external evaluation by the benchmark maintainers.

## 8. License & Attribution

Code, adapter weights, and documentation are released under the **Apache-2.0** license, matching the upstream `ByteDance/Ouro-2.6B` base model. Fovea is an independent project and is not affiliated with or endorsed by ByteDance.

## Quick Start

```bash
git clone https://github.com/hectormh88/fovea.git && cd fovea && uv sync
uv run fovea serve --adapter hectormh/fovea-2.6b --fp8
```

Code repository: https://github.com/hectormh88/fovea
