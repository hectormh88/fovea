# Fovea

**An adaptive-depth looped typed-decision engine that focuses latent compute on hard decisions — zero output tokens, single 2.6B model.**

**Fovea v0.2** classifies and scores structured decisions (`choice`, `noul` boolean, and `score` ordinal) with native calibrated probability distributions (`sum == 1.0`) and **zero generated tokens**. Built on the native Universal Transformer architecture of **`ByteDance/Ouro-2.6B`** (48 shared layers iterated 1 to 4 times = up to **192 effective layers**), Fovea adapts its internal reasoning depth per request: routine inputs settle in 1–2 loops, while ambiguous or policy-heavy decisions focus deeper up to 4 loops before committing.

It implements the **TypeSafe `/v1/systemone`** wire protocol out of the box, fits in **`~2.8 GB` peak VRAM** with CPU-merged native **FP8** quantization (`~5.0 GB` in bf16), and accelerates multi-question `/v1/systemone` requests by **`2.9×–3.2×`** via lazy per-loop GPU **Prefix Caching**.

---

## Architecture

```mermaid
flowchart LR
    REQ["Typed Decision Request<br/>(state + choice / noul / score)<br/>State-First Prompt + Deterministic Facts"]
    REQ --> CACHE{"Looped Prefix Cache<br/>(shared state KV per loop)"}
    CACHE --> CORE["Ouro-2.6B Shared Core<br/>48 Transformer Layers (LoRA merged)<br/>Compact 32-Symbol Readout Head"]
    CORE --> GATE{"Per-Type &amp; Length-Aware<br/>Calibrated Confidence &gt;= thr?<br/>(loop 1..3)"}
    GATE -->|"Yes (routine)"| OUT["Calibrated Probs<br/>+ Label + loops_used<br/>(0 output tokens)"]
    GATE -->|"No (ambiguous)"| CORE
    GATE -->|"loop == max_loops (4)"| OUT
```

### Operating Profiles

Clients select the compute-depth profile via the `"model"` field in `POST /v1/systemone` or `POST /v1/decide`:

| Profile | Max Loops | Early-Exit Policy | Best For |
|---|---:|---|---|
| **`fovea-adaptive`** *(default)* | `4` | Calibrated confidence `>= 0.90` | Balanced production serving — cuts loops to ~2.56–2.96 with minimal accuracy drop |
| **`fovea-deep`** | `4` | Disabled (always 4 loops / 192 effective layers) | Peak accuracy and calibration on hard multi-rule decisions |
| **`fovea-fast`** | `4` | Calibrated confidence `>= 0.85` | Lower latency (~2.6–2.7 loops average) |
| **`fovea-ut1` / `ut2` / `ut3`** | `1` / `2` / `3` | Disabled (fixed depth) | Deterministic latency budgets |

---

## Benchmark Summary (v0.2)

Evaluated on **JevBench v1 public (`n = 231`, one-shot)**, **DecisionBench (`n = 5,000`, zero-shot)**, and a held-out realistic validation test split (**`RealVal-test`, `n = 1,532`**, zero overlap with training or benchmarks) on an RTX 4070 Ti SUPER:

| Profile / Precision | Output Tokens | JevBench Overall | JevBench Easy / Std / Hard | JevBench ECE | RealVal-test (Overall / `>1k` tok) | DecisionBench (`5k`) | Live `p50` (`RV` / `JB`) | Peak VRAM |
|---|---:|---:|---|---:|---|---:|---:|---:|
| **`fovea-deep`** (`bf16`, 4 loops) | `0` | **87.88%** | `100.0%` / **97.22%** / `76.58%` | **0.0331** | **84.07%** / **91.00%** (`ECE 0.0150`) | **71.18%** | `149.2` / `85.8 ms` | `4.94–5.07 GB` |
| **`fovea-adaptive`** (`bf16`, `thr=0.90`) | `0` | **86.58%** | `2.56` mean loops | **0.0318** | **83.36%** (`ECE 0.0123`, `2.94` loops) | **70.80%** (`2.93` loops) | `89.3` / `71.2 ms` | `4.94–5.07 GB` |
| **`fovea-deep` FP8** (`--fp8`, 4 loops) | `0` | **87.88%** | `100.0%` / **97.22%** / `76.58%` | `0.0568` | **84.20%** / `89.10%` (`ECE 0.0215`) | **70.78%** | `104.0` / `77.6 ms` | **`2.79–2.91 GB`** |
| **`fovea-adaptive` FP8** (`--fp8`, `thr=0.90`) | `0` | **86.15%** | `2.56` mean loops | `0.0638` | **83.62%** (`ECE 0.0268`, `2.96` loops) | **70.56%** (`2.97` loops) | **77.6** / **58.0 ms** | **`2.79–2.91 GB`** |

### Multi-Question Prefix Caching (`5` Questions on `8.3k`-Char State)

Lazy per-loop GPU KV caching (`LoopedPrefixCache`, LRU bounded by `--prefix-cache-max-tokens 4096`) reuses the shared state prefix across questions on the same document:

| Precision | Uncached (`5` Qs) | Cached (`5` Qs, `4` hits) | Speedup |
|---|---:|---:|---:|
| **`bf16`** (`fovea-deep`) | `5,202.0 ms` | **`1,615.5 ms`** | **`3.22×`** |
| **`FP8`** (`fovea-deep`) | `3,733.8 ms` | **`1,269.5 ms`** | **`2.94×`** |

### Latent Loop Scaling (`ut=1 → ut=4`, `bf16`)

Every additional internal loop strictly improves accuracy and calibration with zero generated tokens:

| Benchmark | `ut=1` (48 layers) | `ut=2` (96 layers) | `ut=3` (144 layers) | **`ut=4` (192 layers)** | Fixed / Broke (`ut1 → ut4`) |
|---|---:|---:|---:|---:|---:|
| **JevBench (`n = 231`)** | `58.44%` | `82.68%` | `84.85%` | **87.88%** | `73 / 4` (**+69 net**) |
| **RealVal-test (`n = 1,532`)** | `61.42%` | `78.66%` | `83.68%` | **84.07%** | `428 / 82` (**+346 net**) |
| **DecisionBench (`n = 5,000`)** | `52.54%` | `66.34%` | `69.90%` | **71.18%** | `1,202 / 250` (**+952 net**) |

See [`MODEL_CARD.md`](MODEL_CARD.md) for complete training provenance, anti-contamination screening, per-type/length calibration, and limitations.

---

## Quick Start

### 1. Install

Requires Python 3.12–3.13, CUDA 12.8+, and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

Place the trained adapter under `weights/fovea-2.6b/` (see [`weights/README.md`](weights/README.md)). The base model (`ByteDance/Ouro-2.6B`) is downloaded automatically from Hugging Face Hub on first launch.

### 2. Start the `/v1/systemone` Server

```bash
# Adaptive-depth serving (bf16, ~5.0 GB VRAM, 0 output tokens)
uv run fovea serve --host 0.0.0.0 --port 8088

# Native FP8 linear quantization on SM 8.9+ GPUs (~2.8 GB peak VRAM, ~1.3x faster)
uv run fovea serve --host 0.0.0.0 --port 8088 --fp8

# Customize default profile, early-exit threshold, or prefix-cache budget
uv run fovea serve --profile fovea-adaptive --exit-threshold 0.90 --prefix-cache-max-tokens 4096 --fp8
```

### 3. Call `/v1/systemone`

```bash
curl -s http://127.0.0.1:8088/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "fovea-adaptive",
    "state": "Please send me a copy of last month'\''s invoice.",
    "questions": {
      "decision": {
        "type": "choice",
        "instructions": "Route this customer message to the right queue.",
        "criteria": {
          "billing": "Invoices, receipts, charges, or payments",
          "shipping": "Delivery, tracking, or lost parcels",
          "other": "Anything else"
        }
      }
    }
  }'
```

### 4. CLI One-Shot Decision

```bash
echo '{"state": "Package arrived on time with no damage.", "question": {"type": "noul", "instructions": "Did the delivery succeed?"}}' \
  | uv run fovea decide --fp8
```

---

## Training, Evaluation & Tests

```bash
# Train / fine-tune adapter (supports truncated or full BPTT + native early-exit gate)
uv run python scripts/train.py \
  --train-jsonl /path/to/train.jsonl.gz \
  --dev-jsonl /path/to/dev.jsonl.gz \
  --out-dir runs/fovea-run

# Evaluate (per-loop metrics, per-type/length calibration, live early exit, optional --fp8)
uv run python scripts/evaluate.py \
  --adapter weights/fovea-2.6b \
  --dataset-jsonl /path/to/eval.jsonl.gz \
  --temps-json calibration.json \
  --early-exit-conf 0.90 \
  --fp8

# Run unit + GPU integration tests
uv run python -m unittest discover -s tests -v
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
