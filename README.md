# Fovea

**An adaptive-depth looped typed-decision engine that focuses latent compute on hard decisions — zero output tokens, single 2.6B model.**

**Fovea** classifies and scores structured decisions (`choice`, `noul` boolean, and `score` ordinal) with native calibrated probability distributions (`sum == 1.0`) and **zero generated tokens**. Built on the native Universal Transformer architecture of **`ByteDance/Ouro-2.6B`** (48 shared layers iterated 1 to 4 times = up to **192 effective layers**), Fovea adapts its internal reasoning depth per request: routine inputs settle in 1–2 loops, while ambiguous or policy-heavy decisions focus deeper up to 4 loops before committing.

It implements the **TypeSafe `/v1/systemone`** wire protocol out of the box and fits comfortably in **`~5.0 GB` VRAM** (bf16) or even less with native **FP8** linear quantization.

---

## Architecture

```mermaid
flowchart LR
    REQ["Typed Decision Request<br/>(state + choice / noul / score)<br/>State-First Prompt + Deterministic Facts"]
    REQ --> CORE["Ouro-2.6B Shared Core<br/>48 Transformer Layers (LoRA merged)<br/>Compact 32-Symbol Readout Head"]
    CORE --> GATE{"Calibrated Confidence<br/>&gt;= exit_threshold?<br/>(loop 1..3)"}
    GATE -->|"Yes (routine)"| OUT["Calibrated Probs<br/>+ Label + loops_used<br/>(0 output tokens)"]
    GATE -->|"No (ambiguous)"| CORE
    GATE -->|"loop == max_loops (4)"| OUT
```

### Operating Profiles

Clients select the compute-depth profile via the `"model"` field in `POST /v1/systemone` or `POST /v1/decide`:

| Profile | Max Loops | Early-Exit Policy | Best For |
|---|---:|---|---|
| **`fovea-adaptive`** *(default)* | `4` | Calibrated confidence `>= 0.95` | Balanced production serving — skips unneeded loops with near-zero accuracy drop |
| **`fovea-deep`** | `4` | Disabled (always 4 loops / 192 effective layers) | Peak accuracy and calibration on hard multi-rule decisions |
| **`fovea-fast`** | `4` | Calibrated confidence `>= 0.85` | Lower latency (~2.5–2.8 loops average) |
| **`fovea-ut1` / `ut2` / `ut3`** | `1` / `2` / `3` | Disabled (fixed depth) | Deterministic latency budgets |

---

## Benchmark Summary

Evaluated on **JevBench v1 public (`n = 231`, one-shot)**, **DecisionBench (`n = 5,000`, zero-shot)**, and a held-out realistic validation test split (**`RealVal-test`, `n = 1,532`**, zero overlap with training or benchmarks) on an RTX 4070 Ti SUPER:

| Profile / Precision | Output Tokens | JevBench Overall | JevBench Easy / Std / Hard | JevBench ECE | RealVal-test (Overall / `>1k` tok) | DecisionBench (`5k`) | Live `p50` (`RV` / `JB`) | VRAM |
|---|---:|---:|---|---:|---|---:|---:|---:|
| **`fovea-deep`** (`bf16`, 4 loops) | `0` | **89.18%** | `100.0%` / `95.83%` / **80.18%** | **0.0354** | **84.53%** / **91.00%** | **70.90%** | `149.3` / `85.7 ms` | ~5.0 GB |
| **`fovea-adaptive`** (`bf16`, `thr=0.95`) | `0` | **88.31%** | `2.87` mean loops | 0.0515 | **84.27%** (`ECE 0.0221`) | **70.84%** | `104.3` / **74.6 ms** | ~5.0 GB |
| **`fovea-deep` FP8** (`--fp8`, 4 loops) | `0` | — | — | — | **84.40%** / **91.00%** (`ECE 0.0217`) | — | `104.7 ms` | ~4.9 GB* |
| **`fovea-adaptive` FP8** (`--fp8`, `thr=0.95`) | `0` | — | — | — | **84.27%** (`ECE 0.0168`, `3.30` loops) | — | **83.1 ms** | ~4.9 GB* |

*\*Peak VRAM in PyTorch reflects temporary bf16 load prior to in-place FP8 quantization.*

### Latent Loop Scaling (`ut=1 → ut=4`)

Every additional internal loop strictly improves accuracy and calibration with zero generated tokens:

| Benchmark | `ut=1` (48 layers) | `ut=2` (96 layers) | `ut=3` (144 layers) | **`ut=4` (192 layers)** | Fixed / Broke (`ut1 → ut4`) |
|---|---:|---:|---:|---:|---:|
| **JevBench (`n = 231`)** | `58.87%` | `80.95%` | `84.85%` | **89.18%** | `76 / 7` (**+69 net**) |
| **RealVal-test (`n = 1,532`)** | `60.70%` | `78.20%` | `83.81%` | **84.53%** | `446 / 79` (**+367 net**) |
| **DecisionBench (`n = 5,000`)** | `50.62%` | `65.10%` | `69.54%` | **70.90%** | `1,287 / 270` (**+1,017 net**) |

See [`MODEL_CARD.md`](MODEL_CARD.md) for complete training provenance, anti-contamination screening, per-loop calibration, and limitations.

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

# Native FP8 linear quantization on SM 8.9+ GPUs (RTX 40xx/50xx/H100, ~1.3x faster)
uv run fovea serve --host 0.0.0.0 --port 8088 --fp8

# Customize default profile or early-exit threshold
uv run fovea serve --profile fovea-deep --fp8
uv run fovea serve --profile fovea-adaptive --exit-threshold 0.90 --fp8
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
# Run unit + live GPU server + FP8 tests
uv run python -m unittest discover -s tests -v

# Evaluate on a JSONL dataset
uv run python scripts/evaluate.py \
  --adapter weights/fovea-2.6b \
  --dataset-jsonl path/to/eval.jsonl \
  --temps-json calibration.json \
  --early-exit-conf 0.95

# Train or fine-tune a Fovea adapter
uv run python scripts/train.py \
  --train-jsonl path/to/train.jsonl.gz \
  --dev-jsonl path/to/dev.jsonl.gz \
  --out-dir runs/fovea_custom \
  --ut-steps 4 --bptt-steps 2 --ut-weights 0,0,0.25,0.75
```

---

## License

Released under the **Apache-2.0** license (see [`LICENSE`](LICENSE)), matching the upstream `ByteDance/Ouro-2.6B` base model.
