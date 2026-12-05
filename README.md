# Fovea

**An adaptive-depth looped typed-decision engine that focuses latent compute on hard decisions — zero output tokens, single 2.6B model.**

**Fovea v0.2** classifies and scores structured decisions (`choice`, `noul` boolean, and `score` ordinal) with native calibrated probability distributions (`sum == 1.0`) and **zero generated tokens**. Built on the native Universal Transformer architecture of **`ByteDance/Ouro-2.6B`** (48 shared layers iterated 1 to 4 times = up to **192 effective layers**), Fovea adapts its internal reasoning depth per request: easy inputs settle in `~1.3` loops, while harder policy or multi-rule decisions focus deeper up to 4 loops before committing.

It implements the **TypeSafe `/v1/systemone`** wire protocol out of the box, fits in **`~2.85–2.91 GB` peak VRAM** with CPU-merged native **FP8** quantization (`~5.0 GB` in bf16), and accelerates multi-question `/v1/systemone` requests by **`2.24×–2.62×`** via lazy per-loop GPU **Prefix Caching**.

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
| **`fovea-adaptive`** *(default)* | `4` | Calibrated confidence `>= 0.90` | Balanced production serving — cuts loops to `~2.56–2.98` with `0.02–0.10 pp` drop on DecisionBench |
| **`fovea-deep`** | `4` | Disabled (always 4 loops / 192 effective layers) | Peak accuracy and calibration on hard multi-rule decisions |
| **`fovea-fast`** | `4` | Calibrated confidence `>= 0.85` | Lower latency for high-throughput routing |
| **`fovea-ut1` / `ut2` / `ut3`** | `1` / `2` / `3` | Disabled (fixed depth) | Deterministic latency budgets |

---

## Public Benchmarks (v0.2)

### Benchmark Scope

All reported numbers are measured **exclusively on public benchmarks** on a local RTX 4070 Ti SUPER (no internal or private validation sets are reported as benchmarks):

| Benchmark | Coverage | Split / Size | Protocol | Source |
|---|---|---|---|---|
| **DecisionBench** | **Full public corpus** | `23,900 / 23,900` rows (`22,700` Applied + `1,200` Reasoning, 43 tasks, 27 families, 28 domains) | Zero-shot (`0` overlap verified); self-reported local evaluation via `scripts/evaluate.py` (4,096-token truncation), not run through the official `Hanno-Labs/decision-bench` harness or leaderboard (repos archived Nov 25, 2026) | [HF Dataset](https://huggingface.co/datasets/Hanno-Labs/decision-bench) · [GitHub](https://github.com/Hanno-Labs/decision-bench) |
| **JevBench v1 (`en/`)** | **Public English split only** | `231` cases (`48` Easy, `72` Original/Standard, `111` Hard) | One-shot (`0` overlap verified); **private/hidden JevBench v1.5 leaderboard split is not included** and remains for external evaluation by benchmark maintainers | Public `en/` split |

### Main Results (`bf16` & `FP8`)

| Profile / Precision | Output Tokens | DecisionBench Full (`23,900`) | DB Applied (`22,700`) / Reasoning (`1,200`) | DB ECE | JevBench Public `en/` (`231`) | JevBench Easy / Std / Hard | JevBench ECE | Live `p50` (`DB` / `JB`) | Peak VRAM |
|---|---:|---:|---|---:|---:|---|---:|---:|---:|
| **`fovea-deep`** (`bf16`, 4 loops) | `0` | **73.61%** | **74.22%** / **62.17%** | `0.0826` | **87.88%** | `100.0%` / **97.22%** / **76.58%** | **0.0331** | `150.2` / `85.8 ms` | `5.00–5.07 GB` |
| **`fovea-adaptive`** (`bf16`, `thr=0.90`) | `0` | **73.51%** (`2.96` loops) | `74.17%` / `61.17%` | `0.0817` | **86.58%** (`2.56` loops) | `100.0%` (`1.31`L) / `97.22%` (`2.82`L) / `73.87%` (`2.93`L) | **0.0318** | `114.8` / `70.9 ms` | `5.00–5.07 GB` |
| **`fovea-deep` FP8** (`--fp8`, 4 loops) | `0` | **73.36%** | `73.98%` / `61.75%` | `0.0822` | **87.88%** | `100.0%` / **97.22%** / **76.58%** | `0.0568` | `105.5` / `77.5 ms` | **`2.85–2.91 GB`** |
| **`fovea-adaptive` FP8** (`--fp8`, `thr=0.90`) | `0` | **73.34%** (`2.98` loops) | `73.98%` / `61.25%` | **0.0799** | **86.15%** (`2.56` loops) | `100.0%` (`1.38`L) / `97.22%` (`2.81`L) / `72.97%` (`2.92`L) | `0.0638` | **85.2** / **58.0 ms** | **`2.85–2.91 GB`** |

*Adaptive latency `p50` on DecisionBench is measured live on a 1,000-example evenly-spaced GPU sample; accuracy, ECE, and mean loops are exact across all 23,900 rows.*

### Multi-Question Prefix Caching (`5` Questions on Public DecisionBench Document)

Lazy per-loop GPU KV caching (`LoopedPrefixCache`, LRU bounded by `--prefix-cache-max-tokens 4096`) reuses the shared state prefix across questions on the same document (measured on public DecisionBench doc `document-workflow-corporate_lobbying-000075`, `7,250` chars):

| Precision | Uncached (`5` Qs) | Cached (`5` Qs, `4` hits) | Speedup |
|---|---:|---:|---:|
| **`bf16`** (`fovea-deep`) | `2,325.6 ms` | **`886.2 ms`** | **`2.62×`** |
| **`FP8`** (`fovea-deep`) | `1,608.3 ms` | **`718.1 ms`** | **`2.24×`** |

### Latent Loop Scaling (`ut=1 → ut=4`, `bf16`)

Every additional internal loop strictly improves accuracy with zero generated tokens:

| Public Benchmark | `ut=1` (48 layers) | `ut=2` (96 layers) | `ut=3` (144 layers) | **`ut=4` (192 layers)** | Fixed / Broke (`ut1 → ut4`) |
|---|---:|---:|---:|---:|---:|
| **DecisionBench Full (`n = 23,900`)** | `55.10%` | `69.71%` | `72.52%` | **73.61%** | `5,673 / 1,081` (**+4,592 net**) |
| **JevBench Public `en/` (`n = 231`)** | `58.44%` | `82.68%` | `84.85%` | **87.88%** | `73 / 4` (**+69 net**) |

See [`MODEL_CARD.md`](MODEL_CARD.md) for complete training provenance, anti-contamination screening, calibration methodology, and limitations.

---

## Quick Start

### 1. Install

Requires Python 3.12–3.13, CUDA 12.8+, and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

Place the trained adapter under `weights/fovea-2.6b/` (see [`weights/README.md`](weights/README.md)) or load it directly from Hugging Face Hub: [`hectormh/fovea-2.6b`](https://huggingface.co/hectormh/fovea-2.6b) (pinned revision `a3862274a7955a9a64cab174ae78263c2efeaafe`). Both the adapter and base model (`ByteDance/Ouro-2.6B`) are downloaded automatically on first launch.

### 2. Start the `/v1/systemone` Server

```bash
# Adaptive-depth serving (bf16, ~5.0 GB VRAM, 0 output tokens)
uv run fovea serve --host 0.0.0.0 --port 8088

# Native FP8 linear quantization on SM 8.9+ GPUs (~2.85-2.91 GB peak VRAM, ~1.3x faster)
uv run fovea serve --host 0.0.0.0 --port 8088 --fp8

# Customize default profile, early-exit threshold, prefix-cache budget, or load directly from Hugging Face Hub
uv run fovea serve --adapter hectormh/fovea-2.6b --revision a3862274a7955a9a64cab174ae78263c2efeaafe --profile fovea-adaptive --fp8

# Or run via Docker (CUDA 12.8 runtime, FP8 enabled by default, fetches hectormh/fovea-2.6b automatically)
docker build -t fovea:0.2 .
docker run --gpus all -p 8088:8088 fovea:0.2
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
