# Fovea Adapter Weights

Place the trained `Fovea` LoRA adapter, compact 32-symbol readout head, and native early-exit gate under `weights/fovea-2.6b/`:

```text
weights/fovea-2.6b/
├── adapter_config.json
├── adapter_model.safetensors
├── calibration.json
├── early_exit_gate.pt
├── opt_head.pt
└── ouro_config.json
```

Alternatively, pass the **Hugging Face Hub** repository ID [`hectormh/fovea-2.6b`](https://huggingface.co/hectormh/fovea-2.6b) directly (with optional immutable `--revision`):

```bash
uv run fovea serve --adapter hectormh/fovea-2.6b --revision a3862274a7955a9a64cab174ae78263c2efeaafe --fp8
```

The upstream base model (`ByteDance/Ouro-2.6B`, Apache-2.0) and any Hub-hosted adapter are fetched automatically via `huggingface_hub` on first load. Binary weight files (`*.safetensors`, `*.pt`) are excluded from git tracking via `.gitignore`.
