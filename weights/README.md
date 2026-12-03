# Fovea Adapter Weights

Place the trained `Fovea` LoRA adapter and compact 32-symbol readout head under `weights/fovea-2.6b/`:

```text
weights/fovea-2.6b/
├── adapter_config.json
├── adapter_model.safetensors
├── opt_head.pt
└── ouro_config.json
```

The upstream base model (`ByteDance/Ouro-2.6B`, Apache-2.0) is fetched automatically from Hugging Face Hub on first load. Binary weight files (`*.safetensors`, `*.pt`) are excluded from git tracking via `.gitignore`.
