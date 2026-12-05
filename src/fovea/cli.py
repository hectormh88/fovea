"""Command-line interface for Fovea (`fovea serve` and `fovea decide`)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .engine import MODEL_PROFILES, Fovea, FoveaConfig
from .server import create_server


def _add_engine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--adapter",
        default=os.environ.get("FOVEA_ADAPTER", "weights/fovea-2.6b"),
        help="Local adapter directory or Hugging Face Hub repo ID (or set FOVEA_ADAPTER)",
    )
    parser.add_argument(
        "--revision",
        default=os.environ.get("FOVEA_REVISION") or None,
        help="Optional Hugging Face Hub commit SHA/tag for immutable adapter pinning",
    )
    parser.add_argument("--calibration", default="calibration.json", help="Per-loop temperature calibration JSON")
    parser.add_argument("--profile", default="fovea-adaptive", choices=sorted(MODEL_PROFILES.keys()), help="Default operating profile")
    parser.add_argument("--max-loops", type=int, default=4, choices=[1, 2, 3, 4], help="Maximum internal reasoning loops (1..4)")
    parser.add_argument("--exit-threshold", type=float, default=0.95, help="Calibrated confidence threshold for dynamic early exit")
    parser.add_argument("--fp8", action="store_true", help="Quantize merged linear layers to native FP8 on SM 8.9+ GPUs (~3 GB VRAM)")
    parser.add_argument("--prefix-cache-max-tokens", type=int, default=16384, help="Max total cached prefix tokens across LRU entries (0 to disable)")
    parser.add_argument("--prefix-cache-mode", default="multi", choices=["multi", "auto", "off"], help="multi: cache only multi-question requests (default); auto: also cache long single questions; off")
    parser.add_argument("--prefix-cache-max-mb", type=int, default=None, help="Prefix-cache byte budget in MiB (default: auto, free-VRAM aware, <= 3 GiB; 0 disables)")
    parser.add_argument("--kv-quant", default="fp8", choices=["fp8", "bf16"], help="Storage precision of cached prefix KV (fp8 halves cache memory)")
    parser.add_argument("--max-len", type=int, default=8192, help="Maximum prompt tokens before head+tail truncation (response reports `truncated`)")
    parser.add_argument("--stability-kl-max", type=float, default=0.10, help="Max KL(p_u || p_{u-1}) for a stability-gated early exit at loops 2-3 (adaptive profile)")
    parser.add_argument("--no-facts", action="store_true", help="Disable deterministic calendar/currency/verification facts")
    parser.add_argument("--device", default="cuda", help="Inference device (default: cuda)")


def _cfg_from_args(args: argparse.Namespace) -> FoveaConfig:
    return FoveaConfig(
        adapter_dir=args.adapter,
        adapter_revision=args.revision,
        calibration_path=args.calibration,
        device=args.device,
        max_loops=args.max_loops,
        exit_threshold=args.exit_threshold,
        fp8=args.fp8,
        prefix_cache_max_tokens=args.prefix_cache_max_tokens,
        prefix_cache_mode=args.prefix_cache_mode,
        prefix_cache_max_mb=args.prefix_cache_max_mb,
        kv_quant=args.kv_quant,
        max_len=args.max_len,
        stability_kl_max=args.stability_kl_max,
        universal_facts=not args.no_facts,
        default_profile=args.profile,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fovea", description="Fovea adaptive-depth looped typed-decision engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Start the TypeSafe /v1/systemone and /v1/decide HTTP server")
    _add_engine_args(p_serve)
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p_serve.add_argument("--port", type=int, default=8088, help="Bind port (default: 8088)")
    p_serve.add_argument("--api-key", default=None, help="Optional Bearer token (or set FOVEA_API_KEY)")

    p_dec = sub.add_parser("decide", help="Run a single decision from a JSON file or stdin")
    _add_engine_args(p_dec)
    p_dec.add_argument("--input", default="-", help="Path to JSON file with {state, question, labels?} or '-' for stdin")
    p_dec.add_argument("--model", default=None, help="Optional profile override (fovea-adaptive, fovea-deep, fovea-fast, ...)")

    args = parser.parse_args(argv)
    cfg = _cfg_from_args(args)

    with Fovea(cfg) as engine:
        if args.cmd == "serve":
            srv = create_server(engine, host=args.host, port=args.port, api_key=args.api_key)
            print(
                f"Fovea listening on http://{args.host}:{args.port} "
                f"(profile={cfg.default_profile}, max_loops={cfg.max_loops}, exit_thr={cfg.exit_threshold}, fp8={engine.model._fp8_layers > 0})",
                flush=True,
            )
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                srv.server_close()
            return 0

        if args.cmd == "decide":
            raw = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
            payload = json.loads(raw)
            out = engine.decide(
                payload["state"],
                payload["question"],
                labels=payload.get("labels"),
                model=args.model or payload.get("model"),
            )
            print(json.dumps(out.to_dict(), indent=2, ensure_ascii=False))
            return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
