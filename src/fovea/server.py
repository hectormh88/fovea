"""HTTP API server exposing TypeSafe-compatible `/v1/systemone`, `/v1/decide`, and `/health`."""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .engine import MODEL_PROFILES, Fovea


def create_server(
    engine: Fovea,
    host: str = "127.0.0.1",
    port: int = 8088,
    api_key: str | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to `host:port` serving Fovea."""
    expected_key = api_key if api_key is not None else os.environ.get("FOVEA_API_KEY", "")

    class FoveaHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not expected_key:
                return True
            auth = self.headers.get("Authorization", "")
            if auth == f"Bearer {expected_key}":
                return True
            self._send_json(401, {"error": "unauthorized"})
            return False

        def _read_json(self) -> dict[str, Any] | None:
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
                return body
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON request: {exc}"})
                return None

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/health"):
                self._send_json(200, {
                    "status": "ok",
                    "model": engine.model.model_name,
                    "adapter_loaded": True,
                    "fp8": engine.model._fp8_layers > 0,
                    "max_loops": engine.cfg.max_loops,
                    "exit_threshold": engine.cfg.exit_threshold,
                    "stability_kl_max": engine.cfg.stability_kl_max,
                    "max_len": engine.cfg.max_len,
                    "prefix_cache_mode": engine.cfg.prefix_cache_mode,
                    "vram_allocated_mb": round(engine._vram_mb()[0], 1),
                    "vram_reserved_mb": round(engine._vram_mb()[1], 1),
                    "prefix_cache": engine.cache_stats(),
                    "profiles": sorted(MODEL_PROFILES.keys()),
                })
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            body = self._read_json()
            if body is None:
                return

            if self.path == "/v1/systemone":
                if "state" not in body or "questions" not in body:
                    self._send_json(400, {"error": "missing required fields `state` and `questions`"})
                    return
                try:
                    resp = engine.decide_systemone(
                        body["state"],
                        body["questions"],
                        model=body.get("model"),
                        use_prefix_cache=body.get("cache_prefix"),
                    )
                    self._send_json(200, resp)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path == "/v1/decide":
                if "state" not in body or "question" not in body:
                    self._send_json(400, {"error": "missing required fields `state` and `question`"})
                    return
                try:
                    out = engine.decide(
                        body["state"],
                        body["question"],
                        labels=body.get("labels"),
                        model=body.get("model"),
                        use_prefix_cache=body.get("cache_prefix"),
                    )
                    self._send_json(200, out.to_dict())
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            self._send_json(404, {"error": "not found"})

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), FoveaHandler)
