"""End-to-end GPU tests for Fovea engine, adaptive early exit, FP8, and `/v1/systemone` HTTP server."""
from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from fovea import Fovea, FoveaConfig
from fovea.fp8 import is_fp8_supported
from fovea.server import create_server


def _http_json(url: str, body: dict | None = None, headers: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


class TestFoveaServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Fovea(FoveaConfig(adapter_dir="weights/fovea-2.6b", calibration_path="calibration.json"))
        cls.server = create_server(cls.engine, host="127.0.0.1", port=0, api_key="test-token")
        cls.port = cls.server.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.engine.close()

    def test_health_and_auth(self):
        code, body = _http_json(f"{self.base}/health")
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["adapter_loaded"])
        self.assertIn("fovea-adaptive", body["profiles"])
        self.assertIn("prefix_cache", body)
        self.assertIn("vram_allocated_mb", body)
        self.assertIn("cached_bytes", body["prefix_cache"])
        self.assertEqual(body["prefix_cache"]["kv_quant"], "fp8")

        code, _ = _http_json(f"{self.base}/v1/systemone", {"state": "x", "questions": {}})
        self.assertEqual(code, 401)

    def test_systemone_choice_noul_score(self):
        hdr = {"Authorization": "Bearer test-token"}

        # Choice
        code, body = _http_json(
            f"{self.base}/v1/systemone",
            {
                "model": "fovea-adaptive",
                "state": "Please send me a copy of last month's invoice.",
                "questions": {
                    "decision": {
                        "type": "choice",
                        "instructions": "Route this customer message to the right queue.",
                        "criteria": {
                            "billing": "Invoices, receipts, or payments",
                            "shipping": "Delivery or tracking",
                            "other": "Anything else",
                        },
                    }
                },
            },
            headers=hdr,
        )
        self.assertEqual(code, 200)
        ans = body["answers"]["decision"]
        self.assertEqual(ans["type"], "choice")
        self.assertEqual(ans["choice"], "billing")
        self.assertAlmostEqual(sum(ans["probabilities"].values()), 1.0, places=6)
        self.assertEqual(body["usage"]["output_tokens"], 0)
        self.assertGreaterEqual(body["metadata"]["loops_used"]["decision"], 1)
        self.assertLessEqual(body["metadata"]["loops_used"]["decision"], 4)

        # Noul
        code, body = _http_json(
            f"{self.base}/v1/systemone",
            {
                "model": "fovea-adaptive",
                "state": "The package was delivered on time with zero damage.",
                "questions": {
                    "ok": {
                        "type": "noul",
                        "instructions": "Did the delivery succeed without issues?",
                    }
                },
            },
            headers=hdr,
        )
        self.assertEqual(code, 200)
        ans = body["answers"]["ok"]
        self.assertEqual(ans["type"], "noul")
        self.assertGreater(ans["noul"], 0.5)
        self.assertAlmostEqual(sum(ans["probabilities"].values()), 1.0, places=6)

        # Score
        code, body = _http_json(
            f"{self.base}/v1/systemone",
            {
                "model": "fovea-deep",
                "state": "Customer review: Best purchase I have made all year, works flawlessly!",
                "questions": {
                    "rating": {
                        "type": "score",
                        "instructions": "Rate sentiment from 0 (very negative) to 2 (very positive).",
                        "criteria": ["Very negative", "Neutral", "Very positive"],
                    }
                },
            },
            headers=hdr,
        )
        self.assertEqual(code, 200)
        ans = body["answers"]["rating"]
        self.assertEqual(ans["type"], "score")
        self.assertEqual(ans["score"], 2)
        self.assertEqual(body["metadata"]["loops_used"]["rating"], 4)

    def test_adaptive_vs_fixed_loop_profiles(self):
        hdr = {"Authorization": "Bearer test-token"}
        req = {
            "state": "Please send me a copy of last month's invoice.",
            "question": {
                "type": "choice",
                "instructions": "Route this customer message.",
                "criteria": {"billing": "Invoices or payments", "shipping": "Delivery"},
            },
        }
        code, d_ut1 = _http_json(f"{self.base}/v1/decide", {**req, "model": "fovea-ut1"}, headers=hdr)
        self.assertEqual(code, 200)
        self.assertEqual(d_ut1["loops_used"], 1)

        code, d_deep = _http_json(f"{self.base}/v1/decide", {**req, "model": "fovea-deep"}, headers=hdr)
        self.assertEqual(code, 200)
        self.assertEqual(d_deep["loops_used"], 4)
        self.assertEqual(d_deep["exit_reason"], "max_loops")

        code, d_fast = _http_json(f"{self.base}/v1/decide", {**req, "model": "fovea-fast"}, headers=hdr)
        self.assertEqual(code, 200)
        self.assertEqual(d_fast["label"], "billing")
        self.assertLess(d_fast["loops_used"], 4)
        self.assertEqual(d_fast["exit_reason"], "confidence_threshold")

    def test_prefix_cache_hit_and_parity(self):
        long_state = "Policy section: " + ("All enterprise refunds require manager approval within 14 business days. " * 25)
        q1 = {"type": "noul", "instructions": "Does the policy require manager approval?"}
        q2 = {"type": "choice", "instructions": "What is the topic?", "criteria": {"refunds": "Refund policy", "shipping": "Delivery"}}
        self.engine.prefix_cache.clear()
        # Default mode ("multi"): a single-question request must NOT allocate any cached KV
        o0 = self.engine.decide(long_state, q1, model="fovea-deep")
        self.assertFalse(o0.prefix_cache_hit)
        self.assertEqual(self.engine.prefix_cache.stats()["entries"], 0)
        # Explicit opt-in caches (FP8 KV) and the second question hits
        o1 = self.engine.decide(long_state, q1, model="fovea-deep", use_prefix_cache=True)
        o2 = self.engine.decide(long_state, q2, model="fovea-deep", use_prefix_cache=True)
        self.assertFalse(o1.prefix_cache_hit)
        self.assertTrue(o2.prefix_cache_hit)
        self.assertGreater(self.engine.prefix_cache.stats()["cached_bytes"], 0)
        self.engine.prefix_cache.clear()
        o2_uncached = self.engine.decide(long_state, q2, model="fovea-deep")
        max_diff = max(abs(o2.probabilities[k] - o2_uncached.probabilities[k]) for k in o2.probabilities)
        self.assertLess(max_diff, 0.01)

        # Multi-question /v1/systemone auto-enables the cache and exposes telemetry
        self.engine.prefix_cache.clear()
        resp = self.engine.decide_systemone(long_state, {"a": q1, "b": q2}, model="fovea-deep")
        self.assertEqual(resp["metadata"]["prefix_cache_hits"], 1)
        for key in ("truncated", "original_tokens", "kv_cache_bytes", "peak_vram_mb"):
            self.assertIn(key, resp["metadata"])
        self.assertFalse(resp["metadata"]["truncated"]["a"])
        self.engine.prefix_cache.clear()

    def test_fp8_inference_smoke(self):
        if not is_fp8_supported("cuda"):
            self.skipTest("CUDA SM 8.9+ required for native FP8")
        import torch
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with Fovea(FoveaConfig(adapter_dir="weights/fovea-2.6b", calibration_path="calibration.json", fp8=True)) as eng:
            self.assertGreater(eng.model._fp8_layers, 0)
            out = eng.decide(
                "Please send me a copy of last month's invoice.",
                {
                    "type": "choice",
                    "instructions": "Route this customer message.",
                    "criteria": {"billing": "Invoices or payments", "shipping": "Delivery"},
                },
                model="fovea-adaptive",
            )
            self.assertEqual(out.label, "billing")
            self.assertAlmostEqual(sum(out.probabilities.values()), 1.0, places=6)
            self.assertEqual(out.output_tokens, 0)
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            self.assertLess(peak_gb, 8.6)  # includes bf16 class server (~5.0 GB) + FP8 (~2.8 GB)


if __name__ == "__main__":
    unittest.main()
