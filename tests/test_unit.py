"""Fast unit tests for Fovea types, calibration, deterministic facts, metrics, and native FP8."""
from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn as nn

from fovea.facts import extract_facts, extract_question_facts
from fovea.fp8 import FP8Linear, dequantize_kv_fp8, is_fp8_supported, quantize_kv_fp8
from fovea.metrics import compute_metrics, effective_temperature, fit_calibration_on_dev, fit_temperature_on_dev
from fovea.model import FoveaCodec, LoopedPrefixCache, LoopedPrefixEntry, _ChunkedMLP, _exit_decision, _resolve_adapter_dir
from fovea.types import DecisionOutput, calibrated_probs, normalize_question


class TestTypesAndCalibration(unittest.TestCase):
    def test_calibrated_probs_exact_sum_and_tiebreak(self):
        probs, label, conf = calibrated_probs(np.array([1.0, 1.0, 0.0]), ["beta", "alpha", "gamma"], temperature=0.75)
        self.assertEqual(label, "alpha")
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertAlmostEqual(conf, probs["alpha"], places=6)

    def test_calibrated_probs_extreme_logits(self):
        probs, label, conf = calibrated_probs(np.array([1000.0, -1000.0]), ["a", "b"], temperature=0.7)
        self.assertEqual(label, "a")
        self.assertEqual(conf, 1.0)
        self.assertEqual(probs["b"], 0.0)

    def test_normalize_question_validation(self):
        rec = normalize_question("hello", {"type": "noul", "instructions": "Is it valid?"})
        self.assertEqual(rec["labels"], ["no", "yes"])
        with self.assertRaises(ValueError):
            normalize_question("hello", {"type": "invalid", "instructions": "?"})

    def test_systemone_answer_shapes_and_dict(self):
        out_c = DecisionOutput("billing", 0.96, {"billing": 0.96, "other": 0.04}, "choice", 2, 4, "confidence_threshold", False, 40, 0, 42.5)
        self.assertEqual(out_c.to_systemone_answer()["choice"], "billing")
        d = out_c.to_dict()
        self.assertEqual(d["loops_used"], 2)
        self.assertEqual(d["max_loops"], 4)
        self.assertEqual(d["exit_reason"], "confidence_threshold")
        self.assertEqual(d["usage"]["output_tokens"], 0)

        out_n = DecisionOutput("yes", 0.91, {"no": 0.09, "yes": 0.91}, "noul", 3, 4, "confidence_threshold", False, 35, 0, 55.0)
        self.assertAlmostEqual(out_n.to_systemone_answer()["noul"], 0.91, places=6)

        out_s = DecisionOutput("4", 0.80, {"1": 0.05, "2": 0.05, "3": 0.05, "4": 0.80, "5": 0.05}, "score", 4, 4, "max_loops", False, 50, 0, 88.0)
        self.assertEqual(out_s.to_systemone_answer()["score"], 4)


class TestFacts(unittest.TestCase):
    def test_dates_and_business_days(self):
        txt = "Order placed on 2024-03-01 and delivered on 2024-03-08. Policy allows 5 business days."
        blk = extract_facts(txt, universal=True)
        self.assertIsNotNone(blk)
        self.assertIn("2024-03-01", blk)
        self.assertIn("7 cal", blk)

    def test_currency_facts(self):
        txt = "Invoice subtotal $1,200.00 plus fee $150.00 minus credit $50.00."
        blk = extract_facts(txt, universal=True)
        self.assertIsNotNone(blk)
        self.assertIn("USD", blk)

    def test_short_text_returns_none(self):
        self.assertIsNone(extract_facts("Hello world", universal=True))

    def test_question_cross_date_facts(self):
        blk = extract_question_facts("Signed on 2025-01-10.", "Was 2025-01-20 within 10 days?", universal=True)
        self.assertIsNotNone(blk)
        self.assertIn("10 cal", blk)


class TestMetrics(unittest.TestCase):
    def test_compute_metrics_and_temp_fit(self):
        lgs = [[3.0, 0.0], [0.0, 3.0], [2.0, 0.5], [0.5, 2.0]]
        labs = [["a", "b"]] * 4
        exps = ["a", "b", "a", "b"]
        m = compute_metrics(lgs, labs, exps, temperature=1.0)
        self.assertEqual(m["acc"], 1.0)
        self.assertLess(m["nll"], 0.25)
        t = fit_temperature_on_dev(lgs, labs, exps)
        self.assertGreaterEqual(t, 0.40)
        self.assertLessEqual(t, 2.00)

    def test_effective_temperature_and_calibration_fit(self):
        self.assertAlmostEqual(effective_temperature(0.8, 256, length_alpha=0.2, length_pivot=512), 0.8, places=6)
        self.assertGreater(effective_temperature(0.8, 2048, length_alpha=0.2, length_pivot=512), 0.8)
        lgs = {
            1: [[1.0, 0.0], [0.0, 1.0]] * 12,
            2: [[2.5, 0.0], [0.0, 2.5]] * 12,
        }
        labs = [["no", "yes"]] * 24
        exps = ["no", "yes"] * 12
        qtypes = ["noul"] * 24
        lens = [200, 1500] * 12
        cal = fit_calibration_on_dev(lgs, labs, exps, qtypes, lens)
        self.assertIn("temperatures", cal)
        self.assertIn("per_type_temperatures", cal)
        self.assertIn("noul", cal["per_type_temperatures"])
        self.assertIn("length_alpha", cal)


class TestPrefixCacheUnit(unittest.TestCase):
    def test_lru_eviction_and_token_budget(self):
        cache = LoopedPrefixCache(max_entries=2, max_total_tokens=500)
        e1 = LoopedPrefixEntry(prefix_len=200, h_in=torch.zeros(1))
        e2 = LoopedPrefixEntry(prefix_len=200, h_in=torch.zeros(1))
        e3 = LoopedPrefixEntry(prefix_len=200, h_in=torch.zeros(1))
        cache.put((1,), e1)
        cache.put((2,), e2)
        self.assertIsNotNone(cache.get((1,)))  # touch (1,) so (2,) is LRU
        cache.put((3,), e3)  # evicts (2,) to stay under max_entries and max_total_tokens
        self.assertIsNotNone(cache.get((1,)))
        self.assertIsNone(cache.get((2,)))
        self.assertIsNotNone(cache.get((3,)))
        st = cache.stats()
        self.assertLessEqual(st.get("tokens", st.get("cached_tokens", cache._total_tokens)), 500)


class TestElasticMemory(unittest.TestCase):
    def test_kv_fp8_quant_roundtrip(self):
        torch.manual_seed(0)
        t = torch.randn(1, 16, 64, 128, dtype=torch.bfloat16)
        q, s = quantize_kv_fp8(t)
        back = dequantize_kv_fp8(q, s, torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(t.float().flatten(), back.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.999)
        stored = q.numel() * q.element_size() + s.numel() * s.element_size()
        self.assertLess(stored, 0.55 * t.numel() * t.element_size())

    def test_prefix_cache_byte_budget_eviction(self):
        cache = LoopedPrefixCache(max_entries=4, max_total_tokens=100000, max_bytes=3000)
        mk = lambda: LoopedPrefixEntry(prefix_len=10, h_in=torch.zeros(1000, dtype=torch.uint8))
        for k in ((1,), (2,), (3,)):
            cache.put(k, mk())
        self.assertTrue(cache.sync((3,)))
        self.assertEqual(cache.stats()["cached_bytes"], 3000)
        cache.put((4,), mk())
        self.assertTrue(cache.sync((4,)))
        st = cache.stats()
        self.assertLessEqual(st["cached_bytes"], 3000)
        self.assertIsNone(cache.get((1,)))  # LRU evicted by byte budget
        self.assertIsNotNone(cache.get((4,)))
        disabled = LoopedPrefixCache(max_bytes=0)
        self.assertFalse(disabled.enabled)

    def test_chunked_mlp_exact_parity(self):
        torch.manual_seed(0)
        mlp = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 32))
        x = torch.randn(1, 50, 32)
        with torch.no_grad():
            ref = mlp(x)
            out = _ChunkedMLP(mlp, chunk_size=16)(x)
        self.assertTrue(torch.allclose(ref, out, atol=1e-6))

    def test_codec_truncation_metadata(self):
        codec = FoveaCodec(max_len=256, universal_facts=False)
        long_rec = {
            "state": "alpha beta gamma delta " * 400,
            "question": {"type": "noul", "instructions": "Is it long?"},
            "labels": ["no", "yes"],
        }
        *_, orig, trunc = codec.encode_split_with_meta(long_rec, max_len=256)
        self.assertTrue(trunc)
        self.assertGreater(orig, 256)
        short_rec = dict(long_rec, state="short")
        p, t, _, _, orig2, trunc2 = codec.encode_split_with_meta(short_rec, max_len=256)
        self.assertFalse(trunc2)
        self.assertEqual(orig2, len(p) + len(t))

    def test_stability_exit_decision(self):
        gt = torch.tensor([0.0])
        # ut1: high confidence exits with confidence_threshold
        r1, p1 = _exit_decision(torch.tensor([[3.0, 0.0]]), gt, 0, 0.90, 1.0, None, 0.10, True, None)
        self.assertEqual(r1, "confidence_threshold")
        self.assertIsNotNone(p1)
        # ut2: high confidence (pmax ~0.953) but prev_p was uncertain (0.55/0.45 -> KL > 0.10) -> blocked
        prev_uncertain = torch.tensor([0.55, 0.45])
        r2_block, _ = _exit_decision(torch.tensor([[3.0, 0.0]]), gt, 1, 0.90, 1.0, None, 0.10, True, prev_uncertain)
        self.assertIsNone(r2_block)
        # ut2: high confidence + same argmax + low KL -> exits with confidence_stability
        prev_close = torch.tensor([0.93, 0.07])
        r2_ok, _ = _exit_decision(torch.tensor([[3.0, 0.0]]), gt, 1, 0.90, 1.0, None, 0.10, True, prev_close)
        self.assertEqual(r2_ok, "confidence_stability")
        # ut2: changed argmax -> blocked even with high confidence
        prev_flipped = torch.tensor([0.07, 0.93])
        r2_flip, _ = _exit_decision(torch.tensor([[3.0, 0.0]]), gt, 1, 0.90, 1.0, None, 0.10, True, prev_flipped)
        self.assertIsNone(r2_flip)


class TestAdapterResolution(unittest.TestCase):
    def test_resolve_local_and_hub_and_invalid(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(_resolve_adapter_dir(td), Path(td))

        with patch("huggingface_hub.snapshot_download", return_value="/tmp/mock_hf_adapter") as mock_dl:
            res = _resolve_adapter_dir("org/fovea-2.6b", revision="abc123")
            self.assertEqual(res, Path("/tmp/mock_hf_adapter"))
            mock_dl.assert_called_once_with(repo_id="org/fovea-2.6b", revision="abc123")

        with self.assertRaises(FileNotFoundError):
            _resolve_adapter_dir("/nonexistent/local/path/adapter")


class TestFP8(unittest.TestCase):
    def test_fp8_linear_accuracy_and_memory(self):
        if not is_fp8_supported("cuda"):
            self.skipTest("CUDA SM 8.9+ required for native FP8")
        torch.manual_seed(0)
        lin = nn.Linear(512, 512, bias=False, dtype=torch.bfloat16, device="cuda")
        fp8 = FP8Linear(lin).to("cuda")
        x = torch.randn(16, 512, dtype=torch.bfloat16, device="cuda")
        y_ref = lin(x).float()
        y_fp8 = fp8(x).float()
        cos = torch.nn.functional.cosine_similarity(y_ref.flatten(), y_fp8.flatten(), dim=0).item()
        self.assertGreater(cos, 0.995)
        self.assertLess(fp8.weight_fp8.nbytes, lin.weight.nbytes)


if __name__ == "__main__":
    unittest.main()
