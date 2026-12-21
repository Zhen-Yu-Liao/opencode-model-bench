import tempfile
import unittest
from pathlib import Path

from bench import data, eval as bench_eval, fit

QWEN8B = {"num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
          "hidden_size": 4096, "max_position_embeddings": 40960}
A100 = [{"index": "0", "name": "NVIDIA A100-SXM4-80GB", "capacity_mib": "81920", "driver": "x"}]
T4 = [{"index": "0", "name": "Tesla T4", "capacity_mib": "15360", "driver": "x"}]


def facts(gib):
    return lambda repo, rev: (int(gib * fit.GIB), QWEN8B)


class FitTests(unittest.TestCase):
    def test_kv_size_matches_the_model_shape(self):
        self.assertEqual(fit.kv_per_token(QWEN8B), 2 * 36 * 8 * 128 * 2)
        self.assertEqual(fit.kv_per_token({"text_config": QWEN8B}, kv_bytes=1), 36 * 8 * 128 * 2)

    def test_context_concurrency_and_refusal(self):
        m = {"hf_repo": "Qwen/Qwen3-8B", "max_tokens": 16384}
        big = fit.plan(m, 3000, 64, A100, facts(16.4))
        self.assertTrue(big["fits"])
        self.assertEqual(big["context"], 20480)
        self.assertLessEqual(big["concurrency"], 64)
        self.assertGreater(big["concurrency"], 8)
        small = fit.plan(m, 3000, 16, T4, facts(16.4))
        self.assertFalse(small["fits"])
        self.assertIn("KV cache", small["reason"])
        too_long = fit.plan({**m, "context": 8192}, 3000, 16, A100, facts(16.4))
        self.assertFalse(too_long["fits"])
        self.assertFalse(fit.plan(m, 10, 1, [], facts(1))["fits"])
        fp8 = fit.plan({**m, "vllm_args": ["--kv-cache-dtype", "fp8"]}, 3000, 64, A100, facts(16.4))
        self.assertGreater(fp8["kv_tokens"], big["kv_tokens"] * 1.9)

    def test_run_skips_a_model_that_cannot_be_checked(self):
        with tempfile.TemporaryDirectory() as t:
            data.save(Path(t, "m.json"), {"hf_repo": "org/none", "max_tokens": 64})
            data.save(Path(t, "eval.json"), {"suites": [{"repo": "suites/packs/smoke/v1"}],
                                             "models": {"m": "m.json"}, "speed_sample": 0})
            original = fit.plan
            fit.plan = lambda *a, **k: {"fits": False, "reason": "no GPU"}
            try:
                args = ["--config", str(Path(t, "eval.json")), "--store", t, "--out", str(Path(t, "out"))]
                self.assertEqual(bench_eval.main(["run", *args]), 2)
            finally:
                fit.plan = original
            self.assertFalse(Path(t, "results", "_versions").exists())


if __name__ == "__main__":
    unittest.main()
