import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import FakeModel  # noqa: E402

from bench import data, eval as bench_eval, evalrun, fit, launch, packs  # noqa: E402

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

    def test_kv_heads_replicate_and_busy_gpus_are_refused(self):
        few = {**QWEN8B, "num_key_value_heads": 2}
        self.assertEqual(fit.kv_per_token(few, tp=4), 2 * 36 * 4 * 128 * 2)  # one head per rank, four ranks
        busy = [{**A100[0], "used_mib": 30000}]
        p = fit.plan({"hf_repo": "Qwen/Qwen3-8B", "max_tokens": 1024}, 100, 8, busy, facts(16.4))
        self.assertFalse(p["fits"])
        self.assertIn("占用", p["reason"])

    def test_launch_context_and_local_checkpoints(self):
        m = {"hf_repo": "Qwen/Qwen3-8B", "max_tokens": 1024, "vllm_args": ["--max-model-len", "2048"]}
        self.assertEqual(fit.plan(m, 512, 4, T4, facts(10.6))["context"], 2048)  # as the server is started
        with tempfile.TemporaryDirectory() as t:
            Path(t, "model.safetensors").write_bytes(b"x" * 1000)
            data.save(Path(t, "config.json"), QWEN8B)
            self.assertEqual(fit.hub_facts(t), (1000, QWEN8B))  # read from disk, no Hub request

    def test_context_concurrency_and_refusal(self):
        m = {"hf_repo": "Qwen/Qwen3-8B", "max_tokens": 16384}
        big = fit.plan(m, 3000, 64, A100, facts(16.4))
        self.assertTrue(big["fits"])
        self.assertEqual(big["context"], 20480)
        self.assertEqual(big["concurrency"], 2 * big["kv_tokens"] // big["context"])  # the cache, not the 64 asked
        self.assertLess(big["concurrency"], 64)
        small = fit.plan(m, 3000, 16, T4, facts(16.4))
        self.assertFalse(small["fits"])
        self.assertIn("KV cache", small["reason"])
        too_long = fit.plan({**m, "context": 8192}, 3000, 16, A100, facts(16.4))
        self.assertFalse(too_long["fits"])
        self.assertFalse(fit.plan(m, 10, 1, [], facts(1))["fits"])
        fp8 = fit.plan({**m, "vllm_args": ["--kv-cache-dtype", "fp8"]}, 3000, 64, A100, facts(16.4))
        self.assertGreater(fp8["kv_tokens"], big["kv_tokens"] * 1.9)

    def test_second_review_fixes(self):
        m = {"hf_repo": "Qwen/Qwen3-8B", "max_tokens": 16384}
        tp2 = fit.plan({**m, "vllm_args": ["--tensor-parallel-size", "2"]}, 3000, 8, A100, facts(16.4))
        self.assertFalse(tp2["fits"])
        self.assertFalse(fit.plan(m, 3000, 8, A100, facts(0))["fits"])
        base = fit.plan(m, 3000, 8, A100, facts(16.4))
        fp8_ckpt = lambda repo, rev: (int(8.2 * fit.GIB), {**QWEN8B, "quantization_config": {"quant_method": "fp8"}})
        self.assertEqual(fit.plan({**m, "quantization": "fp8"}, 3000, 8, A100, fp8_ckpt)["weights_gib"], 8.2)
        f32 = fit.plan({**m, "dtype": "float32"}, 3000, 8, A100, facts(16.4))
        self.assertEqual(f32["weights_gib"], 32.8)
        self.assertEqual(f32["kv_mib_per_1k_tokens"], base["kv_mib_per_1k_tokens"] * 2)
        self.assertEqual(fit.weight_files([("consolidated.safetensors", 9), ("model-00001-of-00002.safetensors", 4),
                                           ("model-00002-of-00002.safetensors", 5)]), [4, 5])
        args = launch.vllm_args({"vllm_args": ["--max-num-seqs", "256", "--enforce-eager"]}, 4)
        self.assertEqual(args, ["--max-num-seqs", "4", "--enforce-eager"])

    def test_third_review_fixes(self):
        gpus = [{"index": "0", "name": "A100-80GB", "capacity_mib": "81920"},
                {"index": "1", "name": "L4", "capacity_mib": "23034"}]
        self.assertEqual([g["name"] for g in fit.visible(gpus, "1")], ["L4"])
        self.assertEqual([g["name"] for g in fit.visible(gpus, "1,0")], ["L4", "A100-80GB"])
        self.assertEqual(fit.visible(gpus, ""), [])
        self.assertEqual([g["name"] for g in fit.visible(gpus, "GPU-b", {"GPU-b": "1"})], ["L4"])
        self.assertEqual(fit.visible(gpus, "MIG-x", {}), [])  # unknown names count no GPU, so tp is refused
        fp8 = {"hf_repo": "Qwen/Qwen3-8B", "max_tokens": 16384, "vllm_args": ["--quantization", "fp8"]}
        self.assertEqual(fit.plan(fp8, 3000, 8, A100, facts(16.4))["weights_gib"], 8.2)
        m = {"hf_repo": "Qwen/Qwen3-8B", "max_tokens": 16384, "vllm_args": ["--tensor-parallel-size", "2"]}
        uneven = fit.plan(m, 3000, 8, gpus, facts(60))  # 30 GiB per rank cannot load on the 22.5 GiB card
        self.assertFalse(uneven["fits"])
        self.assertEqual(uneven["gpu_gib"], 45.0)

    def test_fitted_concurrency_caps_the_request_pool(self):
        qs = {q["uid"]: q for q in packs.questions({"suites": [{"repo": "suites/packs/smoke/v1"}]}).values()}
        with tempfile.TemporaryDirectory() as t, FakeModel({}, delay=0.05) as fake:
            m = {"id": "m", "base_url": fake.url, "served_name": "fake", "concurrency": 8}
            evalrun.run_model(Path(t), m, qs, {"speed_sample": 0, "timeout_s": 30}, {}, concurrency=1)
        self.assertEqual(fake.peak, 1)

    def test_run_skips_a_model_that_cannot_be_checked(self):
        with tempfile.TemporaryDirectory() as t:
            data.save(Path(t, "m.json"), {"hf_repo": "org/none", "max_tokens": 64, "revision": "0" * 40, "sampling": {"temperature": 0}})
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
