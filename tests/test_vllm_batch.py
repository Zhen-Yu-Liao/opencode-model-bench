"""The batch size follows what vLLM reports, not the plan's estimate, which counts every layer as full attention."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import FakeModel  # noqa: E402

from bench import data, eval as bench_eval, launch  # noqa: E402

SMOKE = data.jsonl(data.ROOT / "suites/packs/smoke/v1/questions.jsonl")
LINE = "INFO [kv_cache_utils.py:1218] GPU KV cache size: 581,992 tokens, Maximum concurrency for 40,960 tokens per request: {}x\n"


class BatchTests(unittest.TestCase):
    def test_the_last_report_in_the_log_counts(self):
        with tempfile.TemporaryDirectory() as t:
            log = Path(t, "engine.log")
            self.assertIsNone(launch.reported(log))
            log.write_text(LINE.format("14.21") + "Running: 4 reqs\n" + LINE.format("3.50"))
            self.assertEqual(launch.reported(log), 3.5)
        self.assertEqual(launch.batch({"kv_concurrency": 14.21}, 16, 4), 16)
        self.assertEqual(launch.batch({"kv_concurrency": 1.2}, 16, 4), 2)  # fewer than planned when vLLM says so
        self.assertEqual(launch.batch({"kv_concurrency": None}, 16, 4), 4)

    def test_a_run_asks_as_many_at_once_as_vllm_reports(self):
        answers = {q["prompt"]: q["demo_answer"] for q in SMOKE}
        seen = {}

        @contextlib.contextmanager
        def fake_serve(spec, log, timeout, watch=None):
            seen["args"] = data.load(spec)["extra_args"]
            with open(log, "w") as f:  # as serve() does: a new start rewrites the log, which may have been longer
                f.write(LINE.format("2.50"))
            yield fake.url

        plan = {"fits": True, "concurrency": 3, "context": 40960, "gpu": "1× A100", "gpu_gib": 80.0,
                "weights_gib": 50.0, "kv_tokens": 70000, "kv_mib_per_1k_tokens": 250.0}
        with tempfile.TemporaryDirectory() as t, FakeModel(answers) as fake:
            data.save(Path(t, "m.json"), {"hf_repo": "org/m", "revision": "a" * 40, "gpu_label": "g",
                                          "served_name": "fake", "sampling": {"temperature": 0.6}})
            Path(t, "store/results/m_g_v1").mkdir(parents=True)
            Path(t, "store/results/m_g_v1/engine.log").write_text(LINE.format("1.00") + "x" * 100000)  # a long old log
            data.save(Path(t, "eval.json"), {"suites": [{"repo": "suites/packs/smoke/v1"}], "models": {"m": "m.json"},
                                             "concurrency": 16, "speed_sample": 0})
            offline = unittest.mock.MagicMock(side_effect=OSError("offline"))
            with unittest.mock.patch("bench.launch.serve", fake_serve), unittest.mock.patch("bench.fit.plan", return_value=plan), \
                    unittest.mock.patch("bench.fit.hub_facts", offline), \
                    unittest.mock.patch("bench.modelcfg.hub", offline), redirect_stdout(io.StringIO()) as out:
                code = bench_eval.main(["run", "--config", str(Path(t, "eval.json")), "--store", str(Path(t, "store")),
                                        "--out", str(Path(t, "out"))])
            self.assertEqual(code, 0, out.getvalue()[-2000:])
            self.assertEqual(seen["args"][seen["args"].index("--max-num-seqs") + 1], "16")  # the server is not the limit
            runs = [json.loads(x) for x in Path(t, "store/results/m_g_v1/runs.jsonl").read_text().splitlines()]
            self.assertEqual(runs[-1]["concurrency"], 5)  # two per full-length slot vLLM reported, not the plan's 3
            self.assertIn("同時答 5 題", out.getvalue())


if __name__ == "__main__":
    unittest.main()
