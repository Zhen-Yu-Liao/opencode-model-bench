"""A whole benchmark run on an Ollama model, and a model that cannot start does not stop the next one."""
import io
import json
import os
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import FakeModel  # noqa: E402
from test_ollama import fake_bin  # noqa: E402

from bench import data, eval as bench_eval, status, weights  # noqa: E402

SMOKE = data.jsonl(data.ROOT / "suites/packs/smoke/v1/questions.jsonl")


class OllamaRunTests(unittest.TestCase):
    def test_the_smoke_pack_on_an_ollama_model(self):
        with tempfile.TemporaryDirectory() as t:
            data.save(Path(t, "q4.json"), {**json.loads((data.ROOT / "configs/models/example-ollama.json").read_text()),
                                           "gpu_label": "test-gpu"})
            data.save(Path(t, "eval.json"), {"suites": [{"repo": "suites/packs/smoke/v1"}], "models": {"q4": "q4.json"},
                                             "concurrency": 4, "speed_sample": 2, "timeout_s": 30})
            Path(t, "a.json").write_text(json.dumps({q["prompt"]: q["demo_answer"] for q in SMOKE}))
            env = {"PATH": fake_bin(t) + os.pathsep + os.environ["PATH"], "FAKE_OLLAMA_STATE": t,
                   "FAKE_OLLAMA_ANSWERS": str(Path(t, "a.json")), "BENCH_PANEL": "1"}
            out = io.StringIO()
            with unittest.mock.patch.dict(os.environ, env), redirect_stdout(out):
                code = bench_eval.main(["run", "--config", str(Path(t, "eval.json")), "--store", str(Path(t, "store")),
                                        "--out", str(Path(t, "out"))])
            self.assertEqual(code, 0, out.getvalue()[-2000:])
            summary = json.loads(Path(t, "out/summary.json").read_text())["summary"][0]
            self.assertEqual((summary["correct"], summary["scored"]), (12, 12))
            chats = data.jsonl(Path(t, "chat.jsonl"))
            self.assertTrue(all(c["think"] == "xhigh" and c["options"]["draft_num_predict"] == 2 for c in chats))
            saved = data.load(next(Path(t, "store/results/q4_test-gpu_v1/attempts").glob("*.json")))
            self.assertEqual(saved["ollama_digest"], "sha256-fake-qwen4:35b-a3b-q4_K_M")
            keys = {json.loads(line[len(status.MARK):])["key"] for line in out.getvalue().splitlines()
                    if line.startswith(status.MARK)}
            self.assertTrue({"models", "q4:download", "q4:engine", "q4_test-gpu_v1 quality", "q4_test-gpu_v1 speed",
                             "grade", "report"} <= keys, keys)
            self.assertNotIn("[####", out.getvalue())  # the panel replaces the per-answer text lines
            data.save(Path(t, "store/results/q4_test-gpu_v1/ollama_weights.json"), {"digest": "sha256-older-weights"})
            next(Path(t, "store/results/q4_test-gpu_v1/attempts").glob("*.json")).unlink()  # one answer still to ask
            with unittest.mock.patch.dict(os.environ, env), redirect_stdout(out := io.StringIO()):
                code = bench_eval.main(["run", "--config", str(Path(t, "eval.json")), "--store", str(Path(t, "store")),
                                        "--out", str(Path(t, "out"))])
            self.assertEqual(code, 2)  # the tag moved: the folder's answers are not mixed with other weights
            self.assertIn("points to other weights", out.getvalue())

    def test_a_model_that_cannot_start_does_not_stop_the_next(self):
        answers = {q["prompt"]: q["demo_answer"] for q in SMOKE}
        with tempfile.TemporaryDirectory() as t, FakeModel(answers) as fake:
            data.save(Path(t, "bad.json"), {"engine": "vllm", "hf_repo": "org/broken", "revision": "a" * 40,
                                            "gpu_label": "g", "sampling": {"temperature": 0.6}})
            data.save(Path(t, "good.json"), {"engine": "endpoint", "base_url": fake.url, "served_name": "fake",
                                             "gpu_label": "g", "sampling": {"temperature": 0.6}})
            data.save(Path(t, "eval.json"), {"suites": [{"repo": "suites/packs/smoke/v1"}], "fit_check": False,
                                             "models": {"bad": "bad.json", "good": "good.json"}, "speed_sample": 0,
                                             "timeout_s": 30, "free_disk": True})
            broken = unittest.mock.MagicMock(side_effect=RuntimeError("vLLM stopped; see engine.log"))
            offline = unittest.mock.MagicMock(side_effect=OSError("offline"))
            with unittest.mock.patch("bench.launch.serve", broken), unittest.mock.patch("bench.fit.hub_facts", offline), \
                    unittest.mock.patch("bench.modelcfg.hub", offline), redirect_stdout(io.StringIO()) as out:
                code = bench_eval.main(["run", "--config", str(Path(t, "eval.json")), "--store", str(Path(t, "store")),
                                        "--out", str(Path(t, "out"))])
            self.assertEqual(code, 2)
            self.assertIn("bad stopped: vLLM stopped", out.getvalue())
            self.assertEqual(len(list(Path(t, "store/results/good_g_v1/attempts").glob("*.json"))), 12)

    def test_a_finished_model_frees_its_weights_and_the_report_finishes(self):
        import contextlib
        answers = {q["prompt"]: q["demo_answer"] for q in SMOKE}
        with tempfile.TemporaryDirectory() as t, FakeModel(answers) as fake, \
                unittest.mock.patch.dict(os.environ, {"HF_HUB_CACHE": t, "BENCH_PANEL": "1"}):
            Path(t, "models--org--m/blobs").mkdir(parents=True)
            Path(t, "models--org--m/blobs/x").write_bytes(b"0" * 10)
            data.save(Path(t, "m.json"), {"hf_repo": "org/m", "revision": "a" * 40, "gpu_label": "g",
                                          "served_name": "fake", "sampling": {"temperature": 0.6}})
            data.save(Path(t, "eval.json"), {"suites": [{"repo": "suites/packs/smoke/v1"}], "fit_check": False,
                                             "models": {"m": "m.json"}, "speed_sample": 0, "free_disk": True})
            fake_serve = contextlib.contextmanager(lambda *a, **k: iter([fake.url]))
            offline = unittest.mock.MagicMock(side_effect=OSError("offline"))
            with unittest.mock.patch("bench.launch.serve", fake_serve), unittest.mock.patch("bench.fit.hub_facts", offline), \
                    unittest.mock.patch("bench.modelcfg.hub", offline), redirect_stdout(io.StringIO()) as out:
                code = bench_eval.main(["run", "--config", str(Path(t, "eval.json")), "--store", str(Path(t, "store")),
                                        "--out", str(Path(t, "out"))])
            self.assertEqual(code, 0)
            self.assertFalse(weights.cache_dir("org/m").exists())  # deleted once the model was done
            last = {}
            for line in out.getvalue().splitlines():
                if line.startswith(status.MARK):
                    e = json.loads(line[len(status.MARK):])
                    last[e["key"]] = e["state"]
            self.assertEqual((last["grade"], last["report"]), ("done", "done"))

if __name__ == "__main__":
    unittest.main()
