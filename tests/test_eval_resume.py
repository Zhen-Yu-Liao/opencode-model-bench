"""A resumed run skips a finished model before starting it, so its weights are not downloaded again."""
import contextlib
import io
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import FakeModel  # noqa: E402

from bench import data, eval as bench_eval  # noqa: E402

SMOKE = data.jsonl(data.ROOT / "suites/packs/smoke/v1/questions.jsonl")


class ResumeTests(unittest.TestCase):
    def test_a_finished_model_is_not_started_again(self):
        starts = []
        with tempfile.TemporaryDirectory() as t, FakeModel({q["prompt"]: q["demo_answer"] for q in SMOKE}) as fake:

            @contextlib.contextmanager
            def fake_serve(spec, log, timeout, watch=None):
                starts.append(data.load(spec)["weights"])
                yield fake.url

            for name in ("a", "b"):
                data.save(Path(t, f"{name}.json"), {"hf_repo": f"org/{name}", "revision": "a" * 40, "gpu_label": "g",
                                                    "served_name": "fake", "sampling": {"temperature": 0.6}})
            data.save(Path(t, "eval.json"), {"suites": [{"repo": "suites/packs/smoke/v1"}], "fit_check": False,
                                             "models": {"a": "a.json"}, "speed_sample": 2})
            args = ["run", "--config", str(Path(t, "eval.json")), "--store", str(Path(t, "store")),
                    "--out", str(Path(t, "out"))]
            offline = unittest.mock.MagicMock(side_effect=OSError("offline"))
            with unittest.mock.patch("bench.launch.serve", fake_serve), unittest.mock.patch("bench.fit.hub_facts", offline), \
                    unittest.mock.patch("bench.modelcfg.hub", offline), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(bench_eval.main(args), 0)
                cfg = data.load(Path(t, "eval.json"))
                data.save(Path(t, "eval.json"), {**cfg, "models": {"a": "a.json", "b": "b.json"}})  # a model added later
                self.assertEqual(bench_eval.main(args), 0)
            self.assertEqual(starts, ["org/a", "org/b"])  # a answered everything, so only b started the second time
            self.assertIn("a: 全部題目都答過了", out.getvalue())


if __name__ == "__main__":
    unittest.main()
