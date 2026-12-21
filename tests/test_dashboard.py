import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import FakeModel  # noqa: E402

from bench import dashstats, data, eval as bench_eval  # noqa: E402

SMOKE = data.jsonl(data.ROOT / "suites/packs/smoke/v1/questions.jsonl")


def dashboard_data(path):
    text = Path(path).read_text(encoding="utf-8")
    return text, json.loads(re.search(r"const DATA = (.*?);</script>", text, re.S).group(1))


class DashboardTests(unittest.TestCase):
    def test_versions_baseline_and_no_prompt_text(self):
        right = {q["prompt"]: q["demo_answer"] for q in SMOKE}
        half = {q["prompt"]: q["demo_answer"] for q in SMOKE[::2]}
        with tempfile.TemporaryDirectory() as t, FakeModel(right) as good, FakeModel(half) as weak:
            t = Path(t)

            def model(name, url, temperature):
                data.save(t / f"{name}.json", {"engine": "endpoint", "base_url": url, "served_name": "fake",
                                               "gpu_label": "l4", "sampling": {"temperature": temperature}})

            model("alpha", good.url, 0.6)
            model("beta", weak.url, 0.6)
            data.save(t / "eval.json", {"suites": [{"repo": "suites/packs/smoke/v1"}], "baseline": "alpha",
                                        "models": {"alpha": "alpha.json", "beta": "beta.json"}, "speed_sample": 4})
            args = ["--config", str(t / "eval.json"), "--store", str(t / "store"), "--out", str(t / "out")]
            (t / "store").mkdir()
            self.assertEqual(bench_eval.main(["run", *args]), 0)
            model("alpha", weak.url, 0.2)
            self.assertEqual(bench_eval.main(["run", *args, "--only", "alpha"]), 0)
            text, info = dashboard_data(t / "out/dashboard.html")
        for q in SMOKE:  # no 30-character window of any question prompt reaches the page
            p = q["prompt"]
            for i in range(0, max(1, len(p) - 29), 10):
                self.assertNotIn(p[i:i + 30], text)
        labels = {m["folder"]: m["label"] for m in info["models"]}
        self.assertTrue(labels["alpha_l4_v1"].startswith("alpha v1（") and "temperature=0.6" in labels["alpha_l4_v1"])
        self.assertIn("temperature=0.2", labels["alpha_l4_v2"])
        self.assertEqual(labels["beta_l4_v1"], "beta")
        self.assertEqual(info["baseline"], "alpha_l4_v2")
        overall = {o["folder"]: o["acc"] for o in info["overall"]}
        self.assertEqual(overall["alpha_l4_v1"], 1.0)
        diffs = {(p["folder"], p["bench"]): p["diff"] for p in info["paired"]}
        self.assertAlmostEqual(diffs[("alpha_l4_v1", "smoke")], 0.5)
        self.assertEqual(info["status"]["beta_l4_v1"], {"正確": 6, "錯誤": 6})
        self.assertEqual(len(info["matrix"]["smoke"]["ids"]), 12)
        self.assertEqual(len(info["ecdf"]["beta_l4_v1"]), 4)
        self.assertEqual(sum(c[1] for c in info["heat"]["cells"]["beta_l4_v1"].values()), 12)

    def test_bootstrap_and_pareto(self):
        scores = {("a", f"x/v1/{i}"): float(i % 2) for i in range(40)}
        scores.update({("b", f"x/v1/{i}"): 1.0 for i in range(40)})
        by = dashstats.benches_of(scores, {"a", "b"})
        lo, hi = dashstats.bootstrap(lambda p: dashstats.macro(scores, "a", by, p), by, n=300)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        pts = [{"folder": "a", "acc": 0.5, "tok_s": 90}, {"folder": "b", "acc": 0.9, "tok_s": 40},
               {"folder": "c", "acc": 0.4, "tok_s": 30}]
        self.assertEqual(dashstats.pareto(pts), ["a", "b"])

    def test_system_prompt_text_never_reaches_the_dashboard(self):
        out = dashstats.flat({"system_prompt": "Secret instructions", "sampling": {"temperature": 0.6}})
        self.assertNotIn("Secret", str(out))
        self.assertNotEqual(out["system_prompt"], dashstats.flat({"system_prompt": "Other"})["system_prompt"])


if __name__ == "__main__":
    unittest.main()
