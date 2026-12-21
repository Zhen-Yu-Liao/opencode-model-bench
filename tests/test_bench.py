import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bench import data, events, grade, opencode, report, run


class BenchTests(unittest.TestCase):
    def test_cap(self):
        root = data.ROOT
        paths = [*root.glob("bench/*.py"), *root.glob("bench/*.html"), *root.glob("bench/*.js"), *root.glob("tests/*.py"),
                 *root.glob("notebooks/*.ipynb"), *root.glob(".github/workflows/*.yml")]
        self.assertTrue(paths)
        for p in paths:
            self.assertLessEqual(len(p.read_text(encoding="utf-8").splitlines()), 150, str(p))
            if p.suffix == ".ipynb":
                nb = data.load(p)
                self.assertLessEqual(sum(len(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"), 150)
                for c in nb["cells"]:
                    if c["cell_type"] == "code":
                        compile("".join(c["source"]), p.name, "exec")
                        self.assertEqual(c["outputs"], [])

    def test_grader_rejects_pretty_wrong_answer(self):
        spec = {"kind": "json", "value": {"page": 7, "valid": True}}
        self.assertTrue(grade.score(spec, '{"valid":true,"page":7}'))
        for ans in ['{"valid":true,"page":3}', '{"valid":1,"page":7}',
                    '{"valid":true,"page":7,"made_up":0}', 'preface {"valid":true,"page":7}']:
            self.assertFalse(grade.score(spec, ans))
        self.assertFalse(grade.score({"kind": "number", "value": 4}, "NaN"))
        self.assertFalse(grade.score({"kind": "exact", "value": "ok"}, ""))

    def test_events_and_cost(self):
        part = {"id": "same", "tokens": {"input": 120, "output": 400,
                "reasoning": 60, "cache": {"read": 100, "write": 0}}}
        ans, errs, t, bad = events.metrics(["not JSON", *map(json.dumps, [
           {"type": "reasoning", "part": {"text": "not final"}},
           {"type": "text", "part": {"text": "final"}},
           {"type": "step_finish", "part": part}, {"type": "step_finish", "part": part}])])
        self.assertEqual((ans, errs, bad), ("final", [], 1))
        self.assertEqual(t["input"], 120)
        self.assertIsNone(events.metrics([])[2]["output"])
        rates = {"input": 1, "output": 2, "cache_read": 0.1, "cache_write": 0}
        self.assertAlmostEqual(events.estimated_cost({"route": "native_api", "rates_usd_per_m": rates}, t), 0.00093)
        self.assertIsNone(events.estimated_cost({"route": "subscription", "rates_usd_per_m": rates}, t))
        self.assertEqual(events.status(1, ["429 rate limit"], "", "partial"), "quota")

    def test_fingerprint_and_policy(self):
        plan = data.experiment(data.ROOT / "configs/demo.json")
        c, profiles, tasks, _ = plan
        p, t = profiles["demo-baseline"], tasks["s01"]
        h = run.profile_fingerprint(c, p, t["prompt"])
        self.assertNotEqual(h, run.profile_fingerprint(c, {**p, "deployment": "q8"}, t["prompt"]))
        self.assertEqual(h, run.profile_fingerprint(c, {**p, "rates_usd_per_m": {"output": 5}}, t["prompt"]))
        self.assertNotEqual(h, run.profile_fingerprint(c, p, t["prompt"] + "changed"))
        for spec in tasks.values():
            self.assertTrue(grade.score(spec["grader"], spec["demo_answer"]))
        self.assertEqual(opencode.config(p)["permissions"][0]["effect"], "deny")

    def test_resume_and_regrade(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            plan = data.experiment(data.ROOT / "configs/demo.json")
            def command(*args):
                return subprocess.check_output([sys.executable, "-m", "bench", *args, "--out", td], text=True)
            self.assertIn("ok", command("demo"))
            files = sorted(dest.glob("models/*/v*/runs/*/attempts/*.json"))
            mtimes = [p.stat().st_mtime_ns for p in files]
            self.assertEqual(len(files), 24)
            self.assertEqual(command("demo").count("skip"), 24)
            self.assertEqual([p.stat().st_mtime_ns for p in files], mtimes)
            config, _, tasks, _ = plan
            task = tasks["s01"]
            grader_old = report.collect(dest, tasks)[0]["grader_sha256"]
            task["grader"] = {"kind": "exact", "value": "能"}
            new = report.collect(dest, tasks)
            self.assertTrue(all(r["pass"] is False for r in new if r["task"] == "s01"))
            self.assertIn('24/24', command("report"))
            self.assertNotIn("不能", (dest/"report.html").read_text(encoding="utf-8"))
            self.assertEqual([p.stat().st_mtime_ns for p in files], mtimes)

    def test_paired_and_coverage(self):
        common = {"source":"s", "family":"f", "is_demo":False, "runtime":"ok", "wall_s":1,
                  "estimated_api_usd":None}
        rows = [{**common, "profile":p, "task":str(i), "repeat":0, "pass":p == "B"}
                for i in range(6) for p in "AB"]
        rows.append({**common, "profile":"B", "task":"quota", "repeat":0, "pass":None, "runtime":"quota"})
        d = report.paired(rows, "A")[0]
        self.assertEqual((d["tasks"], d["delta"], d["ci95"]), (6, 1, [1, 1]))
        b = report.counts(rows)[1]
        self.assertEqual((b["attempts"], b["scored"], b["passed"]), (7, 6, 6))

    def test_endpoint_validation(self):
        from unittest.mock import patch
        p = {"route":"compatible", "model":"bench-local/abc", "base_url_env":"BENCH_T"}
        with patch.dict(os.environ, {"BENCH_T":"http://127.0.0.1:8000/v1"}):
            self.assertIn("bench-local", opencode.config(p)["providers"])
        with patch.dict(os.environ, {"BENCH_T":"http://some.example/v1"}):
            with self.assertRaises(ValueError):
                opencode.config(p)


if __name__ == "__main__":
    unittest.main()
