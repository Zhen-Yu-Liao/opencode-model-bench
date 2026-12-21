"""Review fixes: fair overall scores, honest baselines, unscored questions kept, reports swapped in whole."""
import json
import re
import shutil
import subprocess
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from bench import dashstats, data, evaldash, scoring

S = {("a", "x/v1/q1"): 1.0, ("a", "y/v1/q2"): 0.0, ("b", "x/v1/q1"): 0.0, ("b", "x/v1/q3"): 1.0,
     ("b", "y/v1/q2"): 1.0, ("c", "x/v1/q1"): 1.0}


def rows():
    return [{"folder": f, "uid": u, "benchmark": u.split("/")[0], "phase": "attempts", "status": "ok",
             "correct": bool(v), "category": None} for (f, u), v in S.items()]


class DashboardReviewFive(unittest.TestCase):
    def test_overall_needs_every_benchmark_and_resamples_own_questions(self):
        over = {o["folder"]: o for o in dashstats.overall(S, ["a", "b", "c"])}
        self.assertEqual((over["a"]["acc"], over["a"]["ci"]), (0.5, [0.5, 0.5]))  # one question each: no spread
        self.assertEqual((over["c"]["acc"], over["c"]["missing"]), (None, ["y"]))

    def test_matrix_keeps_questions_nobody_was_scored_on(self):
        m = dashstats.matrix(S, ["a"], {"z/v1/q9", "x/v2/q1"})
        self.assertEqual(m["z"], {"ids": ["v1/q9"], "cells": {"a": [None]}})
        self.assertEqual(m["x"]["ids"], ["v1/q1", "v2/q1"])

    def test_labels_name_the_whole_setting_and_take_the_stored_gpu(self):
        with tempfile.TemporaryDirectory() as t:
            for v, args in ((1, {"a": 1}), (2, {"a": 2})):
                data.save(Path(t, "results", f"m_odd-name_v{v}", "model.json"),
                          {"id": "m", "version": v, "gpu": "h100", "settings": {"engine": {"max_len": v}, "vllm_args": args}})
            out = dashstats.labels(Path(t), ["m_odd-name_v1", "m_odd-name_v2"])
        self.assertEqual(out["m_odd-name_v2"]["label"], "m v2（engine.max_len=2）")
        self.assertEqual(out["m_odd-name_v2"]["gpu"], "h100")

    def test_missing_baseline_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as t:
            info = evaldash.payload(Path(t), rows(), {"summary": []}, baseline="nobody")
        self.assertEqual((info["baseline"], info["paired"]), (None, []))

    def test_a_failed_dashboard_leaves_the_previous_report_whole(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t, "out")
            out.mkdir()
            (out / "summary.json").write_text("old")
            with unittest.mock.patch.object(scoring, "collect", return_value=rows()), \
                    unittest.mock.patch.object(scoring, "summarize", return_value={"summary": [], "speed": []}), \
                    unittest.mock.patch.object(evaldash, "page", side_effect=RuntimeError("render")), \
                    self.assertRaises(RuntimeError):
                scoring.report(t, {}, out)
            self.assertEqual([p.name for p in out.iterdir()], ["summary.json"])
            self.assertEqual((out / "summary.json").read_text(), "old")

    @unittest.skipUnless(shutil.which("node"), "needs Node.js")
    def test_dashboard_scripts_draw_without_errors(self):
        with tempfile.TemporaryDirectory() as t:
            page = evaldash.page(Path(t), rows(), {"summary": []}, baseline="a")
            scripts = re.findall(r"<script>(.*?)</script>", page, re.S)
            stub = (Path(__file__).parent / "dash_stub.js").read_text()
            Path(t, "page.js").write_text(stub + "\n".join(scripts) + "\nlegend();\n", encoding="utf-8")
            out = subprocess.run(["node", str(Path(t, "page.js"))], capture_output=True, text=True, timeout=60)
        result = json.loads(out.stdout or "{}")
        self.assertEqual(result.get("errors"), [], out.stderr)
        self.assertEqual(result["legend"], 3)  # drawn twice, still one entry per model
        self.assertGreater(result["nodes"], 100)


if __name__ == "__main__":
    unittest.main()
