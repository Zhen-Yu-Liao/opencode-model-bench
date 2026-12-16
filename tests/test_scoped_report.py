import csv
import io
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from bench import data
from bench.a100_report import private_review
from bench.colab import stream


class ScopedReportTests(unittest.TestCase):
    def test_exact_scope_keeps_history_and_excludes_answers_from_public(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "private"
            out = Path(tmp) / "report"
            tasks = {t["id"]: t for t in data.jsonl(data.ROOT / "suites/smoke.jsonl")}
            ids = ["gemma-run", "qwen38-run", "qwen4-run"]
            for i, run_id in enumerate(["older-l4", *ids, "newer-a100"]):
                dest = root / "models" / run_id / "v1" / "runs" / run_id
                expected = []
                for task in tasks.values():
                    t = task["id"]
                    key = f"{run_id}-{t}"
                    sha = data.digest(task["prompt"])
                    expected.append({"attempt_id": key, "task": t, "prompt_sha256": sha})
                    data.save(dest / "attempts" / (key + ".json"), {
                        "task": t, "repeat": 0, "attempt_id": key, "runtime": "ok",
                        "prompt_sha256": sha, "is_demo": False, "estimated_api_usd": None,
                        "wall_s": 1, "source": task["source"], "family": task["family"],
                        "answer": task["demo_answer"] if t != "s01" else "<script>private marker</script>",
                    })
                data.save(dest / "run.json", {
                    "run_id": run_id, "run_tag": run_id, "profile": run_id, "started_unix": i,
                    "runtime": {"label": "L4" if i == 0 else "A100"}, "version": "v1", "expected": expected,
                })
                data.save(dest / "segments" / "one.json", {"formal_wall_s": 12})
            data.save(root / "billing" / "old.json", {
                "window_id": "unrelated", "scope": ["older-l4"], "cu_estimated": 4,
            })
            data.save(root / "batches" / "a100-first.json", {"run_ids": ids})
            cmd = [sys.executable, "-m", "bench.a100_report", "--store", str(root), "--out", str(out)]
            result = subprocess.run([*cmd, "--batch", "a100-first"], cwd=data.ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("36/36", result.stdout)
            summary = data.load(out / "summary.json")
            self.assertEqual(summary["run_ids"], ids)
            self.assertEqual((summary["expected"], summary["recorded"]), (36, 36))
            self.assertEqual(len(summary["stages"]), 3)
            self.assertEqual(summary["cu_windows"], [])
            self.assertEqual(len(summary["paired"]), 2)
            with (out / "attempts.csv").open() as f:
                self.assertEqual({r["run_id"] for r in csv.DictReader(f)}, set(ids))
            public = (out / "report.html").read_text()
            self.assertNotIn("private marker", public)
            self.assertNotIn("older-l4", public)
            self.assertNotIn("newer-a100", public)
            review = private_review(root, tasks, ids)
            self.assertTrue(review.is_relative_to(root / "reviews"))
            self.assertIn("&lt;script&gt;private marker&lt;/script&gt;", review.read_text())
            self.assertTrue((root / "models/older-l4/v1/runs/older-l4/run.json").exists())
            result = subprocess.run([*cmd, "--run-id", "typo"], cwd=data.ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unknown run IDs", result.stderr)

    def test_output_forwarding_preserves_failure_code(self):
        sink = io.StringIO()
        with redirect_stdout(sink):
            result = stream([sys.executable, "-u", "-c",
                             "import sys; print('1/12'); print('engine', file=sys.stderr); sys.exit(7)"])
        self.assertEqual(sink.getvalue().splitlines(), ["1/12", "engine"])
        self.assertEqual(result.returncode, 7)
