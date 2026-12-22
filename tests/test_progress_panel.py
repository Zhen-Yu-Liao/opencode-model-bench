"""Progress for every stage: status events, the notebook panel, and what vLLM is doing while it starts."""
import io
import json
import os
import sys
import tempfile
import time
import unittest
import unittest.mock
from contextlib import redirect_stdout
from pathlib import Path

from bench import colab, progress, status, weights
from bench.panel import Panel


def event(key, done=None, total=None, state="running", note=""):
    return status.MARK + json.dumps({"key": key, "label": key, "done": done, "total": total, "unit": "題",
                                     "note": note, "state": state})


class PanelTests(unittest.TestCase):
    def test_rows_counts_and_time_left_from_progress_seen_here(self):
        panel = Panel("評測", out=[])
        self.assertTrue(panel.feed(event("a", 400, 1000)))  # 400 were answered in an earlier session
        self.assertFalse(panel.feed("an ordinary log line"))
        row = panel.rows["a"]
        row["first"] -= 100  # 100 seconds ago this panel saw 400 done
        panel.feed(event("a", 500, 1000))
        self.assertAlmostEqual(panel.eta(row), 500, delta=5)  # 100 per 100 s, not 500 per 100 s
        self.assertIn("500/1000 題 (50%)", panel.numbers(row))
        self.assertIn("剩約 8:", panel.numbers(row))
        panel.feed(event("a", 1000, 1000, "done"))
        self.assertIsNone(panel.eta(row))
        panel.feed(event("b", note="<script>x</script>"))
        html = panel.html()
        self.assertIn("&lt;script&gt;", html)
        self.assertIn('class="fill busy"', html)  # no total: a moving block
        self.assertIn("width:100.0%", html)

    def test_a_failed_step_shows_the_error_and_reraises(self):
        panel = Panel(out=[])
        with self.assertRaises(RuntimeError), panel.step("pip", "安裝 vLLM"):
            raise RuntimeError("no space left on device")
        self.assertEqual(panel.rows["pip"]["state"], "failed")
        self.assertIn("no space left", panel.rows["pip"]["note"])
        with panel.attached():
            status.emit("x", "安裝 Ollama", note="已安裝", state="done")
        self.assertEqual(panel.rows["x"]["state"], "done")

    def test_stream_draws_status_lines_and_prints_the_rest(self):
        panel, sink = Panel(out=[]), io.StringIO()
        code = "from bench import status; print('hello'); status.emit('k', 'stage', 1, 2, note='half')"
        with redirect_stdout(sink):
            result = colab.stream([sys.executable, "-c", code], panel=panel, cwd=str(Path(__file__).parent.parent))
        self.assertEqual(result.returncode, 0)
        self.assertEqual(sink.getvalue(), "hello\n")
        self.assertEqual((panel.rows["k"]["done"], panel.rows["k"]["note"]), (1, "half"))
        with redirect_stdout(io.StringIO()) as sink:  # an empty env stays empty: no inherited secrets
            colab.stream(["/usr/bin/env"], panel=panel, env={})
        self.assertEqual(sorted(sink.getvalue().split()), ["BENCH_PANEL=1", "PYTHONUNBUFFERED=1"])

    def test_a_warning_row_stops_its_clock(self):
        panel = Panel(out=[])
        panel.feed(event("w", state="warning", note="60% 在 GPU"))
        self.assertIsNotNone(panel.rows["w"]["ended"])


class StatusTests(unittest.TestCase):
    def test_terminal_lines_are_rate_limited_but_the_panel_gets_every_update(self):
        out = io.StringIO()
        with unittest.mock.patch.dict(os.environ, {"BENCH_PANEL": ""}), redirect_stdout(out):
            for i in range(50):
                status.emit("rate", "x", i, 100)
            status.emit("rate", "x", 100, 100, state="done")
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[-1], "✓ x [####################] 100/100")
        with unittest.mock.patch.dict(os.environ, {"BENCH_PANEL": "1"}), redirect_stdout(out := io.StringIO()):
            for i in range(50):
                status.emit("rate2", "x", i, 100)
        self.assertEqual(len(out.getvalue().splitlines()), 50)

    def test_progress_uses_the_panel_instead_of_a_line_per_answer(self):
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch.dict(os.environ, {"BENCH_PANEL": "1"}):
            out = io.StringIO()
            with redirect_stdout(out):
                bar = progress.Progress(Path(t, "p.jsonl"), "m quality", 3, 3, "m：作答")
                bar.record("start", "還有 3 題")
                for s in ("ok", "truncated", "ok"):
                    bar.done += 1
                    bar.record("saved", "q", status=s)
            events = [json.loads(line[len(status.MARK):]) for line in out.getvalue().splitlines()]
            self.assertEqual(events[-1]["state"], "done")
            self.assertEqual(events[-1]["note"], "本次：完成 2 · 截斷 1")
            self.assertEqual(len(Path(t, "p.jsonl").read_text().splitlines()), 4)  # the log keeps every event


class WeightWatchTests(unittest.TestCase):
    def test_download_then_start_up_with_the_latest_log_line(self):
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch.dict(os.environ, {"HF_HUB_CACHE": t}):
            log = Path(t, "engine.log")
            log.write_text("INFO 12-22 03:10:11 [loader.py:12] Loading weights took 12.3 seconds\n"
                           "\x1b[32mCapturing CUDA graphs:  10%|#\rCapturing CUDA graphs:  60%|######\x1b[0m")
            blobs = Path(t, "models--org--m/blobs")
            blobs.mkdir(parents=True)
            out = io.StringIO()
            with unittest.mock.patch.dict(os.environ, {"BENCH_PANEL": "1"}), redirect_stdout(out):
                watch = weights.Watch({"id": "m", "hf_repo": "org/m"}, log, facts=lambda *a: (2_000_000_000, {}))
                Path(blobs, "a.incomplete").write_bytes(b"0" * 1000)
                watch()
                time.sleep(0.6)
                Path(blobs, "a.incomplete").rename(blobs / "a")
                with open(blobs / "a", "ab") as f:
                    f.truncate(2_000_000_000)  # sparse: counts as the whole size
                watch()
                time.sleep(0.6)
                watch()
                watch.ready(75)
            events = [json.loads(line[len(status.MARK):]) for line in out.getvalue().splitlines()]
            download = [e for e in events if e["key"] == "m:download"]
            self.assertEqual((download[0]["done"], download[0]["total"], download[-1]["state"]), (0.0, 2.0, "done"))
            engine = [e for e in events if e["key"] == "m:engine"]
            self.assertIn("Capturing CUDA graphs:  60%|######", [e["note"] for e in engine])
            self.assertEqual((engine[-1]["state"], engine[-1]["note"]), ("done", "伺服器就緒（1:15）"))

    def test_log_prefixes_are_removed(self):
        with tempfile.TemporaryDirectory() as t:
            Path(t, "l").write_text("(EngineCore_0 pid=12) INFO 12-22 03:10:11 [gpu.py:9] Model loading took 51.2 GiB\n\n")
            self.assertEqual(weights.last_line(Path(t, "l")), "Model loading took 51.2 GiB")
            self.assertEqual(weights.last_line(Path(t, "missing")), "")


if __name__ == "__main__":
    unittest.main()
