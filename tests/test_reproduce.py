"""The five-model experiment: its lock file, the limits per kind of question, the scorecard and the helpers around it."""
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import FakeModel  # noqa: E402

from bench import data, evalrun, lock, modelcfg, reproduce, sandbox, scorecard, sheet2, sources, speedtest, weights, zh240  # noqa: E402

AGENT = {"kind": "agent"}


def question(uid, kind="exact"):
    return {"uid": uid, "id": uid.split("/")[2], "benchmark": uid.split("/")[0], "prompt": uid, "prompt_sha256": uid,
            "repeats": 1, "category": "x", "grader": {"kind": kind, "value": "yes"}}


class Experiment(unittest.TestCase):
    def test_the_published_question_set(self):
        cfg, locked = reproduce.experiment()
        qs = locked["questions"]
        self.assertEqual((len(qs), sum(x["main"] for x in qs.values())), (215, 150))
        packs = [s["pack"].split("/")[0] for s in cfg["suites"]]
        self.assertEqual({u.split("/")[0] for u in qs}, set(packs))
        self.assertEqual(set(locked["packs"]), set(packs))
        for name, path in cfg["models"].items():  # every setting is pinned: nothing is looked up on the Hub
            m = modelcfg.load(name, sources.EXPERIMENT / path, fetch=lambda *_: {})
            self.assertRegex(m["revision"], "^[0-9a-f]{40}$")
            self.assertEqual((m["context"], m["max_tokens"]), (262144, 256000))

    def test_config_for_the_second_machine(self):
        with tempfile.TemporaryDirectory() as t:
            a = mock.Mock(experiment="five-models", part="agent", only=["qwen3.8-27b"], endpoint="http://127.0.0.1:1/v1", hold=None)
            _, cfg = reproduce.config(Path(t), a)
            self.assertEqual({s["pack"].split("/")[0] for s in cfg["suites"]}, reproduce.AGENT - {zh240.AGENT})
            self.assertEqual(data.load(cfg["models"]["qwen3.8-27b"])["served_name"], "Qwen3.8-27B")
            a.only = []
            with self.assertRaises(ValueError):
                reproduce.config(Path(t), a)

    def test_lock_keeps_its_questions_and_refuses_changed_ones(self):
        qs = {u: question(u) for u in ("a/v1/1", "a/v1/2")}
        self.assertEqual(list(lock.locked(qs, {"a/v1/1": {"sha256": "a/v1/1"}, "other/v1/9": {"sha256": "x"}})), ["a/v1/1"])
        with self.assertRaises(ValueError):
            lock.locked(qs, {"a/v1/1": {"sha256": "changed"}})


class Run(unittest.TestCase):
    @unittest.skipUnless(os.geteuid() == 0, "the sandbox changes user only as root")
    def test_model_code_cannot_read_the_answers(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as t, sandbox.workdir() as work:
            os.chmod(t, 0o755)
            home = Path(t, "home")
            home.mkdir()
            (home / "answers").write_text("42")
            read = ["-c", f"print(open({str(home / 'answers')!r}).read())"]
            self.assertEqual(sandbox.run(read, cwd=work)[0], "ok")
            self.assertEqual(reproduce.main(["release", "--home", str(home)]), 0)
            self.assertEqual(sandbox.run(read, cwd=work)[0], "error")

    def test_agent_tasks_get_their_own_limits(self):
        seen = []

        def solve(model, q, timeout):
            seen.append((model["context"], model["max_tokens"], timeout))
            return {"status": "ok", "answer": "", "agent_passed": True, "total_s": 1}
        qs = {u: question(u, k) for u, k in (("a/v1/1", "exact"), ("b/v1/1", "agent"))}
        cfg = {"timeout_s": 60, "speed_sample": 0, "agent": {"concurrency": 1, "timeout_s": 7, "context": 100, "max_tokens": 50}}
        with tempfile.TemporaryDirectory() as t, FakeModel({"a/v1/1": "yes"}) as fake, redirect_stdout(io.StringIO()), \
                mock.patch("bench.evalrun.agent.solve", solve):
            model = {"id": "m", "base_url": fake.url, "served_name": "fake", "context": 900, "max_tokens": 800}
            self.assertTrue(evalrun.run_model(Path(t), model, qs, cfg, {}))
            self.assertEqual(fake.requests[0]["max_tokens"], 800)
            self.assertEqual(evalrun.remaining(Path(t), qs, cfg), 0)
        self.assertEqual(seen, [(100, 50, 7)])

    def test_speed_test_uses_the_same_prompts_once(self):
        qs = {f"{k}/v1/{i}": question(f"{k}/v1/{i}") for k in speedtest.KINDS for i in range(5)}
        with tempfile.TemporaryDirectory() as t, FakeModel({}, delay=0.01) as fake, redirect_stdout(io.StringIO()):
            model = {"id": "m", "base_url": fake.url, "served_name": "fake"}
            speedtest.measure(Path(t), model, qs)
            asked = len(fake.requests)
            speedtest.measure(Path(t), model, qs)
            self.assertEqual((asked, len(fake.requests)), (1 + 6 + 12 + 16, asked))
            self.assertEqual([x["parallel"] for x in data.load(Path(t, "speed_test.json"))["levels"]], [1, 4, 8])


class Score(unittest.TestCase):
    def test_not_finished_is_wrong(self):
        q, row = {"grader": AGENT}, {"correct": True, "status": "timeout", "transcript": [{"type": "text"}]}
        self.assertFalse(scorecard.verdict(q, row))
        self.assertTrue(scorecard.verdict(q, {**row, "transcript": json.dumps([{"type": "background_wait"}])}))
        direct = {"correct": True, "status": "ok", "completion_tokens": 70}
        self.assertEqual([scorecard.verdict({"grader": {"kind": "exact"}}, direct, cap) for cap in (None, 70, 69)], [True, True, False])
        self.assertIsNone(scorecard.verdict(q, {**row, "correct": None}))

    def test_card_reports_what_is_missing(self):
        uids = ["zebralogic/v1/1", "zebralogic-extreme/v1/2", "a/v1/3"]
        qs, locked = {u: question(u) for u in uids}, {u: {"sha256": u, "main": u != "a/v1/3"} for u in uids}
        rows = {u: {"correct": True, "status": "ok", "completion_tokens": 5} for u in uids[:2]}
        result, _ = scorecard.score(rows, qs, locked)
        self.assertEqual(result["missing"], ["a/v1/3"])
        self.assertEqual(result["full"]["by_kind"], {"a": [0, 1], "zebralogic": [2, 2]})
        self.assertEqual((result["main"]["correct"], result["main"]["of"]), (2, 2))

    def test_paired_test(self):
        a, b = {i: True for i in range(6)}, {i: False for i in range(6)}
        self.assertEqual(scorecard.mcnemar(a, b, range(7)), (6, 0, 2 / 64))
        self.assertEqual(scorecard.mcnemar(a, a, range(6)), (0, 0, 1.0))


class Files(unittest.TestCase):
    def test_every_environment_gets_what_the_agent_tasks_use(self):
        text = Path(data.ROOT, "deploy/requirements-grade.txt").read_text()  # installed in all three environments
        for name in ("pytest", "pandas", "openpyxl", "pulp", "scikit-learn", "scipy", "statsmodels"):
            self.assertRegex(text, f"(?m)^{name}\\b")

    def test_workbook_without_its_save_time(self):
        with tempfile.TemporaryDirectory() as t:
            made = []
            for stamp in ("2026-12-25T01:00:00Z", "2026-12-29T09:00:00Z"):
                path = Path(t, stamp[:10])
                with zipfile.ZipFile(path, "w") as z:
                    z.writestr("docProps/core.xml", f'<dcterms:modified xsi:type="x">{stamp}</dcterms:modified>')
                    z.writestr("xl/a.xml", "same")
                sheet2.undated(path)
                made.append(path.read_bytes())
            self.assertEqual(*made)

    def test_sweep_frees_shared_weights_no_model_uses(self):
        with tempfile.TemporaryDirectory() as t:
            blobs, snap = Path(t, "blobs"), Path(t, "models--a--b/snapshots/1")
            blobs.mkdir()
            snap.mkdir(parents=True)
            for name in ("used", "old", "new"):
                (blobs / name).write_text(name)
            (snap / "w").symlink_to(blobs / "used")
            for name in ("used", "old"):
                os.utime(blobs / name, (1, 1))
            weights.sweep(Path(t))
            self.assertEqual(sorted(p.name for p in blobs.iterdir()), ["new", "used"])


if __name__ == "__main__":
    unittest.main()
