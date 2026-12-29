"""Speculative decoding speeds answering without changing the answer distribution, so it never opens a new version,
and a server that cannot start with it starts again without it instead of skipping the model."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stdout
from pathlib import Path

from bench import data, launch, modelcfg, vllmflags

MTP = '{"method": "mtp", "num_speculative_tokens": 3}'
CELLS = json.loads((data.ROOT / "notebooks/eval.ipynb").read_text())["cells"]


def load(path, **extra):
    m = json.loads(Path(path).read_text())
    m.update(extra)
    with tempfile.TemporaryDirectory() as t:
        data.save(Path(t, "m.json"), m)
        return modelcfg.load("m", Path(t, "m.json"), fetch=lambda *a: {}, pin=lambda repo, rev: "0" * 40)


class FakeWatch:
    def __init__(self, m, log):
        self.up, self.failures = False, []

    def ready(self, seconds):
        self.up = True

    def failed(self, exc):
        self.failures.append(exc)


class SpeculativeTests(unittest.TestCase):
    def test_lossless_speculation_keeps_the_version_and_a_lossy_one_opens_a_new_one(self):
        repo = data.ROOT / "configs/models/qwen3.8-27b.json"
        self.assertTrue(vllmflags.speculative(load(repo)["vllm_args"]))
        plain = modelcfg.answer_settings(load(repo, vllm_args=["--enable-prefix-caching"]))
        self.assertNotIn("vllm_args", plain)  # the version the run already has
        for args in (["--enable-prefix-caching", f"--speculative-config={MTP}"], ["--speculative-config", MTP]):
            self.assertEqual(data.digest(modelcfg.answer_settings(load(repo, vllm_args=args))), data.digest(plain))
        self.assertEqual(data.digest(modelcfg.answer_settings(load(repo))), data.digest(plain))
        for spec in ('{"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"}',
                     '{"method": "dflash", "model": "a/b", "revision": "c", "num_speculative_tokens": 15}'):
            self.assertTrue(vllmflags.lossless(spec))
        self.assertFalse(vllmflags.lossless('{"method": "mtp", "rejection_sample_method": "fly"}'))
        lossy = '{"method": "ngram", "acceptance_method": "typical_acceptance_sampler"}'
        for args in (["--speculative-config", lossy], ["--speculative-config", "not json"]):
            self.assertEqual(modelcfg.answer_settings(load(repo, vllm_args=args))["vllm_args"], args)

    def test_flags_and_values_travel_together(self):
        args = ["--enable-prefix-caching", "--speculative-config", MTP, "--kv-cache-dtype", "fp8", "--max-num-seqs", "8"]
        self.assertEqual(vllmflags.answer_args(args), ["--kv-cache-dtype", "fp8"])
        self.assertEqual(vllmflags.without_speculation(args),
                         ["--enable-prefix-caching", "--kv-cache-dtype", "fp8", "--max-num-seqs", "8"])
        self.assertFalse(vllmflags.speculative(vllmflags.without_speculation([f"--speculative-config={MTP}"])))

    def serve_with(self, fail_when):
        seen = []

        @contextlib.contextmanager
        def fake_serve(spec, log, timeout, watch=None):
            args = data.load(spec)["extra_args"]
            seen.append(args)
            if fail_when(args):
                raise RuntimeError("vLLM exited during start-up")
            yield "http://127.0.0.1:8000/v1"
        return seen, fake_serve

    def test_a_server_that_cannot_start_with_speculation_starts_without_it(self):
        m = {**load(data.ROOT / "configs/models/qwen3.8-27b.json"), "id": "qwen", "served_name": "q"}
        seen, fake = self.serve_with(vllmflags.speculative)
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch("bench.launch.serve", fake), \
                unittest.mock.patch("bench.launch.weights.Watch", FakeWatch), redirect_stdout(io.StringIO()) as out:
            with launch.endpoint(m, 16, Path(t, "engine.log")) as live:
                self.assertFalse(live["speculative"])
        self.assertEqual(len(seen), 2)
        self.assertTrue(vllmflags.speculative(seen[0]) and not vllmflags.speculative(seen[1]))
        self.assertIn("改用不加速的設定", out.getvalue())
        seen, fake = self.serve_with(lambda args: False)
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch("bench.launch.serve", fake), \
                unittest.mock.patch("bench.launch.weights.Watch", FakeWatch):
            with launch.endpoint(m, 16, Path(t, "engine.log")) as live:
                self.assertTrue(live["speculative"])
            with self.assertRaises(ValueError):  # a failure while answering is the run's, not a reason to restart
                with launch.endpoint(m, 16, Path(t, "engine.log")):
                    raise ValueError("bad answer")
        self.assertEqual(len(seen), 2)
        seen, fake = self.serve_with(lambda args: True)  # without speculation it fails too: report that failure
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch("bench.launch.serve", fake), \
                unittest.mock.patch("bench.launch.weights.Watch", FakeWatch), redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                with launch.endpoint(m, 16, Path(t, "engine.log")):
                    pass
        self.assertEqual(len(seen), 2)
        lossy = {**m, "vllm_args": ["--speculative-config", '{"method": "ngram", "acceptance_method": "typical"}']}
        seen, fake = self.serve_with(vllmflags.speculative)  # part of the version: never silently dropped
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch("bench.launch.serve", fake), \
                unittest.mock.patch("bench.launch.weights.Watch", FakeWatch), redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                with launch.endpoint(lossy, 16, Path(t, "engine.log")):
                    pass
        self.assertEqual(len(seen), 1)

    def test_the_notebook_updates_an_unedited_older_repo_copy_and_keeps_an_edited_one(self):
        here, env = os.getcwd(), {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                                  "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        with tempfile.TemporaryDirectory() as t:
            repo, drive = Path(t, "repo"), Path(t, "drive")
            (repo / "configs/models").mkdir(parents=True)
            (drive / "models").mkdir(parents=True)
            git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, env=env)
            git("init", "-q")
            old = '{\n  "hf_repo": "org/a",\n  "max_tokens": 10,\n  "notes": "repo notes"\n}\n'
            new = '{\n  "hf_repo": "org/a",\n  "max_tokens": 10,\n  "x": 1\n}\n'
            for name in ("a.json", "b.json"):
                (repo / "configs/models" / name).write_text(old)
            git("add", "-A")
            git("commit", "-qm", "old")
            for name in ("a.json", "b.json"):
                (repo / "configs/models" / name).write_text(new)
            git("commit", "-qam", "new")
            (drive / "models/a.json").write_text('{"max_tokens": 10, "hf_repo": "org/a"}')  # same settings, no notes
            (drive / "models/b.json").write_text('{"max_tokens": 20, "hf_repo": "org/a"}')  # the user's own edit
            (drive / "models/c.json").write_text('{"hf_repo": "org/c"}')  # already current: left as written
            (repo / "configs/models/c.json").write_text('{"hf_repo": "org/c", "notes": "n"}')
            scope = {"MODELS": {"a": "a.json", "b": "b.json", "c": "c.json"}, "D": drive, "Path": Path, "shutil": shutil,
                     "json": json, "subprocess": subprocess}
            os.chdir(repo)
            try:
                with redirect_stdout(io.StringIO()):
                    exec("".join(CELLS[3]["source"]), scope)
            finally:
                os.chdir(here)
            self.assertEqual((drive / "models/a.json").read_text(), new)
            self.assertIn("20", (drive / "models/b.json").read_text())
            self.assertEqual((drive / "models/c.json").read_text(), '{"hf_repo": "org/c"}')


if __name__ == "__main__":
    unittest.main()
