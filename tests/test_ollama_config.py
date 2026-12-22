"""The model JSON fields for the Ollama engine, and which of them open a new version."""
import io
import os
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_ollama import FakeOllama  # noqa: E402
from test_ollama import MODEL, fake_bin  # noqa: E402

from bench import data, modelcfg, ollama, ollamainstall  # noqa: E402


class ConfigTests(unittest.TestCase):
    def load(self, **changes):
        with tempfile.TemporaryDirectory() as t:
            spec = {k: v for k, v in {**MODEL, **changes}.items() if k not in {"id", "served_name"} and v is not None}
            data.save(Path(t, "m.json"), spec)
            return modelcfg.load("q4", Path(t, "m.json"))

    def test_fields_are_checked(self):
        for bad, words in (({"engine_version": None}, "engine_version"), ({"ollama_model": "Bad Tag"}, "ollama_model"),
                           ({"ollama_options": {"num_ctx": 8192}}, "context"),
                           ({"ollama_env": {"OLLAMA_HOST": "0.0.0.0"}}, "OLLAMA_HOST"),
                           ({"think": "very high"}, "think")):
            with self.assertRaisesRegex(ValueError, words):
                self.load(**bad)
        self.assertEqual(self.load(ollama_env={"OLLAMA_NUM_PARALLEL": "3"})["concurrency"], 3)

    def test_only_answer_changing_settings_open_a_new_version(self):
        base = modelcfg.answer_settings(self.load())
        same = modelcfg.answer_settings(self.load(ollama_options={"draft_num_predict": 4},
                                                  ollama_env={"OLLAMA_NUM_PARALLEL": "1", "OLLAMA_DEBUG": "1"}))
        self.assertEqual(data.digest(base), data.digest(same))
        for change in ({"think": "low"}, {"ollama_env": {"OLLAMA_KV_CACHE_TYPE": "q8_0"}}, {"context": 65536},
                       {"ollama_model": "qwen4:35b-a3b-q8_0"}, {"engine_version": "0.40.22"}):
            self.assertNotEqual(data.digest(base), data.digest(modelcfg.answer_settings(self.load(**change))), change)

    def test_the_example_loads(self):
        m = modelcfg.load("qwen4-ollama", data.ROOT / "configs/models/example-ollama.json")
        self.assertEqual((m["served_name"], m["concurrency"], m["think"]), ("qwen4:35b-a3b-q4_K_M", 4, "xhigh"))
        self.assertLess(m["max_tokens"], m["context"])



    def test_the_installed_version_is_read_from_the_client(self):
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch.dict(
                os.environ, {"PATH": fake_bin(t) + os.pathsep + os.environ["PATH"], "FAKE_OLLAMA_VERSION": "9.8.7"}):
            self.assertEqual(ollamainstall.installed(), "9.8.7")


    def test_an_untagged_name_is_found_on_the_gpu_list(self):
        with FakeOllama(vram=0) as fake, unittest.mock.patch.dict(os.environ, {"BENCH_PANEL": ""}):
            m = {**MODEL, "ollama_model": "example"}
            ollama.pull(fake.url, m)
            self.assertEqual(ollama.load(fake.url, m, 30)[1], 0.0)  # all on the CPU, not "unknown"

    def test_an_installer_that_hangs_is_a_start_up_failure(self):
        hang = unittest.mock.MagicMock(side_effect=ollamainstall.subprocess.TimeoutExpired("sh", 1800))
        page = unittest.mock.MagicMock()
        page.return_value.__enter__.return_value.read.return_value = b"echo"
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch.object(ollamainstall, "installed", lambda: None), \
                unittest.mock.patch.object(ollamainstall, "urlopen", page), \
                unittest.mock.patch.object(ollamainstall.subprocess, "run", hang), \
                unittest.mock.patch.object(ollamainstall.shutil, "which", lambda _: "/bin/zstd"):
            with self.assertRaisesRegex(RuntimeError, "over 30 minutes"), redirect_stdout(out := io.StringIO()):
                ollamainstall.install("0.40.21", Path(t, "log"))
        self.assertTrue(out.getvalue().splitlines()[-1].startswith("✗ 安裝 Ollama 0.40.21"))  # the panel row fails too

    def test_one_run_owns_the_ollama_server(self):
        with tempfile.TemporaryDirectory() as t, open("/tmp/bench-ollama-11588.lock", "w") as held:
            ollama.fcntl.flock(held, ollama.fcntl.LOCK_EX)
            with self.assertRaisesRegex(ValueError, "another benchmark run"), ollama.serve(MODEL, 1, Path(t, "l"), port=11588):
                pass


if __name__ == "__main__":
    unittest.main()
