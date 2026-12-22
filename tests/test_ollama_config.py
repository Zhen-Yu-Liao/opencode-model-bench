"""The model JSON fields for the Ollama engine, and which of them open a new version."""
import os
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_ollama import MODEL, fake_bin  # noqa: E402

from bench import data, modelcfg, ollamainstall  # noqa: E402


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
                os.environ, {"PATH": fake_bin(t) + os.pathsep + os.environ["PATH"]}):
            self.assertEqual(ollamainstall.installed(), "0.40.21")


if __name__ == "__main__":
    unittest.main()
