"""The notebook runs as opened: every model its settings list has a ready JSON in the repo, and each one loads."""
import ast
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from bench import data, launch, modelcfg

CELLS = json.loads((data.ROOT / "notebooks/eval.ipynb").read_text())["cells"]


def settings():
    scope = {}
    exec("".join(CELLS[1]["source"]), scope)
    return scope


class NotebookDefaultsTests(unittest.TestCase):
    def test_every_listed_model_has_a_ready_json_that_loads(self):
        models = settings()["MODELS"]
        self.assertEqual(len(models), 5)
        for name, file in models.items():
            path = data.ROOT / "configs/models" / file
            self.assertTrue(path.exists(), file)
            m = modelcfg.load(name, path, fetch=lambda *a: {}, pin=lambda repo, rev: "0" * 40)
            if m["engine"] == "vllm":
                self.assertIn("--reasoning-parser", launch.vllm_args(m, 1))
            self.assertGreater(m["max_tokens"], 0)

    def test_the_settings_pin_vllm_and_free_disk_space(self):
        scope = settings()
        self.assertRegex(scope["VLLM_VERSION"], r"^\d+\.\d+\.\d+$")
        self.assertTrue(scope["FREE_DISK"])
        self.assertFalse({"agentic-core", "aider-polyglot-python"} & set(scope["PACKS"]))  # Colab cannot isolate them
        ast.parse("".join(CELLS[3]["source"]))  # the copy step is valid Python

    def test_a_name_without_a_repo_json_stops_instead_of_running_the_example(self):
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as t:
            Path(t, "models").mkdir()
            scope = {"MODELS": {"new-model": "new-model.json", "gemma": "gemma4-26b-a4b.json"}, "D": Path(t),
                     "Path": Path, "shutil": shutil, "json": json, "subprocess": subprocess}
            os.chdir(data.ROOT)
            try:
                with self.assertRaisesRegex(RuntimeError, "new-model.json"):
                    exec("".join(CELLS[3]["source"]), scope)
            finally:
                os.chdir(here)
            self.assertTrue(Path(t, "models/new-model.json").exists())  # made from the example, for the user to edit
            os.chdir(data.ROOT)
            try:  # still the example on the next run: it stops again rather than testing the example model
                with self.assertRaisesRegex(RuntimeError, "new-model.json"):
                    exec("".join(CELLS[3]["source"]), {**scope, "MODELS": {"new-model": "new-model.json"}})
            finally:
                os.chdir(here)
            self.assertEqual(json.loads(Path(t, "models/gemma4-26b-a4b.json").read_text())["hf_repo"],
                             "google/gemma-4-26B-A4B-it")

    def test_an_unedited_example_copy_is_replaced_by_the_repo_json(self):
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as t:
            Path(t, "models").mkdir()
            shutil.copy(data.ROOT / "configs/models/example-vllm.json", Path(t, "models/inkling-2-mini.json"))
            Path(t, "models/qwen3.8-27b.json").write_text('{"hf_repo": "my/edited"}')  # the user's own edit stays
            scope = {"MODELS": {"inkling-2-mini": "inkling-2-mini.json", "qwen3.8-27b": "qwen3.8-27b.json"},
                     "D": Path(t), "Path": Path, "shutil": shutil, "json": json, "subprocess": subprocess}
            os.chdir(data.ROOT)
            try:
                exec("".join(CELLS[3]["source"]), scope)
            finally:
                os.chdir(here)
            self.assertEqual(json.loads(Path(t, "models/inkling-2-mini.json").read_text())["hf_repo"],
                             "thinkingmachines/Inkling-2-Mini")
            self.assertEqual(json.loads(Path(t, "models/qwen3.8-27b.json").read_text())["hf_repo"], "my/edited")


if __name__ == "__main__":
    unittest.main()
