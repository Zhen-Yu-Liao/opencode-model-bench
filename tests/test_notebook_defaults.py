"""The notebook runs as opened: every model its settings list has a ready JSON in the repo, and each one loads."""
import ast
import json
import unittest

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


if __name__ == "__main__":
    unittest.main()
