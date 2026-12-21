"""The notebook installs the vLLM version the settings ask for, even over another installed version."""
import json
import sys
import tempfile
import types
import unittest
import unittest.mock
from pathlib import Path

from bench import data

CELL = json.loads((data.ROOT / "notebooks/eval.ipynb").read_text())["cells"][4]


def run_cell(installed, wanted):
    calls = []
    sub = types.SimpleNamespace(run=lambda args, **k: calls.append(args) or types.SimpleNamespace(stdout=""))
    with tempfile.TemporaryDirectory() as t, \
            unittest.mock.patch("importlib.metadata.version", return_value=installed):
        Path(t, "m.json").write_text('{"hf_repo": "o/m"}')
        scope = {"json": json, "Path": Path, "sys": sys, "subprocess": sub, "paths": {"m": str(Path(t, "m.json"))},
                 "VLLM_VERSION": wanted, "shutil": __import__("shutil")}
        exec("".join(CELL["source"]), scope)
    return [c for c in calls if "install" in c]


class NotebookVllmTests(unittest.TestCase):
    def test_a_different_installed_version_is_replaced(self):
        self.assertEqual(run_cell("0.10.0", "0.11.0"), [[sys.executable, "-m", "pip", "install", "-q", "vllm==0.11.0"]])
        self.assertEqual(run_cell("0.11.0", "0.11.0"), [])
        self.assertEqual(run_cell("0.10.0", ""), [])  # no pin: keep what is there


if __name__ == "__main__":
    unittest.main()
