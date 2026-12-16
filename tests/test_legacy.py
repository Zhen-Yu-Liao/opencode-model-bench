import unittest
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from pathlib import Path

from bench import data, grade
from bench.import_legacy import archive_path, collect as ingest
from bench.legacy_logic import evaluate


class LegacyTests(unittest.TestCase):
    def test_label_checks_fail_closed_and_retain_partial_score(self):
        spec = {"kind": "legacy_fields", "fields": {"COUNT": "5", "SMALLEST": "BAC"},
                "partial": True, "max_sentences": 3}
        result = evaluate(spec, "COUNT: 7\nSMALLEST: BAC\nCHECK: 已驗證。")
        self.assertEqual(result["points"], 0.5)
        self.assertFalse(result["pass"])
        self.assertTrue(grade.score(spec, "COUNT: 5\nSMALLEST: BAC\nCHECK: 已驗證。"))
        self.assertFalse(grade.score(spec, "COUNT: 5\nCOUNT: 7\nSMALLEST: BAC\nCHECK: 已驗證。"))
        ez = {"kind": "legacy_fields", "fields": {"FAIL": "A,B", "PASS": "C,D"}, "max_sentences": 2}
        self.assertTrue(grade.score(ez, "FAIL： A，B\nPASS: C, D\nCHECK: 都核對了。"))
        self.assertFalse(grade.score(ez, "FAIL: B,A\nPASS: C,D\nCHECK: 都核對了。"))
        self.assertFalse(grade.score(ez, "FAIL: A,B\nPASS: C,D"))

    def test_archive_path_and_privacy(self):
        for bad in ("../reference.md", "/x", "x\\y", ""):
            with self.assertRaises(ValueError):
                archive_path(bad)
        with TemporaryDirectory() as t:
            root = Path(t)
            archive = root / "source.zip"
            with ZipFile(archive, "w") as z:
                for i in range(1, 11):
                    p = f"qwen38benchmark/task{i}/"
                    ids = ["easy", "medium", "hard"] if i == 1 else ["A","B"] if i < 5 else ["one"]
                    mode = "closed_book" if i == 1 else "vision"
                    spec = {"task_id": i, "tool_mode": mode, "required_outputs": [], "timeout_seconds": 60,
                            "cases": [{"id": name, "title": name, "prompt": "prompt.txt", "attachments": []}
                                      for name in ids]}
                    z.writestr(p+"task.json", data.canonical(spec))
                    z.writestr(p+"prompt.txt", "Candidate")
                    reference = """EVALUATOR_ONLY
## easy
- \`FAIL: A,B\`
- \`PASS: C,D\`
## medium
| L1 | K1 | alpha |
| L2 | K2 | beta |
| L3 | K3 | gamma |
| L4 | K4 | delta |
## hard
- \`COUNT: 5\`
- \`SMALLEST: BAC\`
""".replace(chr(92)+chr(96),chr(96))
                    z.writestr(p+"reference.md", reference)
                    z.writestr(p+"logs/keys.txt", "MUST_NOT_IMPORT")
            dest = root / "private"
            inventory, _ = ingest(archive, dest)
            self.assertEqual(len(inventory), 15)
            self.assertEqual(sum(x["state"] == "ready" for x in inventory), 3)
            self.assertEqual(len(list(dest.rglob("keys.txt"))), 0)
            self.assertNotIn("EVALUATOR_ONLY", (dest/"task1.jsonl").read_text())
            self.assertEqual(len(data.experiment(dest/"experiment.task1.a100.json")[3]), 9)
