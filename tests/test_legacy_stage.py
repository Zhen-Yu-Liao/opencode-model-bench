import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.legacy_stage import Stage


class CaseStageTests(unittest.TestCase):
    def test_future_material_is_not_staged(self):
        with TemporaryDirectory() as t:
            p = Path(t)
            base = p / "source" / "candidate" / "task8"
            base.mkdir(parents=True)
            def entry(name, value):
                raw = value.encode()
                (base / name).write_bytes(raw)
                return {"path": "candidate/task8/"+name, "bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest()}
            turns = [{"prompt_file": entry(f"turn{i}.txt", f"prompt{i}"),
                      "attachments": [entry(f"evidence{i}.pdf", f"evidence{i}")]}
                     for i in range(1, 4)]
            turns.append({"prompt_file": entry("turn4.txt", "prompt4"), "attachments": []})
            s = Stage(p/"source", {"task": 8, "turns": turns}, p/"candidate")
            for i in range(1, 5):
                prompt, _ = s.next()
                self.assertEqual(prompt, f"prompt{i}")
                tracked = {f.name for f in s.path.iterdir()}
                self.assertEqual(tracked, {f"evidence{j}.pdf" for j in range(1, min(i, 3)+1)})

    def test_reject_modified_reference_or_bad_link(self):
        with TemporaryDirectory() as t:
            p = Path(t)
            for name in ("evaluator/task8/reference.md", "candidate/task8/../oops"):
                s = Stage(p/"source", {"task": 8, "turns": [{"prompt_file": {"path": name}}]},
                          p/("attempt"+str(len(name))))
                with self.assertRaisesRegex(ValueError, "candidate directory"):
                    s.next()
