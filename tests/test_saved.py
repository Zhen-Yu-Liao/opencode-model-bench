"""Task machines kept as files: fetched with their hash checked, tools unpacked in place, the rest reported for building."""
import hashlib
import io
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

from bench import dockerenv, drive, saved

ITEMS = [{"id": "krama-01", "kind": "data"}, {"id": "skill-01", "kind": "skills", "task": "tasks/skills/a"},
         {"id": "term-01", "kind": "terminal", "image": "who/b:1"}, {"id": "term-02", "kind": "terminal", "image": "who/c:1"}]


class Saved(unittest.TestCase):
    def test_restore(self):
        with tempfile.TemporaryDirectory() as t, redirect_stdout(io.StringIO()):
            source, home = Path(t, "p", saved.FOLDER), Path(t, "home")
            source.mkdir(parents=True)
            home.mkdir()
            (source / "skillsbench_a.tar").write_bytes(b"a")
            (source / "who_b_1.tar").write_bytes(b"b")
            Path(t, "term-01").mkdir()
            Path(t, "term-01", "mod.py").write_text("x = 1")
            with tarfile.open(source / "tbextra_term-01.tar", "w") as tar:
                tar.add(Path(t, "term-01"), "term-01")
            listed = {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in source.iterdir()}
            with mock.patch.object(saved, "EXTRA", str(Path(t, "extra"))):
                self.assertEqual(saved.restore(ITEMS, listed, home, Path(t, "p")), ["term-02"])
                self.assertEqual(Path(t, "extra/term-01/mod.py").read_text(), "x = 1")
            self.assertEqual(sorted(p.name for p in (home / "images").iterdir()), ["skillsbench_a.tar", "who_b_1.tar"])
            with mock.patch.object(dockerenv, "IMAGES", str(home / "images")):  # where the runner looks for them
                self.assertTrue(dockerenv.stored_image("who/b:1").file.is_file())
            (home / "images/who_b_1.tar").unlink()
            listed["who_b_1.tar"]["sha256"] = "0" * 64
            with mock.patch.object(saved, "EXTRA", str(Path(t, "extra"))), self.assertRaises(ValueError):
                saved.restore(ITEMS, listed, home, Path(t, "p"))

    def test_drive_waits_when_it_is_too_busy(self):
        refuse = lambda why: HTTPError("u", 403, "", {}, io.BytesIO(why))  # noqa: E731
        with mock.patch.object(drive.time, "sleep"), mock.patch.object(drive, "urlopen") as ask:
            ask.side_effect = [refuse(b"userRateLimitExceeded"), "answer"]
            self.assertEqual(drive.get("https://x/", "k"), "answer")
            ask.side_effect = [refuse(b"insufficientPermissions")]
            with self.assertRaises(ValueError):
                drive.get("https://x/", "k")


if __name__ == "__main__":
    unittest.main()
