"""The Chinese question set: packages are checked before use, questions become pack rows, and answers are graded."""
import gzip
import hashlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from bench import drive, grade, images, packs, reproduce, sandbox, scorecard, zh240, zhgrade

TESTS = gzip.compress(json.dumps([{"input": "1", "output": "1", "testtype": "stdin"}]).encode(), mtime=0)
ITEMS = [
    {"id": "a", "type": "看圖", "source": "s", "prompt": "看圖", "grader": "number", "image": "images/a.png", "answer": "8", "lo": 7.9, "hi": 8.1},
    {"id": "b", "type": "程式", "source": "s", "prompt": "寫程式", "grader": "code", "tests": "tests/b.json.gz", "func_name": None},
    {"id": "c", "type": "邏輯", "source": "s", "prompt": "填表", "grader": "table", "answer": {"1": {"姓名": "Bob"}}},
    {"id": "d", "type": "遵守指令", "source": "s", "prompt": "寫", "grader": "rules", "rules": {"total": [2, 3]}}]


def package(folder):
    path = Path(folder, "題.zip")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("題/items.json", json.dumps(ITEMS))
        z.writestr("題/images/a.png", b"png")
        z.writestr("題/tests/b.json.gz", TESTS)
        run = zipfile.ZipInfo("題/run.sh")
        run.external_attr = 0o100755 << 16
        z.writestr(run, "x")
    return {"suites": [{"pack": f"{zh240.SINGLE}/v1"}], "packages": [
        {"pack": zh240.SINGLE, "file": "題.zip", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        {"pack": zh240.AGENT, "file": "none.zip", "sha256": "0" * 64}]}


class Package(unittest.TestCase):
    def test_from_archive_to_graded_answer(self):
        with tempfile.TemporaryDirectory() as t, redirect_stdout(io.StringIO()):
            cfg, home = package(t), Path(t, "home")
            got = zh240.fetch(cfg, home, t)  # only the pack this part needs; the other file does not exist
            self.assertEqual(list(got), [zh240.SINGLE])
            self.assertTrue(os.access(got[zh240.SINGLE] / "run.sh", os.X_OK))
            self.assertEqual(zh240.fetch(cfg, home), got)  # already there: neither folder nor Drive is asked
            zh240.build(zh240.SINGLE, got[zh240.SINGLE], home / "suites")
            qs = {q["id"]: q for q in packs.questions({**cfg, "suite_root": str(home / "suites")}).values()}
            sent = images.chat_prompt(qs["a"])[0]["content"]
            self.assertEqual([p["type"] for p in sent], ["image_url", "text"])
            self.assertTrue(grade.score(qs["a"]["grader"], "推導\n答案：8 ns"))
            self.assertTrue(grade.score(qs["c"]["grader"], '```json\n{"1": {"姓名": "Bob"}}\n```'))
            self.assertTrue(Path(qs["b"]["grader"]["tests_path"]).is_file())
            self.assertEqual(scorecard.kind_of(qs["a"]), "看圖")

    def test_another_version_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            cfg = package(t)
            cfg["packages"][0]["sha256"] = "1" * 64
            with self.assertRaises(ValueError):
                zh240.fetch(cfg, Path(t, "home"), t)
            self.assertEqual(zh240.fetch({"suites": []}, Path(t)), {})

    def test_a_small_trial(self):
        with tempfile.TemporaryDirectory() as t:
            a = mock.Mock(experiment="zh-240", part="direct", only=[], endpoint=None, hold=None, pick=["*-01", "if-02"])
            _, cfg = reproduce.config(Path(t), a)
            kept = json.loads(Path(cfg["questions"]).read_text())["questions"]
            self.assertEqual(sum(u.startswith(zh240.SINGLE) for u in kept), 7)
            self.assertEqual(len(kept), 12)  # the agent half stays in the lock; its pack is not selected

    def test_lock_covers_all_240(self):
        cfg, locked = reproduce.experiment(name="zh-240")
        count = {p: sum(u.startswith(p) for u in locked["questions"]) for p in locked["packs"]}
        self.assertEqual(count, {zh240.SINGLE: 96, zh240.AGENT: 144})
        for path in cfg["models"].values():
            self.assertTrue((reproduce.EXPERIMENTS / "zh-240" / path).is_file())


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


class Drive(unittest.TestCase):
    def test_only_the_same_content_is_taken(self):
        listing = json.dumps({"files": [{"id": "old", "sha256Checksum": "x"}, {"id": "new", "sha256Checksum": "y"}]}).encode()
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(os.environ, BENCH_DRIVE_TOKEN="k"), \
                mock.patch.object(drive, "get", side_effect=[io.BytesIO(listing), io.BytesIO(b"data"), io.BytesIO(listing)]) as get:
            drive.download("題's.zip", "y", Path(t, "f"))
            self.assertEqual(Path(t, "f").read_bytes(), b"data")
            self.assertIn("/new?", get.call_args_list[1].args[0])
            with self.assertRaises(ValueError):
                drive.download("題's.zip", "z", Path(t, "g"))


class Grading(unittest.TestCase):
    def test_numbers(self):
        for text, want in {"答案：1,234.5 元": 1234.5, "**答案：** $3.2\\times 10^{-4}$": 3.2e-4, "答案：6×10⁻³": 6e-3, "答案：\\frac{1}{4}": .25,
                           "答案：x = −2（單位：m 3）": -2, "答案：1\n答案：2": 2, "是 5": None, "答案：1×10^99999": None}.items():
            got = zhgrade.number(text)
            self.assertTrue(got == want if want is None else abs(got - want) < 1e-12, (text, got))
        pair = {"form": "pair", "value": "60, 1"}
        self.assertEqual([zhgrade.check(pair, x) for x in ("答案：60，1", "答案：1, 60")], [True, False])

    def test_rules(self):
        for rule, good, bad in [
                ({"split": "numbered", "count": 2, "each": [1, 2], "distinct": True}, "1. 天地\n2. 日月", "1. 天地\n2. 天地"),
                ({"total": [2, 4], "no_repeat_char": True}, "天地，人", "天天"),
                ({"split": "lines", "require": ["春"], "forbid": ["秋"]}, "春天\n春雨", "春天\n秋雨"),
                ({"max": {"的": 1}, "exact": {"好": 1}, "no_latin": True}, "好的", "好的 ok")]:
            self.assertEqual([zhgrade.rules(rule, x) for x in (good, bad)], [True, False], rule)

    @unittest.skipUnless(__import__("importlib.util").util.find_spec("pypinyin"), "needs pypinyin")
    def test_rhyme(self):
        rule = {"split": "lines", "rhyme": True}
        self.assertTrue(zhgrade.rules(rule, "一\n床前明月光\n二\n低頭思故鄉"))
        self.assertFalse(zhgrade.rules(rule, "一\n床前明月光\n二\n春眠不覺曉"))


if __name__ == "__main__":
    unittest.main()
