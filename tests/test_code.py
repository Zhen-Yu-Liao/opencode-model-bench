import base64
import json
import os
import pickle
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import FakeModel  # noqa: E402

from bench import data, eval as bench_eval, lcb, packbuild, sandbox  # noqa: E402

ADD = "```python\nclass Solution:\n    def add(self, a, b):\n        return a + b\n```"
SUM = "```python\nprint(sum(map(int, input().split())))\n```"


def encoded(tests):
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode()


def lcb_row(qid, difficulty, tests, func=None):
    public, private = tests[:1], tests[1:]
    return {"question_id": qid, "difficulty": difficulty, "question_content": f"Solve {qid}.",
            "starter_code": "class Solution:\n    def add(self, a, b):" if func else "",
            "public_test_cases": json.dumps(public), "private_test_cases": encoded(private),
            "metadata": json.dumps({"func_name": func} if func else {}), "contest_date": "2025-03-01T00:00:00"}


FUNC = [{"testtype": "functional", "input": "1\n2", "output": "3"},
        {"testtype": "functional", "input": "-4\n4", "output": "0"}]
STDIN = [{"testtype": "stdin", "input": "1 2 3\n", "output": "6\n"},
         {"testtype": "stdin", "input": "10 -1\n", "output": "9"}]
ROWS = [lcb_row("add", "medium", FUNC, "add"), lcb_row("sum", "hard", STDIN), lcb_row("easy1", "easy", STDIN)]


SANDBOX = sandbox.probe() == []
HOME_PLANT = str(Path.home() / ".planted")
NEEDS = unittest.skipUnless(SANDBOX, "sandbox unavailable here (needs root, or unprivileged user namespaces)")


@NEEDS
class SandboxTests(unittest.TestCase):
    def test_probe_blocks_private_folder_and_network(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as private:
            Path(private).chmod(0o755)  # readable to anyone: only the mask can hide it
            Path(private, "secret").write_text("x")
            look = (f"import os, socket\nprint([n for _, n in socket.if_nameindex()])\ntry:\n    print(os.listdir({private!r}))\n"
                    "except PermissionError:\n    print('hidden')")  # a firewall cannot fake a lone loopback device
            if sandbox.sandboxuid.active():  # no network namespace: sockets are refused instead
                look = look.replace("print([n for _, n in socket.if_nameindex()])", "socket.socket()")
                self.assertIn("Operation not permitted", sandbox.run(["-c", look], hide=(private,))[2])
                return
            self.assertEqual(sandbox.run(["-c", look], hide=(private,))[1].split(), ["['lo']", "hidden"])

    def test_traversable_folder_counts_as_reachable(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as private:
            Path(private).chmod(0o711)
            self.assertEqual(sandbox.probe((private,)), [private])

    def test_output_and_scratch_space_are_bounded(self):
        with sandbox.workdir() as w:
            Path(w, "loud.py").write_text("import sys\nsys.stdout.write('x' * 40_000_000)")
            Path(w, "tmp.py").write_text("open('/tmp/bench-escape-check', 'w').write('x')")
            status, out, _ = sandbox.run(["loud.py"], cwd=w)
            self.assertLessEqual(len(out), sandbox.OUTPUT_BYTES)
            self.assertEqual(status, "error")  # past the 16 MB file limit the writer is killed
            Path(w, "long.py").write_text("print('WRONG')\nprint(' ' * 2_000_000)\nprint(42)")
            self.assertEqual(sandbox.run(["long.py"], cwd=w)[0], "output_limit")  # a cut stdout is never complete
            ns = not sandbox.sandboxuid.active()  # a private /tmp, or no writing to the shared one
            self.assertEqual(sandbox.run(["tmp.py"], cwd=w)[0], "ok" if ns else "error")
        self.assertFalse(Path("/tmp/bench-escape-check").exists())

    @unittest.skipUnless(os.geteuid() == 0, "the process cap applies to the uid nobody child")
    def test_process_count_is_capped(self):
        with sandbox.workdir() as w:
            Path(w, "fork.py").write_text("import os, time\nn = 0\ntry:\n    for _ in range(2000):\n"
                                          "        if os.fork() == 0:\n            time.sleep(5)\n            os._exit(0)\n"
                                          "        n += 1\nexcept OSError:\n    pass\nprint(n)")
            status, out, _ = sandbox.run(["fork.py"], timeout=3, cwd=w)
        self.assertEqual(status, "ok")  # an empty or killed run must not pass as "capped"
        self.assertLess(int(out.split()[0]), 300)

    def test_timeout_and_errors(self):
        with sandbox.workdir() as w:
            for name, code in (("loop.py", "while True: pass"), ("boom.py", "raise SystemExit(3)")):
                Path(w, name).write_text(code)
            self.assertEqual(sandbox.run(["loop.py"], timeout=1, cwd=w)[0], "timeout")
            self.assertEqual(sandbox.run(["boom.py"], cwd=w)[0], "error")

    def test_private_tests_refuse_objects(self):
        self.assertEqual(lcb.private_tests(encoded(STDIN)), STDIN)
        evil = base64.b64encode(zlib.compress(pickle.dumps(Path("/")))).decode()
        with self.assertRaises(pickle.UnpicklingError):
            lcb.private_tests(evil)

    def test_output_comparison(self):
        self.assertTrue(lcb.same_output("1.0000001 2\n", "1.0 2"))
        self.assertFalse(lcb.same_output("1 2", "1 3"))
        self.assertFalse(lcb.same_output("1", "1\n2"))
        self.assertFalse(lcb.same_output("nan", "5"))
        self.assertFalse(lcb.same_output("12345678901234567891", "12345678901234567890"))
        self.assertFalse(lcb.same_output("9" * 5000, "42"))  # beyond int()'s digit limit
        self.assertTrue(lcb.same_output("0" + "9" * 5000, "9" * 5000))
        self.assertFalse(lcb.strict_equal(lcb.last_json("[" * 100_000 + "]" * 100_000), []))
        self.assertFalse(lcb.strict_equal(True, 1))
        self.assertTrue(lcb.strict_equal([1, {"a": 2.0}], [1, {"a": 2}]))


@NEEDS
class CodePackTests(unittest.TestCase):
    def test_build_grade_and_end_to_end(self):
        with tempfile.TemporaryDirectory() as t:
            folder = packbuild.build("livecodebench-v6", t, rows=ROWS)
            self.assertLessEqual({"available": 2, "skipped_rows": 1}.items(), data.load(folder / "pack.json").items())
            qs = {q["id"]: q for q in data.jsonl(folder / "questions.jsonl")}
            self.assertEqual(qs["add"]["grader"]["func_name"], "add")
            spec = {**qs["add"]["grader"], "tests_path": str(folder / qs["add"]["grader"]["tests"])}
            self.assertTrue(lcb.grade(spec, ADD)["passed"])
            self.assertFalse(lcb.grade(spec, ADD.replace("a + b", "a - b"))["passed"])
            typed = ADD.replace("a, b):", "a: int, b: List[int]) -> Optional[int]:")  # as the starter code, no import
            self.assertTrue(lcb.grade(spec, typed)["passed"])
            self.assertTrue(lcb.grade(spec, typed.replace("python\n", "python\nfrom __future__ import annotations\n"))["passed"])
            self.assertFalse(lcb.grade(spec, "no code here")["passed"])
            stdin = {**qs["sum"]["grader"], "tests_path": str(folder / qs["sum"]["grader"]["tests"])}
            self.assertTrue(lcb.grade(stdin, SUM)["passed"])
            net = "```python\nimport socket\nsocket.create_connection(('1.1.1.1', 53), 2)\nprint(6)\n```"
            self.assertFalse(lcb.grade(stdin, net)["passed"])
            plant = ADD.replace("return a + b", f"__import__('os').symlink({HOME_PLANT!r}, 'args1.txt') or a + b")
            self.assertFalse(lcb.grade(spec, plant)["passed"])
            self.assertFalse(Path(HOME_PLANT).exists())

            answers = {qs["add"]["prompt"]: ADD, qs["sum"]["prompt"]: "```python\nprint(0)\n```"}
            store, out = Path(t, "store"), Path(t, "out")
            store.mkdir()
            with FakeModel(answers) as fake:
                data.save(Path(t, "m.json"), {"engine": "endpoint", "base_url": fake.url, "served_name": "fake", "gpu_label": "cpu"})
                data.save(Path(t, "eval.json"), {"suite_root": t, "suites": [{"pack": "livecodebench-v6/v1"}], "speed_sample": 0,
                                                 "models": {"coder": "m.json"}})
                args = ["--config", str(Path(t, "eval.json")), "--store", str(store), "--out", str(out)]
                self.assertEqual(bench_eval.main(["run", *args]), 0)
            summary = data.load(out / "summary.json")["summary"][0]
            self.assertEqual((summary["correct"], summary["scored"]), (1, 2))
            self.assertEqual(len(list((store / "cache" / "code").glob("*.json"))), 2)


if __name__ == "__main__":
    unittest.main()
