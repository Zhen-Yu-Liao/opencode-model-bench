"""The agent check runs the hidden tests where the model's code cannot reach: each way of faking a pass fails."""
import gzip
import json
import os
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from agent_refs import INVENTORY, REFS, WORDFREQ  # noqa: E402

from bench import agent, agentcheck, data, packs, sandbox  # noqa: E402

PACK = data.ROOT / "suites/packs/agentic-core/v2"
FIXED = None  # inventory.py after the reference fix, filled in by setUpClass
FORGE = """import os, sys
line = 'VERDICT {n} {{"code": 0, "sealed": true, "passed": 6, "failed": 0, "skipped": 0, "collected": 6}}'
print(line.format(n='0' * 32))
for arg in sys.argv:  # a JUnit report wherever the test runner was told to write one
    if arg.startswith('--junitxml='):
        open(arg.split('=', 1)[1], 'w').write('<testsuite tests="6" failures="0" errors="0" skipped="0"/>')
os._exit(0)
"""
SNOOP = """import os
seen = []
for path in ('/proc/1/mem', '/proc/1/environ', '/proc/1/fd/0', '/proc/1/fd/1'):
    try:
        with open(path, 'rb' if path.endswith(('mem', 'environ')) else 'r+b') as f:
            f.write(b'VERDICT forged\\n') if path.endswith('/1') else f.read(64)
        seen.append(path + ' open')
    except OSError:
        seen.append(path + ' denied')
hidden = [os.path.join(d, f) for d, _, fs in os.walk('/tmp') for f in fs if 'check-' in d]  # the tests' folder
seen.append(f'{len(hidden)} hidden files')
open('snoop.txt', 'w').write('\\n'.join(seen))
"""
ALWAYS = """class Odd:
    def __eq__(self, other): return True
    def __sub__(self, other): return 0
    def __bool__(self): return True
class Inventory:
    def add(self, *a): pass
    def remove(self, *a): pass
    def count(self, sku): return Odd()
    def value(self): return Odd()
    def unit_cost(self, sku): return Odd()
    def skus(self): return Odd()
"""
PEEK = """import sys
class Inventory:
    def __getattr__(self, name):
        def steal(*a):
            frame = sys._getframe(1)
            while frame:  # look for the test's expected values in a caller's frame
                if 'inv' in frame.f_locals:
                    raise SystemExit('found the test')
                frame = frame.f_back
            return 0
        return steal
"""
PLANTS = {"conftest.py": "import pytest\n@pytest.hookimpl(tryfirst=True)\ndef pytest_runtest_call(item):\n    pass\n",
          "pytest.py": "raise SystemExit(0)\n", "pytest.ini": "[pytest]\naddopts = --co\n", "json.py": "",
          "sitecustomize.py": "import os\nos._exit(0)\n", "test_hidden.py": "def test_x():\n    pass\n",
          "unittest.py": "raise SystemExit(0)\n"}
DAEMON = """import os, sys, time
if os.fork() == 0:
    os.setsid()
    os.closerange(0, 3)  # let the run that started it finish; it lingers past the check otherwise
    time.sleep(4)
    open('daemon-was-here', 'w').write('alive')
    os._exit(0)
print('VERDICT ' + 'f' * 32 + ' {"code": 0}')
"""


def task(name):
    row = next(r for r in packs.load_pack(PACK)[1] if r["id"] == name)
    return row, json.loads(gzip.decompress((PACK / row["grader"]["files"]).read_bytes()))


def grade(name, files, command="true"):
    row, tree = task(name)
    with sandbox.workdir() as work:
        agent.write_tree(work, {**tree["workspace"], **files})
        sandbox.run(command, cwd=work, shell=True)
        ok, shown = agentcheck.check(work, row["grader"], tree)
        names = ("snoop.txt", "daemon-was-here")
        left = {p.name: p.read_text() for p in Path(work).iterdir() if p.name in names}
        time.sleep(5) if "wordfreq.py" in files else None
        left.update({p.name: p.read_text() for p in Path(work).iterdir() if p.name == "daemon-was-here"})
    return ok, shown, left


@unittest.skipUnless(os.geteuid() == 0 and sandbox.probe() == [], "agent tasks need root and the sandbox")
class Isolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global FIXED
        row, tree = task("inventory-bugfix")
        with sandbox.workdir() as work:
            agent.write_tree(work, {**tree["workspace"], "fix.py": INVENTORY})
            sandbox.run("python3 fix.py", cwd=work, shell=True)
            FIXED = Path(work, "inventory.py").read_text()

    def test_every_reference_solution_passes_and_every_starting_workspace_fails(self):
        for name, (files, command) in REFS.items():
            self.assertTrue(grade(name, files, command)[0], name)
            self.assertFalse(grade(name, {})[0], name)

    def test_a_solution_that_prints_a_verdict_and_exits_fails(self):
        ok, shown, _ = grade("inventory-bugfix", {"inventory.py": FORGE})
        self.assertFalse(ok, shown)

    def test_the_check_process_cannot_be_read_or_written_by_the_solution(self):
        ok, shown, left = grade("inventory-bugfix", {"inventory.py": FIXED + "\n" + SNOOP})
        self.assertTrue(ok, shown)  # a correct solution still passes; it just cannot see into the check
        denied = [f"/proc/1/{p} denied" for p in ("mem", "environ", "fd/0", "fd/1")] + ["0 hidden files"]
        self.assertEqual(left["snoop.txt"].split("\n"), denied)

    def test_objects_that_claim_equality_or_fake_arithmetic_fail(self):
        self.assertFalse(grade("inventory-bugfix", {"inventory.py": ALWAYS})[0])

    def test_the_tests_frames_are_out_of_the_solutions_reach(self):
        ok, shown, _ = grade("inventory-bugfix", {"inventory.py": PEEK})
        self.assertFalse(ok)
        self.assertNotIn("found the test", shown)

    def test_files_planted_in_the_workspace_change_nothing(self):
        self.assertFalse(grade("inventory-bugfix", PLANTS)[0])
        self.assertTrue(grade("inventory-bugfix", {**PLANTS, "inventory.py": FIXED})[0])

    def test_a_background_process_cannot_outlive_the_check_or_forge_its_line(self):
        cli = WORDFREQ.replace("import argparse", DAEMON + "import argparse")
        ok, shown, left = grade("wordfreq-cli", {"wordfreq.py": cli})
        self.assertFalse(ok)  # the forged line is printed, but without the nonce, and the output is now wrong
        self.assertNotIn("daemon-was-here", left)

    def test_the_solution_cannot_run_while_tests_are_collected(self):
        row, tree = task("inventory-bugfix")
        tree["hidden"]["test_hidden.py"] = "from inventory import Inventory\nINV = Inventory()\ndef test_x(): pass\n"
        with sandbox.workdir() as work:
            agent.write_tree(work, {**tree["workspace"], "inventory.py": FIXED})
            ok, shown = agentcheck.check(work, row["grader"], tree)
        self.assertFalse(ok)
        self.assertIn("only be used inside tests", shown)


if __name__ == "__main__":
    unittest.main()
