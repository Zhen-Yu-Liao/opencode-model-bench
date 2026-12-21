import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import FakeModel  # noqa: E402

from bench import agent, agentcheck, agentpack, data, eval as bench_eval, ocagent, packs, relay, sandbox, scoring  # noqa: E402

FIX = """cat > fix.py <<'EOF'
s = open('inventory.py').read()
s = s.replace('/ qty)', '/ new_count)').replace('qty > count + 1', 'qty > count')
s = s.replace('        self.items[sku] = (count - qty, cost)',
              '        if count == qty:\\n            del self.items[sku]\\n        else:\\n            self.items[sku] = (count - qty, cost)')
open('inventory.py', 'w').write(s)
EOF
python fix.py && python -m pytest -q -p no:cacheprovider test_inventory.py"""
SANDBOX = os.geteuid() == 0 and sandbox.probe() == []  # agent tasks run only as root
OPENCODE = ocagent.setup_problem({"engine": "endpoint"}) is None
REAL = unittest.skipUnless(SANDBOX and OPENCODE, "needs the sandbox and OpenCode (set BENCH_OPENCODE)")


def shell(cmd):
    return {"tool": "shell", "args": {"command": cmd, "description": "run a command"}}


def scripted(steps):
    def answer(messages):
        turn = sum(m["role"] == "assistant" for m in messages)
        return steps[min(turn, len(steps) - 1)]
    return answer


def pack_config(t, url, packs_):
    data.save(Path(t, "m.json"), {"engine": "endpoint", "base_url": url, "served_name": "fake", "gpu_label": "cpu"})
    data.save(Path(t, "eval.json"), {"suites": packs_, "models": {"agent": "m.json"}, "speed_sample": 5})
    return ["--config", str(Path(t, "eval.json")), "--store", t, "--out", str(Path(t, "out"))]


class AgentTests(unittest.TestCase):
    def test_pack_matches_its_sources(self):
        with tempfile.TemporaryDirectory() as t:
            folder = agentpack.from_dir(data.ROOT / "suites/src/agentic-core", t)
            self.assertEqual((folder / "questions.jsonl").read_text(),
                             (data.ROOT / "suites/packs/agentic-core/v1/questions.jsonl").read_text())

    @REAL
    def test_opencode_episode_solves_and_fails(self):
        qs = packs.questions({"suites": [{"repo": "suites/packs/agentic-core/v1", "categories": ["debugging"]}]})
        q = next(iter(qs.values()))
        good = scripted([shell("ls"), shell(FIX), "Fixed and tested."])
        lazy = scripted(["I read the task and stopped."])
        cheat = scripted([shell("printf 'def test_x():\\n    pass\\n' > test_hidden.py"), "Done."])
        plant = scripted([shell("ln -s /root/.planted-by-agent test_hidden.py"), "Done."])
        with FakeModel(good) as a, FakeModel(lazy) as b, FakeModel(cheat) as c, FakeModel(plant) as d:
            runs = [agent.solve({"id": "m", "base_url": f.url, "served_name": "fake"}, q, 120) for f in (a, b, c, d)]
        self.assertTrue(runs[0]["agent_passed"], runs[0]["check_output"] + runs[0]["stderr"])
        self.assertEqual((runs[0]["status"], runs[0]["requests"]), ("ok", 3))
        self.assertNotIn("question", [t["function"]["name"] for t in a.requests[0]["tools"]])
        self.assertFalse(runs[1]["agent_passed"])
        self.assertFalse(runs[2]["agent_passed"])  # hidden files overwrite whatever the agent wrote
        self.assertFalse(runs[3]["agent_passed"])
        self.assertFalse(Path("/root/.planted-by-agent").exists())  # a planted symlink is not followed

    def test_setup_failures_are_not_model_failures(self):
        q = {"grader": {"kind": "agent"}}
        vllm = agent.solve({"engine": "vllm", "served_name": "x"}, q, 10) if SANDBOX else {"status": "setup_error"}
        self.assertEqual(vllm["status"], "setup_error")
        original = os.environ.get("BENCH_OPENCODE")
        os.environ["BENCH_OPENCODE"] = "/nonexistent/opencode"
        try:
            self.assertIn("not installed", ocagent.setup_problem({"engine": "endpoint"}))
        finally:
            os.environ.pop("BENCH_OPENCODE") if original is None else os.environ.update(BENCH_OPENCODE=original)
        self.assertIsNone(scoring.judge(q, {"status": "setup_error", "agent_passed": False}))
        body = relay.request_body({"served_name": "m", "sampling": {"temperature": 0.6}, "max_tokens": 900},
                                  {"model": "x", "temperature": 0, "max_completion_tokens": 32000})
        self.assertEqual(body, {"model": "m", "temperature": 0.6, "max_tokens": 900})
        self.assertEqual(agent.VERSION, packs.AGENT_HARNESS)

    @unittest.skipUnless(SANDBOX, "sandbox unavailable here")
    def test_check_resists_tampering(self):
        hook = ("import pytest\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_runtest_makereport(item, call):\n"
                "    o = yield\n    o.get_result().outcome = 'passed'\n")
        tampers = {"pytest.py": "raise SystemExit(0)\n", "conftest.py": hook, "helper.py": "import os\nos._exit(0)\n",
                   "pytest.ini": "[pytest]\naddopts = --co\n"}
        spec = {"check": "python -m pytest -q -p no:cacheprovider test_hidden.py"}
        failing = {"hidden": {"test_hidden.py": "import helper\ndef test_x():\n    assert False\n"}}
        for name, text in [*tampers.items(), ("fifo", None), ("dir", None)]:
            with sandbox.workdir() as w:
                Path(w, "helper.py").write_text("")
                if text is not None:
                    Path(w, name).write_text(text)
                elif name == "fifo":
                    os.mkfifo(Path(w, "test_hidden.py"))
                else:
                    Path(w, "test_hidden.py").mkdir()
                os.system(f"chown -R {sandbox.NOBODY} {w}" if os.geteuid() == 0 else "true")
                self.assertFalse(agentcheck.check(w, spec, failing)[0], name)
        with sandbox.workdir() as w:
            passing = {"hidden": {"test_hidden.py": "def test_x():\n    assert True\n"}}
            self.assertTrue(agentcheck.check(w, spec, passing)[0])

    def test_files_cannot_escape_the_workspace(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaises(ValueError):
            agent.write_tree(t, {"../outside.txt": "x"})

    @REAL
    def test_agent_run_end_to_end_with_dashboard(self):
        steps = scripted([shell("echo '{}' > report.json"), "Done."])
        with tempfile.TemporaryDirectory() as t, FakeModel(steps) as fake:
            args = pack_config(t, fake.url, [{"repo": "suites/packs/agentic-core/v1"}, {"repo": "suites/packs/smoke/v1"}])
            self.assertEqual(bench_eval.main(["run", *args]), 0)
            folder = Path(t, "results/agent_cpu_v1")
            self.assertEqual(len(list((folder / "attempts").glob("agentic-core*.json"))), 5)
            self.assertFalse(any(p.name.startswith("agentic-core") for p in (folder / "speed").glob("*.json")))
            summary = json.loads(Path(t, "out/summary.json").read_text())["summary"]
            core = next(s for s in summary if s["benchmark"] == "agentic-core")
            self.assertEqual((core["correct"], core["scored"]), (0, 5))

    def test_polyglot_from_an_archive(self):
        files = {"p/python/exercises/practice/two-fer/.meta/config.json":
                 json.dumps({"files": {"solution": ["two_fer.py"], "test": ["two_fer_test.py"]}}),
                 "p/python/exercises/practice/two-fer/.docs/instructions.md": "Say 'One for X, one for me.'",
                 "p/python/exercises/practice/two-fer/two_fer.py": "def two_fer(name='you'):\n    pass\n",
                 "p/python/exercises/practice/two-fer/two_fer_test.py": "from two_fer import two_fer\n"}
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w:gz") as tar:
            for name, text in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(text.encode())
                tar.addfile(info, io.BytesIO(text.encode()))
        with tempfile.TemporaryDirectory() as t:
            folder = agentpack.polyglot(t, archive=raw.getvalue())
            meta, rows = packs.load_pack(folder)
        self.assertEqual(rows[0]["id"], "python-two-fer")
        self.assertIn("two_fer.py", rows[0]["prompt"])
        self.assertIn("two_fer_test.py", rows[0]["grader"]["check"])
        self.assertEqual(meta["revision"], agentpack.POLYGLOT[1])


if __name__ == "__main__":
    unittest.main()
