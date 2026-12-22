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

from bench import agent, agentpack, data, eval as bench_eval, ocagent, packs, relay, sandbox, scoring  # noqa: E402

FIX = """cat > fix.py <<'EOF'
s = open('inventory.py').read()
s = s.replace('/ qty)', '/ new_count)').replace('qty > count + 1', 'qty > count')
s = s.replace('        self.items[sku] = (count - qty, cost)',
              '        if count == qty:\\n            del self.items[sku]\\n        else:\\n            self.items[sku] = (count - qty, cost)')
open('inventory.py', 'w').write(s)
EOF
python fix.py && python -m pytest -q -p no:cacheprovider test_inventory.py"""
SANDBOX = os.geteuid() == 0 and sandbox.probe() == [] and sandbox.sandboxuid.namespaces()  # episodes need a netns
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
                             (data.ROOT / "suites/packs/agentic-core/v2/questions.jsonl").read_text())

    @REAL
    def test_opencode_episode_solves_and_fails(self):
        qs = packs.questions({"suites": [{"repo": "suites/packs/agentic-core/v2", "categories": ["debugging"]}]})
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

    def test_files_cannot_escape_the_workspace(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaises(ValueError):
            agent.write_tree(t, {"../outside.txt": "x"})

    @REAL
    def test_agent_run_end_to_end_with_dashboard(self):
        steps = scripted([shell("echo '{}' > report.json"), "Done."])
        with tempfile.TemporaryDirectory() as t, FakeModel(steps) as fake:
            args = pack_config(t, fake.url, [{"repo": "suites/packs/agentic-core/v2"}, {"repo": "suites/packs/smoke/v1"}])
            self.assertEqual(bench_eval.main(["run", *args]), 0)
            folder = Path(t, "results/agent_cpu_v1")
            self.assertEqual(len(list((folder / "attempts").glob("agentic-core*.json"))), 5)
            self.assertFalse(any(p.name.startswith("agentic-core") for p in (folder / "speed").glob("*.json")))
            summary = json.loads(Path(t, "out/summary.json").read_text())["summary"]
            core = next(s for s in summary if s["benchmark"] == "agentic-core")
            self.assertEqual((core["correct"], core["scored"]), (0, 5))

    def test_polyglot_from_an_archive(self):
        self.check_polyglot(verify=False)

    @unittest.skipUnless(os.geteuid() == 0 and sandbox.probe() == [], "agent tasks need root and the sandbox")
    def test_polyglot_keeps_only_exercises_whose_reference_passes(self):
        self.assertEqual(self.check_polyglot(verify=True), ["python-two-fer"])

    def check_polyglot(self, verify):
        test = ("import unittest\nfrom {m} import {m}\nclass T(unittest.TestCase):\n"
                "    def test_it(self):\n        self.assertEqual({m}('Ada'), 'One for Ada, one for me.')\n")
        files = {"p/python/exercises/practice/two-fer/.meta/config.json":
                 json.dumps({"files": {"solution": ["two_fer.py"], "test": ["two_fer_test.py"]}}),
                 "p/python/exercises/practice/two-fer/.docs/instructions.md": "Say 'One for X, one for me.'",
                 "p/python/exercises/practice/two-fer/two_fer.py": "def two_fer(name='you'):\n    pass\n",
                 "p/python/exercises/practice/two-fer/two_fer_test.py": test.format(m="two_fer"),
                 "p/python/exercises/practice/two-fer/.meta/example.py":
                 "def two_fer(name='you'):\n    return f'One for {name}, one for me.'\n"}
        for name, text in list(files.items()):  # the same exercise again, with a reference that fails its test
            if "two-fer/" in name:
                files[name.replace("two-fer", "two-far").replace("two_fer", "two_far")] = text.replace("two_fer", "two_far")
        files["p/python/exercises/practice/two-far/.meta/example.py"] = "def two_far(name='you'):\n    return ''\n"
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w:gz") as tar:
            for name, text in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(text.encode())
                tar.addfile(info, io.BytesIO(text.encode()))
        with tempfile.TemporaryDirectory() as t:
            folder = agentpack.polyglot(t, archive=raw.getvalue(), verify=verify)
            meta, rows = packs.load_pack(folder)
        row = next(r for r in rows if r["id"] == "python-two-fer")
        self.assertIn("two_fer.py", row["prompt"])
        self.assertEqual((row["grader"]["checks"], row["grader"]["remote"]), (["two_fer_test.py"], ["two_fer"]))
        self.assertEqual((meta["revision"], folder.name), (agentpack.POLYGLOT[1], agentpack.VERSION))
        return [r["id"] for r in rows]


if __name__ == "__main__":
    unittest.main()
