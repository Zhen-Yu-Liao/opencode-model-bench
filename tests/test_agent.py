import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import FakeModel  # noqa: E402

from bench import agent, agentpack, data, eval as bench_eval, packs, sandbox  # noqa: E402

FIX = """cat > fix.py <<'EOF'
s = open('inventory.py').read()
s = s.replace('/ qty)', '/ new_count)').replace('qty > count + 1', 'qty > count')
s = s.replace('        self.items[sku] = (count - qty, cost)',
              '        if count == qty:\\n            del self.items[sku]\\n        else:\\n            self.items[sku] = (count - qty, cost)')
open('inventory.py', 'w').write(s)
EOF
python fix.py && python -m pytest -q -p no:cacheprovider test_inventory.py"""


def bash(cmd):
    return f"I will run this.\n```bash\n{cmd}\n```"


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
            agentpack.from_dir(data.ROOT / "suites/src/agentic-core", t)
            built = data.load(Path(t, "agentic-core/v1/pack.json"))
        self.assertEqual(built["assets"], data.load(data.ROOT / "suites/packs/agentic-core/v1/pack.json")["assets"])

    @unittest.skipUnless(sandbox.probe() == [], "sandbox unavailable here")
    def test_episode_solves_and_fails(self):
        qs = packs.questions({"suites": [{"repo": "suites/packs/agentic-core/v1", "categories": ["debugging"]}]})
        q = next(iter(qs.values()))
        good = scripted(["no code block here", bash("ls"), bash(FIX), bash(f"echo {agent.SUBMIT}")])
        lazy = scripted([bash("cat inventory.py"), bash(f"echo {agent.SUBMIT}")])
        cheat = scripted([bash("printf 'def test_x():\\n    pass\\n' > test_hidden.py"), bash(f"echo {agent.SUBMIT}")])
        plant = scripted([bash("ln -s /root/.planted-by-agent test_hidden.py"), bash(f"echo {agent.SUBMIT}")])
        with FakeModel(good) as a, FakeModel(lazy) as b, FakeModel(cheat) as c, FakeModel(plant) as d:
            runs = [agent.solve({"id": "m", "base_url": f.url, "served_name": "fake"}, q, 120) for f in (a, b, c, d)]
        self.assertTrue(runs[0]["agent_passed"], runs[0]["check_output"])
        self.assertEqual(runs[0]["steps"], 4)
        self.assertEqual(runs[0]["transcript"][0]["command"], None)
        self.assertEqual(runs[0]["transcript"][2]["status"], "ok")
        self.assertFalse(runs[1]["agent_passed"])
        self.assertFalse(runs[2]["agent_passed"])  # hidden files overwrite whatever the agent wrote
        self.assertFalse(runs[3]["agent_passed"])
        self.assertFalse(Path("/root/.planted-by-agent").exists())  # a planted symlink is not followed

    def test_files_cannot_escape_the_workspace(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaises(ValueError):
            agent.write_tree(t, {"../outside.txt": "x"})

    @unittest.skipUnless(sandbox.probe() == [], "sandbox unavailable here")
    def test_agent_run_end_to_end_with_dashboard(self):
        steps = scripted([bash("echo '{}' > report.json"), bash(f"echo {agent.SUBMIT}")])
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
