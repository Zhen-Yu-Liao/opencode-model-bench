"""Fourth-round review fixes for agent packs and checks."""
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path

from bench import agent, agentcheck, agentpack, data, packs, sandbox


class AgentReview4(unittest.TestCase):
    def test_only_pytest_checks_are_packed_and_python3_is_kept(self):
        with self.assertRaisesRegex(ValueError, "must start with"):
            agentpack.question("t", "x", "p", {}, {}, "cd src && python -m pytest -q")
        cmd, n = agentcheck.PYTEST.subn(r"\1 -I -m pytest", "python3 -m pytest -q t.py")
        self.assertEqual((cmd, n), ("python3 -I -m pytest -q t.py", 1))

    def test_runs_and_reports_share_a_single_turn_speed_sample(self):
        qs = {**{f"a/v1/t{i}": {"grader": {"kind": "agent"}} for i in range(5)},
              **{f"s/v1/q{i}": {"grader": {"kind": "exact"}} for i in range(3)}}
        self.assertEqual(packs.sample_of({"speed_sample": 5}, qs), ["s/v1/q0", "s/v1/q1", "s/v1/q2"])

    def test_take_limits_a_folder_pack(self):
        with tempfile.TemporaryDirectory() as t:
            folder = agentpack.from_dir(data.ROOT / "suites/src/agentic-core", t, take=2)
            self.assertEqual(len(data.jsonl(folder / "questions.jsonl")), 2)

    def test_sandbox_is_probed_once(self):
        calls = []

        def slow_probe():
            calls.append(1)
            time.sleep(0.2)
            return []
        with unittest.mock.patch.object(agent, "BLOCKED", []), unittest.mock.patch.object(sandbox, "probe", slow_probe), \
                unittest.mock.patch.object(agent.os, "geteuid", return_value=0):
            threads = [threading.Thread(target=agent.blocked) for _ in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
        self.assertEqual(len(calls), 1)

    def test_agent_tasks_are_skipped_without_root(self):
        with unittest.mock.patch.object(agent, "BLOCKED", []), unittest.mock.patch.object(agent.os, "geteuid", return_value=1000):
            r = agent.solve({"name": "m"}, {"grader": {}}, 5)
        self.assertEqual((r["status"], r["error"]), ("skipped", "agent tasks need root (Colab runs as root)"))

    @unittest.skipUnless(sandbox.probe() == [], "sandbox unavailable here")
    def test_a_non_pytest_check_never_passes_on_exit_code(self):
        with sandbox.workdir() as w:
            ok, out = agentcheck.check(w, {"check": "true"}, {"hidden": {}})
        self.assertFalse(ok)
        self.assertIn("must start with", out)


if __name__ == "__main__":
    unittest.main()
