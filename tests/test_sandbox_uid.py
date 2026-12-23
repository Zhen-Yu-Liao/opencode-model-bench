"""The sandbox for runtimes without namespaces (Colab): a fresh uid per folder, no network, nothing left behind."""
import os
import subprocess
import sys
import time
import unittest
import unittest.mock
from pathlib import Path

from bench import agent, sandbox, sandboxuid


@unittest.skipUnless(os.geteuid() == 0, "the fallback switches to other uids, which needs root")
class UidSandboxTests(unittest.TestCase):
    def setUp(self):
        self.modes = {p: os.stat(p).st_mode & 0o7777 for p in (*sandboxuid.SHARED, "/root")}
        patch = unittest.mock.patch.object(sandboxuid, "namespaces", lambda: False)
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self):  # the fallback closes shared folders; give this machine its own settings back
        for path, mode in self.modes.items():
            os.chmod(path, mode)

    def test_each_folder_has_its_own_uid_and_no_network(self):
        look = ("import os, socket, tempfile\nprint(os.getuid(), tempfile.gettempdir().startswith('/var/tmp/bench-tmp-'))\n"
                "for family in (socket.AF_INET, socket.AF_INET6):\n    try:\n        socket.socket(family)\n"
                "        print('network')\n    except PermissionError:\n        pass\nsocket.socket(socket.AF_UNIX)\n"
                "print(os.access('/root', os.R_OK), os.access('/tmp', os.W_OK), os.access('/var/tmp', os.W_OK))")
        with sandbox.workdir() as a, sandbox.workdir() as b:
            first = sandbox.run(["-c", look], cwd=a)[1].split()
            again = sandbox.run(["-c", look], cwd=a)[1].split()
            other = sandbox.run(["-c", look], cwd=b)[1].split()
            self.assertEqual(os.stat(a).st_uid, int(first[0]))
        self.assertEqual(first, again)  # the same folder keeps its uid between runs (episode, then check)
        self.assertNotEqual(first[0], other[0])
        self.assertGreaterEqual(int(first[0]), 200000)
        self.assertEqual(first[1:], ["True", "False", "False", "False"])  # private TMPDIR; no network, /root, /tmp
        # or shared /var/tmp, where files would outlive the work folder and could fill the disk

    def test_nothing_outlives_the_run_and_the_probe_passes(self):
        self.assertEqual(sandbox.probe(), [])
        with sandbox.workdir() as w:
            sandbox.run("setsid sleep 30 & (sleep 31 &) ; true", cwd=w, shell=True, timeout=3)
            uid = os.stat(w).st_uid
        left = {p: Path(f"/proc/{p}/status").read_text()[:300] for p in sandboxuid.leftovers(uid)}
        self.assertEqual(left, {})

    def test_a_zombie_waiting_on_an_outside_parent_is_not_a_leftover(self):  # CI: orphans reaped late
        uid, code = sandboxuid.fresh_uid(), "import os, time\npid = os.fork() or os._exit(0)\nprint(pid, flush=True)\ntime.sleep(9)"
        p = subprocess.Popen(["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups", "--",
                              sys.executable, "-I", "-c", code], stdout=subprocess.PIPE, text=True)
        try:
            child = p.stdout.readline().strip()
            time.sleep(0.3)  # the child has exited; its parent sleeps without reaping it
            self.assertEqual((sandboxuid.owned(str(p.pid), uid), sandboxuid.owned(child, uid)), (True, False))
        finally:
            p.kill()
            p.wait()

    def test_a_python_under_a_closed_folder_is_refused_with_a_reason(self):
        with unittest.mock.patch.object(sys, "prefix", "/root/.pyenv/versions/3.14"):
            self.assertIn("Python lives under /root", sandbox.probe()[0])
        self.assertEqual(os.stat("/root").st_mode & 0o7777, self.modes["/root"])  # refused before closing

    def test_agent_episodes_are_refused_not_run_unlimited(self):
        with self.assertRaisesRegex(RuntimeError, "network isolation"):
            sandbox.run(["-c", "print('ran')"], loopback=True)
        agent.BLOCKED.clear()
        try:
            self.assertIn("network namespaces", agent.blocked())
        finally:
            agent.BLOCKED.clear()

    def test_a_filter_that_cannot_be_installed_stops_the_run(self):
        broken = sandboxuid.SECCOMP.replace("libc.prctl(38, 1, 0, 0, 0)", "1")
        with unittest.mock.patch.object(sandboxuid, "SECCOMP", broken), sandbox.workdir() as w:
            status, out, _ = sandbox.run(["-c", "print('ran')"], cwd=w)
        self.assertEqual((status, out), ("error", ""))
        self.assertTrue(Path(w).name.startswith("bench-sandbox-"))


if __name__ == "__main__":
    unittest.main()
