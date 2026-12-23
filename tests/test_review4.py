"""Fourth-round review fixes: probe failures are reported, test data is never shared between questions."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_code import STDIN, lcb_row  # noqa: E402

from bench import packbuild, sandbox  # noqa: E402


class FourthReview(unittest.TestCase):
    def test_probe_reports_a_work_folder_it_cannot_make(self):
        with unittest.mock.patch.object(sandbox.tempfile, "mkdtemp", side_effect=OSError("no space")):
            self.assertEqual(sandbox.probe(), ["probe failed: no space"])

    def test_two_questions_never_share_a_test_file(self):
        rows = [lcb_row("a b", "hard", STDIN), lcb_row("a-b", "hard", STDIN)]  # both sanitize to a-b
        with tempfile.TemporaryDirectory() as t, self.assertRaisesRegex(ValueError, "used twice"):
            packbuild.build("livecodebench-v6", t, rows=rows)

    @unittest.skipUnless(os.geteuid() == 0 and shutil.which("setpriv"), "needs root to become an ordinary user")
    def test_without_root_private_folders_stay_hidden_and_children_die(self):
        script = ("import sys, time; sys.path.insert(0, sys.argv[1]); from bench import sandbox\n"
                  "print(sandbox.probe(('/root', sandbox.REPO)))\n"
                  "print(sandbox.run('setsid sleep 30 & sleep 30', shell=True, timeout=2)[0])")
        mode = os.stat("/var/tmp").st_mode & 0o7777  # an earlier no-namespace run may have closed it: an ordinary
        os.chmod("/var/tmp", 0o1777)                    # host's /var/tmp is open to its users
        self.addCleanup(os.chmod, "/var/tmp", mode)
        with tempfile.TemporaryDirectory(dir="/var/tmp") as repo:  # a copy the ordinary user can import
            os.chmod(repo, 0o755)
            shutil.copytree(Path(__file__).resolve().parents[1] / "bench", Path(repo, "bench"))
            done = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--",
                                   sys.executable, "-I", "-c", script, repo], capture_output=True, text=True,
                                  env={"PATH": os.environ["PATH"], "HOME": "/tmp"}, timeout=60)
        out = done.stdout.split("\n")
        if out[0].startswith("['probe failed"):
            self.skipTest("no unprivileged user namespaces here")
        self.assertEqual(out[:2], ["[]", "timeout"], done.stderr[-2000:])
        left = subprocess.run(["pgrep", "-u", "65534", "-f", "sleep 30"], capture_output=True, text=True).stdout
        self.assertEqual(left, "")  # the PID namespace takes the setsid'd child down with it


    def test_prompt_tag_cannot_confirm_a_guess(self):
        from bench import dashstats, data
        tag = dashstats.flat({"system_prompt": "You are a helpful assistant."})["system_prompt"]
        self.assertNotEqual(tag, "#" + data.digest("You are a helpful assistant.")[:8])
        self.assertEqual(tag, dashstats.flat({"system_prompt": "You are a helpful assistant."})["system_prompt"])


if __name__ == "__main__":
    unittest.main()
