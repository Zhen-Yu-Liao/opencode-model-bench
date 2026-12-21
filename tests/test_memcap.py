"""Many processes together must not get past the agent's memory cap."""
import unittest
import unittest.mock
from pathlib import Path

from bench import memcap, sandbox

HOG = ("import os\nfor _ in range(3):\n    if os.fork() == 0:\n        b = bytearray(60 << 20)\n"
       "        for i in range(0, len(b), 4096):\n            b[i] = 1\n        __import__('time').sleep(1)\n        os._exit(0)\n"
       "ok = all(os.waitstatus_to_exitcode(os.wait()[1]) == 0 for _ in range(3))\nprint('all fine' if ok else 'killed')")


class MemcapTests(unittest.TestCase):
    def test_no_cgroup_means_per_process_only(self):
        with unittest.mock.patch.object(memcap, "ROOT", Path("/nonexistent")), memcap.Cap(64) as cap:
            self.assertEqual((cap.active, cap.label()), (False, "per process only"))
            cap.join()  # harmless without a cgroup
        with memcap.Cap(None) as cap:
            self.assertFalse(cap.active)
        with unittest.mock.patch.object(memcap, "own", return_value=None), memcap.Cap(64) as cap:
            self.assertFalse(cap.active)  # this process is in no cgroup the tool can name

    @unittest.skipUnless(sandbox.probe() == [], "sandbox unavailable here")
    def test_total_is_capped_across_processes(self):
        with memcap.Cap(100) as cap:
            if not cap.active:
                self.skipTest("no writable memory cgroup here")
            folder, label = cap.dir, cap.label()
            status, out, err = sandbox.run(["-c", HOG], timeout=20, memory_mb=None, cap=cap)
        self.assertIn("killed", out + err, (status, err))  # 3 x 60 MiB > 100 MiB, though each alone fits
        self.assertTrue(label.startswith("100 MiB total (cgroup v"))
        self.assertFalse(folder.exists())  # removed once the run is over
        status, out, _ = sandbox.run(["-c", HOG], timeout=20, memory_mb=None)
        self.assertEqual((status, out.strip()), ("ok", "all fine"))  # without the cap the same run fits


if __name__ == "__main__":
    unittest.main()
