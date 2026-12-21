"""Review fixes: streams end at [DONE], fallback locks hand over safely, packs publish safely, local models."""
import os
import socket
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path

from concurrent.futures import wait as real_wait

from bench import data, direct, evalrun, modelcfg, packs, storelock

ROWS = [{"id": f"q{i}", "prompt": f"p{i}", "grader": {"kind": "exact", "answer": "a"}} for i in range(3)]


def lingering_server():
    """Send a complete answer and [DONE], then keep the connection open."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def serve():
        conn, _ = srv.accept()
        conn.recv(65536)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
                     b'data: {"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}]}\n\n'
                     b"data: [DONE]\n\n")
        time.sleep(8)
        conn.close()
        srv.close()
    threading.Thread(target=serve, daemon=True).start()
    return f"http://127.0.0.1:{srv.getsockname()[1]}/v1"


class ReviewSix(unittest.TestCase):
    def test_done_marker_ends_the_request(self):
        start = time.perf_counter()
        r = direct.chat({"id": "m", "base_url": lingering_server(), "served_name": "x"}, "hi", 5)
        self.assertEqual((r["status"], r["answer"]), ("ok", "42"))
        self.assertLess(time.perf_counter() - start, 3)

    def test_fallback_lock_takeover_is_exclusive(self):
        nosys = OSError(38, "no flock here")
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch.object(storelock.fcntl, "flock", side_effect=nosys):
            owner = Path(t, "results", ".writer.owner")
            owner.parent.mkdir(parents=True)
            owner.write_text(f"{socket.gethostname()} 999999999")
            owner.with_suffix(".takeover").write_text("")  # another run is taking over right now
            with self.assertRaisesRegex(ValueError, "another run"), storelock.lock(t):
                pass
            self.assertTrue(owner.exists())  # left alone
            owner.with_suffix(".takeover").unlink()
            owner.write_text(f"{socket.gethostname()} {os.getpid()}")  # a live owner
            with self.assertRaisesRegex(ValueError, "another run"), storelock.lock(t):
                pass
            self.assertFalse(owner.with_suffix(".takeover").exists())

    def test_a_failed_publish_restores_the_old_questions(self):
        with tempfile.TemporaryDirectory() as t:
            folder = packs.write_pack(Path(t, "p"), "p", "v1", ROWS)
            real = os.replace

            def flaky(src, dst):
                if str(dst).endswith("pack.json"):
                    raise OSError("disk full")
                return real(src, dst)
            with unittest.mock.patch.object(packs.os, "replace", flaky), self.assertRaises(OSError):
                packs.write_pack(folder, "p", "v1", ROWS[:1])
            self.assertEqual(len(packs.load_pack(folder)[1]), 3)

    def test_a_local_checkpoint_reads_its_own_generation_config(self):
        with tempfile.TemporaryDirectory() as t:
            data.save(Path(t, "generation_config.json"), {"temperature": 0.3})
            data.save(Path(t, "m.json"), {"hf_repo": t, "gpu_label": "g"})
            with unittest.mock.patch.object(modelcfg, "hub", side_effect=OSError("offline")):
                m = modelcfg.load("m", Path(t, "m.json"))
        self.assertEqual(m["sampling"], {"temperature": 0.3})
        self.assertNotIn("revision", m)

    def test_a_success_in_the_batch_keeps_the_run_going(self):
        statuses = iter(["ok"] + ["infra_error"] * 3 + ["ok"] * 4)

        def wait_all(running, return_when):
            real_wait(running)
            return set(running), set()
        qs = {f"u{i}": {"prompt": "x", "uid": f"u{i}", "benchmark": "b", "prompt_sha256": "h", "grader": {"kind": "exact"}}
              for i in range(8)}
        with tempfile.TemporaryDirectory() as t, \
                unittest.mock.patch.object(evalrun.direct, "chat", lambda *_: {"status": next(statuses), "answer": ""}), \
                unittest.mock.patch.object(evalrun, "wait", wait_all):
            ok = evalrun.ask_all(Path(t), {"id": "m"}, qs, [(u, 0) for u in qs], {"timeout_s": 5}, 4, {}, "quality")
            self.assertTrue(ok)  # 3 failures and a success in one batch, then all fine
            self.assertEqual(len(list(Path(t, "attempts").glob("*.json"))), 8)


if __name__ == "__main__":
    unittest.main()
