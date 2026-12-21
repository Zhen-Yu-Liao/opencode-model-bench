"""Ending an episode must not wait on, or blame, a model server that is still streaming."""
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import FakeModel  # noqa: E402
from test_agent import REAL, scripted  # noqa: E402
from test_relay import ask  # noqa: E402

from bench import memcap, ocagent, relay, sandbox  # noqa: E402

RELEASE, HOLD = threading.Event(), threading.Event()


class Slow(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b'data: {"choices": [{"delta": {"content": "hi"}}], "usage": null}\n\n')
        self.wfile.flush()
        RELEASE.wait(30)  # then never sends [DONE]


class Failing(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b'data: {"error": {"message": "server_error", "code": 500}}\n\ndata: [DONE]\n\n')


class OpenAfterDone(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\ndata: [DONE]\n')
        self.wfile.flush()
        HOLD.wait(30)  # the response is complete, but the connection stays open


class RelayCloseTests(unittest.TestCase):
    def test_a_finished_stream_ends_at_its_marker_even_if_the_server_keeps_it_open(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), OpenAfterDone)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with relay.Relay({"id": "m", "base_url": f"http://127.0.0.1:{srv.server_address[1]}/v1", "served_name": "f"},
                             os.path.join(tempfile.mkdtemp(), "s"), 4) as r:
                start = time.perf_counter()
                status, body = ask(r.server_address, "POST", "/v1/chat/completions", b'{"messages": [], "stream": true}')
                took = time.perf_counter() - start
        finally:
            HOLD.set()
            srv.shutdown()
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
        self.assertLess(took, 3)
        self.assertEqual(r.stats["infra"], 0)

    def test_an_error_event_inside_a_finished_stream_is_infra(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Failing)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with relay.Relay({"id": "m", "base_url": f"http://127.0.0.1:{srv.server_address[1]}/v1", "served_name": "f"},
                             os.path.join(tempfile.mkdtemp(), "s"), 10) as r:
                ask(r.server_address, "POST", "/v1/chat/completions", b'{"messages": [], "stream": true}')
        finally:
            srv.shutdown()
        self.assertEqual((r.stats["infra"], r.stats["upstream_errors"]), (1, ["stream error: server_error"]))

    def test_a_refused_request_is_read_before_the_reply(self):
        with relay.Relay({"id": "m", "base_url": "http://127.0.0.1:9/v1", "served_name": "f"},
                         os.path.join(tempfile.mkdtemp(), "s"), 4) as r:  # replying first would reset the sender
            self.assertEqual(ask(r.server_address, "POST", "/v1/files", b"x" * (4 << 20))[0], 404)

    @REAL
    def test_the_result_names_the_memory_cap_in_force(self):
        with memcap.Cap(1) as probe:
            expected = "8192 MiB total" if probe.active else "per process only"
        with FakeModel(scripted(["Nothing to do."])) as fake, sandbox.workdir() as work:
            r = ocagent.run({"id": "m", "base_url": fake.url, "served_name": "fake"}, "Say hi.", work, 120)
        self.assertTrue(r["memory_cap"].startswith(expected), r["memory_cap"])

    def test_exit_cuts_a_hanging_stream_fast_and_counts_first_output(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        r = relay.Relay({"id": "m", "base_url": f"http://127.0.0.1:{srv.server_address[1]}/v1", "served_name": "f"},
                        os.path.join(tempfile.mkdtemp(), "s"), 30)
        client = threading.Thread(target=lambda: ask(r.server_address, "POST", "/v1/chat/completions",
                                                     b'{"messages": [], "stream": true}'), daemon=True)
        try:
            client.start()
            for _ in range(100):
                if r.open:
                    break
                time.sleep(0.05)
            time.sleep(0.3)
            start = time.perf_counter()
            r.__exit__(None, None, None)
            self.assertLess(time.perf_counter() - start, 5)  # closing the response would wait for the stream
        finally:
            RELEASE.set()
            srv.shutdown()
        self.assertIsNotNone(r.stats["first_token_s"])  # "usage": null on the same chunk must not hide the output
        self.assertEqual(r.stats["infra"], 0)  # the episode ended; the model server did nothing wrong


if __name__ == "__main__":
    unittest.main()
