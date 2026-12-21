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
from test_relay import ask  # noqa: E402

from bench import relay  # noqa: E402

RELEASE = threading.Event()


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


class RelayCloseTests(unittest.TestCase):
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
