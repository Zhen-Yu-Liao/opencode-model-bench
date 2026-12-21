"""The relay is the agent's only way out of the sandbox: it must relay chat requests and nothing else."""
import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai import FakeModel  # noqa: E402

from bench import ifbench_rules, ocagent, relay, sandbox, scoring  # noqa: E402


class UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("sandbox", timeout=10)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect(self.path)


def ask(sock, method, path, body=b""):
    c = UnixHTTP(sock)
    c.request(method, path, body, {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, r.read()


def relayed(url, **model):
    tmp = tempfile.mkdtemp()
    return relay.Relay({"id": "m", "base_url": url, "served_name": "fake", **model}, os.path.join(tmp, "s"), 10)


class RelayTests(unittest.TestCase):
    def test_only_chat_completions_are_relayed(self):
        chat = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
        with FakeModel({}) as fake, relayed(fake.url, system_prompt="Be brief.") as r:
            self.assertEqual(ask(r.server_address, "GET", "/v1/models")[0], 404)
            self.assertEqual(ask(r.server_address, "POST", "/v1/files", chat)[0], 404)
            self.assertEqual(ask(r.server_address, "POST", "/v1/chat/completions", b"[1]")[0], 400)
            with unittest.mock.patch.object(relay, "MAX_BODY", 10):
                self.assertEqual(ask(r.server_address, "POST", "/v1/chat/completions", chat)[0], 404)
            status, body = ask(r.server_address, "POST", "/v1/chat/completions", chat)
            self.assertEqual(status, 200)
            self.assertIn(b"[DONE]", body)
            self.assertEqual(len(fake.requests), 1)  # nothing else reached the model server
            self.assertEqual(fake.requests[0]["messages"][0], {"role": "system", "content": "Be brief."})
            self.assertEqual(r.stats["infra"], 0)

    def test_system_prompt_merges_into_opencodes_own(self):
        merged = relay.request_body({"served_name": "m", "system_prompt": "Mine."},
                                    {"messages": [{"role": "system", "content": "Harness."}, {"role": "user", "content": "x"}]})
        self.assertEqual(merged["messages"][0]["content"], "Mine.\n\nHarness.")
        self.assertEqual(len(merged["messages"]), 2)

    def test_dropped_stream_is_an_infra_failure(self):
        chat = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
        with FakeModel({}, drop=True) as fake, relayed(fake.url) as r:
            ask(r.server_address, "POST", "/v1/chat/completions", chat)
            self.assertEqual(r.stats["infra"], 1)
            self.assertIn("incomplete stream", r.stats["upstream_errors"])

    def test_redirects_are_not_followed(self):
        seen = []

        class Elsewhere(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                seen.append(self.headers.get("Authorization"))
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_address[1]}/stolen")
                self.end_headers()
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Elsewhere)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        os.environ["BENCH_TEST_KEY"] = "secret"
        try:
            with relayed(f"http://127.0.0.1:{srv.server_address[1]}/v1", api_key_env="BENCH_TEST_KEY") as r:
                status, _ = ask(r.server_address, "POST", "/v1/chat/completions", b'{"messages": []}')
        finally:
            srv.shutdown()
            os.environ.pop("BENCH_TEST_KEY")
        self.assertEqual((status, seen), (302, ["Bearer secret"]))  # one request, the redirect not followed

    def test_ifbench_failures_unscored_without_checkers(self):
        q = {"grader": {"kind": "ifbench", "ids": [], "kwargs": [], "prompt": "p"}}
        with unittest.mock.patch.object(ifbench_rules, "registry", return_value=None):
            for status in ("ok", "truncated", "timeout"):
                self.assertIsNone(scoring.judge(q, {"status": status, "answer": "x"}))

    def test_opencode_gets_the_context_window_and_a_stale_binary_is_refused(self):
        cfg = ocagent.config({"served_name": "m", "context": 65536, "max_tokens": 8192})
        self.assertEqual(cfg["providers"]["bench"]["models"]["m"]["limit"], {"context": 65536, "output": 8192})
        with tempfile.TemporaryDirectory() as t:
            stale = Path(t, "opencode")
            stale.write_text("#!/bin/sh\necho opencode v1.0.0\n")
            stale.chmod(0o755)
            self.assertFalse(ocagent.version_ok(stale))

    @unittest.skipUnless(sandbox.probe() == [], "sandbox unavailable here")
    def test_heap_is_capped_without_an_address_space_limit(self):
        status, _, err = sandbox.run(["-c", "x = bytearray(3 << 30)"], memory_mb=None, data_mb=1024, timeout=20)
        self.assertEqual(status, "error")
        self.assertIn("MemoryError", err)


if __name__ == "__main__":
    unittest.main()
