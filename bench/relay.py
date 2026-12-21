"""Let a sandboxed agent reach the model, and nothing else.

The sandbox has no network. The host serves the model's chat API on a Unix socket (`Relay`); inside the sandbox a
tiny bridge (`BRIDGE`) listens on 127.0.0.1 and forwards to that socket. The relay adds the API key (so it never
enters the sandbox), applies the model JSON's sampling settings, and counts requests, tokens and upstream failures.
"""
import http.client
import json
import os
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler
from urllib.error import HTTPError, URLError
from urllib.request import Request

from . import direct, relaybody
from .bridge import BRIDGE  # noqa: F401  (re-exported for ocagent)
from .relaybody import CHAT, MAX_BODY, OPENER, cut, output, request_body, stream_error


class Relay(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, model, path, timeout):
        self.model, self.timeout, self.lock = model, timeout, threading.Lock()
        self.stats = {"requests": 0, "upstream_errors": [], "infra": 0, "first_token_s": None, "prompt_tokens": 0,
                      "completion_tokens": 0}
        self.open, self.idle = set(), threading.Condition(self.lock)  # upstream responses still streaming
        self.started, self.closing = None, False  # set by the first request, so OpenCode's start-up is not counted
        super().__init__(path, Handler)
        os.chmod(path, 0o666)  # the sandbox user connects to it
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def note(self, **kw):
        with self.lock:
            for k, v in kw.items():
                if k == "upstream_errors":
                    self.stats[k].append(v)
                elif k == "first_request":
                    self.started = self.started or v
                elif k == "first_token_s":
                    self.stats[k] = self.stats[k] if self.stats[k] is not None else v
                else:
                    self.stats[k] += v

    def __exit__(self, *exc):
        """Stop serving, cut any request still streaming, and wait for its handler so nothing outlives the episode."""
        self.shutdown()
        with self.lock:
            self.closing = True  # streams cut from here on are the episode ending, not the model server failing
            for response in list(self.open):
                cut(response)
            self.idle.wait_for(lambda: not self.open, timeout=10)
        self.server_close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def address_string(self):
        return "sandbox"

    timeout = 120  # a client that stops sending its request does not hold a handler forever

    def do_GET(self):
        self.reply(404, b'{"error": "only chat completions are relayed"}')

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        path = self.path.split("/v1", 1)[-1] if "/v1" in self.path else self.path
        if path.split("?")[0] != CHAT or not 0 < size <= MAX_BODY:
            relaybody.drain(self.rfile, size)  # read what was sent, so the client gets this reply and not a reset
            return self.reply(404 if size else 400, b'{"error": "only chat completions are relayed"}')
        try:
            body = json.loads(self.rfile.read(size))
        except ValueError:
            return self.reply(400, b'{"error": "request body is not JSON"}')
        if not isinstance(body, dict):
            return self.reply(400, b'{"error": "request body is not an object"}')
        self.forward(json.dumps(request_body(self.server.model, body)).encode())

    def forward(self, data):
        server, m = self.server, self.server.model
        key = os.environ.get(m.get("api_key_env", ""), "")
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
        server.note(requests=1, first_request=time.perf_counter())
        try:
            response = OPENER.open(Request(direct.endpoint(m) + CHAT, data, headers), timeout=server.timeout)
        except HTTPError as exc:  # 5xx, 408, 429 and auth are the server's fault; a 400 (too long) is the agent's
            server.note(upstream_errors=f"HTTP {exc.code}", infra=int(direct.classify(exc.code) in direct.INFRA))
            return self.reply(exc.code, exc.read(1 << 16))
        except (URLError, OSError, ValueError) as exc:
            server.note(upstream_errors=str(exc)[:200], infra=1)
            return self.reply(502, b'{"error": "model endpoint unreachable"}')
        with server.lock:
            server.open.add(response)
        try:
            self.stream(response)
        finally:
            with server.lock:
                server.open.discard(response)
                server.idle.notify_all()
            response.close()
        self.close_connection = True

    def stream(self, response):
        self.send_response(response.status)
        self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
        self.send_header("Connection", "close")
        self.end_headers()
        done = "event-stream" not in response.headers.get("Content-Type", "")  # only a stream can end early
        try:
            for line in response:
                if line.startswith(b"data:") and b'"usage"' in line:
                    self.count(line)
                if self.server.stats["first_token_s"] is None and output(line):  # a chunk may carry both
                    self.server.note(first_token_s=time.perf_counter() - self.server.started)
                if failed := stream_error(line):  # the server failed mid-stream yet ended it properly
                    self.server.note(upstream_errors=f"stream error: {failed}", infra=1)
                end = line.strip() in (b"data: [DONE]", b"data:[DONE]")
                done = done or end
                try:
                    self.wfile.write(line + (b"\n" if end else b""))  # the blank line closes the last event
                    self.wfile.flush()
                except OSError:  # the agent is gone (its episode ended): not the model server's fault
                    return
                if end:  # finished, even if the server keeps the connection open
                    return
        except (OSError, ValueError, AttributeError, http.client.HTTPException) as exc:  # reading upstream failed
            if not self.server.closing:
                self.server.note(upstream_errors=f"stream cut: {exc}"[:200], infra=1)
            return
        if not done and not self.server.closing:  # the server dropped the stream before its end marker
            self.server.note(upstream_errors="incomplete stream", infra=1)

    def count(self, line):
        usage = relaybody.usage(line)
        self.server.note(prompt_tokens=usage.get("prompt_tokens") or 0, completion_tokens=usage.get("completion_tokens") or 0)

    def reply(self, code, payload):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
