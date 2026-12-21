"""Let a sandboxed agent reach the model, and nothing else.

The sandbox has no network. The host serves the model's chat API on a Unix socket (`Relay`); inside the
sandbox a tiny bridge (`BRIDGE`) listens on 127.0.0.1 and forwards to that socket. The relay adds the API key
(so it never enters the sandbox), applies the model JSON's sampling settings, and counts requests, tokens and
upstream failures, which tells a broken setup apart from a model that tried and failed.
"""
import json
import os
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import direct

BRIDGE = r"""
import os, socket, subprocess, sys, threading
port, sock, cmd = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
def pump(a, b):
    try:
        while (data := a.recv(65536)):
            b.sendall(data)
    except OSError:
        pass
    finally:
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
def serve(server):
    while True:
        client, _ = server.accept()
        upstream = socket.socket(socket.AF_UNIX)
        upstream.connect(sock)
        for pair in ((client, upstream), (upstream, client)):
            threading.Thread(target=pump, args=pair, daemon=True).start()
server = socket.create_server(("127.0.0.1", port))
threading.Thread(target=serve, args=(server,), daemon=True).start()
sys.exit(subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode)
"""


def request_body(model, body):
    """The agent's request with the model JSON's settings on top: same sampling as the single-turn questions."""
    body = {**body, "model": model["served_name"]}
    body.update(model.get("sampling", {}))
    if model.get("max_tokens"):
        body.pop("max_completion_tokens", None)
        body["max_tokens"] = model["max_tokens"]
    if model.get("chat_template_kwargs"):
        body["chat_template_kwargs"] = model["chat_template_kwargs"]
    return body


class Relay(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, model, path, timeout):
        self.model, self.timeout, self.lock = model, timeout, threading.Lock()
        self.stats = {"requests": 0, "upstream_errors": [], "first_token_s": None, "prompt_tokens": 0,
                      "completion_tokens": 0}
        self.started = time.perf_counter()
        super().__init__(path, Handler)
        os.chmod(path, 0o666)  # the sandbox user connects to it
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def note(self, **kw):
        with self.lock:
            for k, v in kw.items():
                if k == "upstream_errors":
                    self.stats[k].append(v)
                elif k == "first_token_s":
                    self.stats[k] = self.stats[k] if self.stats[k] is not None else v
                else:
                    self.stats[k] += v

    def __exit__(self, *exc):
        self.shutdown()
        self.server_close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def address_string(self):
        return "sandbox"

    def do_GET(self):
        self.forward(None)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            body = json.loads(raw)
        except ValueError:
            body = {}
        self.forward(json.dumps(request_body(self.server.model, body)).encode() if isinstance(body, dict) else raw)

    def forward(self, data):
        m = self.server.model
        key = os.environ.get(m.get("api_key_env", ""), "")
        path = self.path.split("/v1", 1)[-1] if "/v1" in self.path else self.path
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
        if data is not None:
            self.server.note(requests=1)
        try:
            response = urlopen(Request(direct.endpoint(m) + path, data, headers), timeout=self.server.timeout)
        except HTTPError as exc:
            self.server.note(upstream_errors=f"HTTP {exc.code}")
            return self.reply(exc.code, exc.read())
        except (URLError, OSError, ValueError) as exc:
            self.server.note(upstream_errors=str(exc)[:200])
            return self.reply(502, b'{"error": "model endpoint unreachable"}')
        with response:
            self.send_response(response.status)
            self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
            self.send_header("Connection", "close")
            self.end_headers()
            for line in response:
                if line.startswith(b"data:") and b'"usage"' in line:
                    self.count(line)
                elif line.startswith(b"data:") and b'"delta"' in line:
                    self.server.note(first_token_s=time.perf_counter() - self.server.started)
                self.wfile.write(line)
                self.wfile.flush()
        self.close_connection = True

    def count(self, line):
        try:
            usage = json.loads(line[5:]).get("usage") or {}
        except (ValueError, AttributeError):
            return
        self.server.note(prompt_tokens=usage.get("prompt_tokens") or 0,
                         completion_tokens=usage.get("completion_tokens") or 0)

    def reply(self, code, payload):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
