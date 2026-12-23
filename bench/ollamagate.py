"""OpenAI-style /v1/chat/completions in front of Ollama's native /api/chat.

Ollama's own /v1 endpoint drops think levels, top_k and the Ollama options, so this gateway (like LiteLLM's
ollama_chat route) translates each request to the native API and streams the answer back as OpenAI events, with
reasoning in reasoning_content, tool calls, a finish reason and token usage. The single-turn runner and the OpenCode
relay both speak OpenAI to it unchanged. It listens on loopback only.
"""
import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .ollamaapi import collect, events, native


class Gateway(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, model, upstream, timeout):
        self.model, self.upstream, self.timeout = model, upstream.rstrip("/"), timeout
        super().__init__(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server_address[1]}/v1"
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def __exit__(self, *exc):
        self.shutdown()
        self.server_close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            return self.reply(200, {"object": "list", "data": [{"id": self.server.model["served_name"], "object": "model"}]})
        self.reply(404, {"error": {"message": "not found"}})

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(size)) if size else None
        except ValueError:
            body = None
        if not self.path.split("?")[0].endswith("/chat/completions") or not isinstance(body, dict):
            return self.reply(400, {"error": {"message": "send a chat completion request as JSON"}})
        req = Request(self.server.upstream + "/api/chat", json.dumps(native(self.server.model, body)).encode(),
                      {"Content-Type": "application/json"})
        try:
            response = urlopen(req, timeout=self.server.timeout)
        except HTTPError as exc:
            return self.reply(exc.code, {"error": {"message": exc.read(2000).decode("utf-8", "replace")}})
        except (URLError, OSError) as exc:
            return self.reply(502, {"error": {"message": f"Ollama unreachable: {exc}"}})
        with response:
            chunks = events((json.loads(raw) for raw in response if raw.strip()), self.server.model["served_name"])
            if not body.get("stream"):
                try:
                    return self.reply(200, collect(chunks))
                except (OSError, ValueError, http.client.HTTPException) as exc:
                    return self.reply(502, {"error": {"message": f"Ollama stream broke: {exc}"}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            finished = False
            try:
                for chunk in chunks:
                    finished = finished or "usage" in chunk
                    self.wfile.write(b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                if finished:  # no end marker for a cut stream, so the client counts it as incomplete
                    self.wfile.write(b"data: [DONE]\n\n")
            except (OSError, ValueError, http.client.HTTPException):  # the client left, or Ollama's stream broke
                pass
        self.close_connection = True

    def reply(self, code, payload):
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True
