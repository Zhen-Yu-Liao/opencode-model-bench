"""A tiny OpenAI-compatible streaming server for tests: answers come from a prompt->answer table."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeModel:
    def __init__(self, answers, name="fake", fail=False, delay=0.0, drop=False, heartbeat=0.0):
        self.answers, self.name, self.fail, self.delay, self.drop = answers, name, fail, delay, drop
        self.heartbeat = heartbeat  # seconds of SSE comment lines before any data
        self.requests, self.active, self.peak = [], 0, 0
        self.lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                payload = json.dumps({"data": [{"id": fake.name}]}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fake.lock:
                    fake.requests.append(body)
                    fake.active += 1
                    fake.peak = max(fake.peak, fake.active)
                try:
                    if fake.fail:
                        self.send_response(500)
                        self.end_headers()
                        return
                    time.sleep(fake.delay)
                    prompt = body["messages"][-1]["content"]
                    answer = (fake.answers(body["messages"]) if callable(fake.answers)
                              else fake.answers.get(prompt, "I do not know"))
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for _ in range(int(fake.heartbeat / 0.02)):
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        time.sleep(0.02)
                    chunks = [{"choices": [{"delta": {"reasoning_content": "thinking..."}}]},
                              {"choices": [{"delta": {"content": answer}}]},
                              {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                              {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}]
                    for c in chunks[:1] if fake.drop else chunks:  # drop: the connection ends early
                        self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                    if not fake.drop:
                        self.wfile.write(b"data: [DONE]\n\n")
                except BrokenPipeError:  # the client gave up (a timeout test)
                    pass
                finally:
                    with fake.lock:
                        fake.active -= 1

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
