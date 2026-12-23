"""A stand-in for Ollama in tests: its native HTTP API in-process (FakeOllama), or as an `ollama` executable.

As an executable (`python fake_ollama.py --version | serve`) it reads FAKE_OLLAMA_STATE (a folder for its records),
FAKE_OLLAMA_ANSWERS (prompt -> answer JSON), FAKE_OLLAMA_VERSION and FAKE_OLLAMA_VRAM (share of the model on GPU).
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeOllama:
    """mode: ok | length | tool | error | cut | http500 | http404."""

    def __init__(self, answers=None, mode="ok", version="0.40.21", vram=1.0, state=None, port=0):
        self.answers, self.mode, self.version, self.vram, self.state = answers or {}, mode, version, vram, state
        self.chats, self.loads, self.pulled, self.lock = [], [], set(), threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def send(self, code, payload):
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def lines(self, items):
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Connection", "close")
                self.end_headers()
                for item in items:
                    self.wfile.write(json.dumps(item).encode() + b"\n")
                    self.wfile.flush()
                self.close_connection = True

            def do_GET(self):
                if self.path == "/api/version":
                    return self.send(200, {"version": fake.version})
                if self.path == "/api/tags":
                    return self.send(200, {"models": [{"name": n, "digest": "sha256-fake-" + n} for n in fake.pulled]})
                if self.path == "/api/ps":
                    return self.send(200, {"models": [{"name": n, "size": 10_000_000_000,
                                                       "size_vram": int(10_000_000_000 * fake.vram)} for n in fake.pulled]})
                self.send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path == "/api/pull":
                    name = body["model"] if ":" in body["model"] else body["model"] + ":latest"
                    steps = [{"status": "pulling manifest"}]
                    steps += [{"status": f"pulling {d}", "digest": d, "total": 2_000_000_000, "completed": c}
                              for d in ("sha256:a", "sha256:b") for c in (0, 1_000_000_000, 2_000_000_000)]
                    fake.pulled.add(name)
                    return self.lines([*steps, {"status": "verifying sha256 digest"}, {"status": "success"}])
                if self.path == "/api/generate":
                    fake.loads.append(body)
                    return self.send(200, {"done": True, "done_reason": "load"})
                if self.path == "/api/chat":
                    return self.chat(body)
                self.send(404, {"error": "not found"})

            def chat(self, body):
                with fake.lock:
                    fake.chats.append(body)
                if fake.state:
                    with open(os.path.join(fake.state, "chat.jsonl"), "a") as log:
                        log.write(json.dumps(body) + "\n")
                if fake.mode.startswith("http"):
                    return self.send(int(fake.mode[4:]), {"error": "model 'x' not found"})
                if callable(fake.answers):  # a script: str to answer, {"tool": name, "args": {...}} to call a tool
                    answer = fake.answers(body["messages"])
                else:
                    prompt = [m for m in body["messages"] if m["role"] == "user"][-1]["content"]
                    answer = fake.answers.get(prompt, "I do not know")
                msg = lambda **kw: {"model": body["model"], "message": {"role": "assistant", "content": "", **kw}, "done": False}
                items = [msg(thinking="Let me think. "), msg(thinking="Done thinking.")]
                if fake.mode == "tool" or isinstance(answer, dict):
                    call = answer if isinstance(answer, dict) else {"tool": "read", "args": {"path": "a.txt"}}
                    items.append(msg(tool_calls=[{"function": {"name": call["tool"], "arguments": call["args"]}}]))
                else:
                    items += [msg(content=answer[: len(answer) // 2]), msg(content=answer[len(answer) // 2:])]
                if fake.mode == "error":
                    items.append({"error": "CUDA error: out of memory"})
                elif fake.mode != "cut":
                    items.append({"model": body["model"], "message": {"role": "assistant", "content": ""}, "done": True,
                                  "done_reason": "length" if fake.mode == "length" else "stop",
                                  "prompt_eval_count": 12, "eval_count": 34})
                self.lines(items)

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def main(argv):
    version = os.environ.get("FAKE_OLLAMA_VERSION", "0.40.21")
    if argv[:1] == ["--version"]:
        print("Warning: could not connect to a running Ollama instance", file=sys.stderr)
        print(f"Warning: client version is {version}", file=sys.stderr)
        return 0
    if argv[:1] != ["serve"]:
        return 2
    state = os.environ["FAKE_OLLAMA_STATE"]
    with open(os.path.join(state, "env.json"), "w") as out:
        json.dump({k: v for k, v in os.environ.items() if k.startswith("OLLAMA_")}, out)
    answers = json.loads(open(os.environ["FAKE_OLLAMA_ANSWERS"]).read()) if os.environ.get("FAKE_OLLAMA_ANSWERS") else {}
    port = int(os.environ["OLLAMA_HOST"].rsplit(":", 1)[1])
    with FakeOllama(answers, version=version, vram=float(os.environ.get("FAKE_OLLAMA_VRAM", "1")), state=state, port=port):
        while True:
            time.sleep(3600)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
