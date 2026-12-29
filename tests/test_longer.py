"""Writing on a cut answer from the exact tokens, against a server whose tokens are single characters."""
import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from bench import data, longer

SAID = "<think>Hm, 17*23 is 391.</think>391<end>"


class Handler(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.end_headers()
        if self.path == "/v1/completions":
            Handler.seen.append(body)
            for text, finish in (("so it is 4.</think>", None), ("Answer: 4<end>", "stop")):
                self.wfile.write(b"data: " + json.dumps({"choices": [{"text": text, "finish_reason": finish}]}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            return
        if self.path == "/tokenize":
            text = body["prompt"] if "prompt" in body else body["messages"][-1]["content"]
            reply = {"tokens": [ord(c) for c in text]}
        elif self.path == "/detokenize":
            reply = {"prompt": "".join(map(chr, body["tokens"]))}
        else:
            reply = {"choices": [{"token_ids": [ord(c) for c in SAID],
                                  "message": {"reasoning": "Hm, 17*23 is 391.", "content": "391"}}]}
        self.wfile.write(json.dumps(reply).encode())


class Longer(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.model = {"id": "m", "served_name": "m", "context": 1000, "base_url": f"http://127.0.0.1:{self.server.server_port}/v1"}

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_goes_on_where_the_answer_was_cut(self):
        mark = longer.marks(self.model)
        self.assertEqual(mark, ("<think>", "</think>", "<end>"))
        q = {"uid": "p/v1/a", "prompt": "2+2?"}
        cut = {"uid": q["uid"], "status": "truncated", "answer": "", "reasoning": "Two and two, ", "prompt_tokens": 4,
               "completion_tokens": 20, "total_s": 1.0}
        with tempfile.TemporaryDirectory() as t, redirect_stdout(io.StringIO()):
            path = Path(t, "attempts/p__v1__a__r0.json")
            data.save(path, cut)
            self.assertTrue(longer.one(self.model, Path(t), q, mark, 500, 30))
            new = data.load(path)
            self.assertEqual(data.load(Path(t, "cut", path.name)), cut)
        self.assertEqual((new["status"], new["answer"], new["method"]), ("ok", "Answer: 4", "continued"))
        self.assertIn("Two and two, so it is 4.", new["reasoning"])
        sent = "".join(map(chr, Handler.seen[-1]["prompt"]))
        self.assertEqual(sent, "2+2?<think>Two and two, ")
        self.assertEqual(Handler.seen[-1]["max_tokens"], 480)

    def test_refuses_when_the_tokens_do_not_match(self):
        cut = {"answer": "", "reasoning": "x", "prompt_tokens": 40, "completion_tokens": 8, "total_s": 1.0}
        with self.assertRaises(ValueError):
            longer.go_on(self.model, {"prompt": "2+2?"}, cut, ("<think>", "</think>", ""), 500, 30)


if __name__ == "__main__":
    unittest.main()
