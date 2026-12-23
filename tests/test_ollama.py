"""The Ollama engine: request translation through the gateway, the server's life cycle, and the model JSON."""
import io
import json
import os
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stdout
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).parent))
from fake_ollama import FakeOllama  # noqa: E402
from test_agent import FIX, REAL, scripted, shell  # noqa: E402

from bench import agent, direct, ollama, packs, status  # noqa: E402
from bench.ollamagate import Gateway  # noqa: E402

MODEL = {"id": "q4", "engine": "ollama", "engine_version": "0.40.21", "ollama_model": "qwen4:35b-a3b-q4_K_M",
         "served_name": "qwen4:35b-a3b-q4_K_M", "context": 32768, "max_tokens": 28672, "think": "xhigh",
         "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.0},
         "ollama_options": {"draft_num_predict": 2}}


def fake_bin(folder):
    """A folder holding an `ollama` executable that runs fake_ollama.py."""
    exe = Path(folder, "ollama")
    exe.write_text(f"#!/bin/sh\nexec {sys.executable} {Path(__file__).parent / 'fake_ollama.py'} \"$@\"\n")
    exe.chmod(0o755)
    return str(folder)


class GatewayTests(unittest.TestCase):
    def ask(self, mode, prompt="What is 2+2?", **extra):
        with FakeOllama({"What is 2+2?": "4"}, mode=mode) as fake, Gateway(MODEL, fake.url, 30) as gate:
            result = direct.chat({**MODEL, "base_url": gate.url, **extra}, prompt, 30)
        return result, fake.chats

    def test_the_native_request_carries_think_level_sampling_and_options(self):
        result, chats = self.ask("ok")
        self.assertEqual((result["status"], result["answer"], result["finish_reason"]), ("ok", "4", "stop"))
        self.assertEqual(result["reasoning"], "Let me think. Done thinking.")
        self.assertEqual((result["prompt_tokens"], result["completion_tokens"]), (12, 34))
        sent = chats[0]
        self.assertEqual((sent["model"], sent["think"], sent["stream"]), ("qwen4:35b-a3b-q4_K_M", "xhigh", True))
        self.assertEqual(sent["options"], {"num_ctx": 32768, "draft_num_predict": 2, "temperature": 1.0, "top_p": 0.95,
                                           "top_k": 20, "repeat_penalty": 1.0, "num_predict": 28672})

    def test_length_is_truncated_and_failures_are_infrastructure(self):
        self.assertEqual(self.ask("length")[0]["status"], "truncated")
        cut = self.ask("cut")[0]
        self.assertEqual((cut["status"], cut["error"]), ("infra_error", "incomplete stream"))
        self.assertEqual(self.ask("error")[0]["status"], "infra_error")  # out of memory mid-answer
        self.assertEqual(self.ask("http500")[0]["status"], "infra_error")
        self.assertEqual(self.ask("http404")[0]["status"], "request_error")

    def test_tool_calls_round_trip_in_openai_form(self):
        history = [{"role": "system", "content": [{"type": "text", "text": "You are an agent."}]},
                   {"role": "user", "content": "What is 2+2?"},
                   {"role": "assistant", "content": "", "reasoning_content": "I should read it.",
                    "tool_calls": [{"id": "call_1", "type": "function",
                                    "function": {"name": "read", "arguments": "{\"path\": \"b.txt\"}"}}]},
                   {"role": "tool", "tool_call_id": "call_1", "content": "hello"}]
        body = {"model": "x", "stream": True, "messages": history,
                "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]}
        with FakeOllama(mode="tool") as fake, Gateway(MODEL, fake.url, 30) as gate:
            with urlopen(Request(gate.url + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"}), timeout=30) as response:
                events = [json.loads(line[5:]) for line in response.read().decode().split("\n\n")
                          if line.startswith("data:") and "[DONE]" not in line]
        sent = fake.chats[0]["messages"]
        self.assertEqual(sent[0], {"role": "system", "content": "You are an agent."})
        self.assertEqual(sent[2]["tool_calls"], [{"function": {"name": "read", "arguments": {"path": "b.txt"}}}])
        self.assertEqual(sent[2]["thinking"], "I should read it.")
        self.assertEqual(sent[3], {"role": "tool", "content": "hello", "tool_name": "read"})
        self.assertEqual(fake.chats[0]["tools"], body["tools"])
        calls = [c for e in events for ch in e.get("choices", []) for c in ch["delta"].get("tool_calls", [])]
        self.assertEqual(calls[0]["function"], {"name": "read", "arguments": "{\"path\": \"a.txt\"}"})
        self.assertEqual([ch["finish_reason"] for e in events for ch in e.get("choices", []) if ch["finish_reason"]],
                         ["tool_calls"])

    def test_a_request_without_stream_gets_one_completion(self):
        body = {"model": "x", "messages": [{"role": "user", "content": "What is 2+2?"}]}
        with FakeOllama({"What is 2+2?": "4"}) as fake, Gateway(MODEL, fake.url, 30) as gate:
            with urlopen(Request(gate.url + "/chat/completions", json.dumps(body).encode()), timeout=30) as response:
                reply = json.load(response)
        self.assertEqual(reply["choices"][0]["message"]["content"], "4")
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")


class AgentTests(unittest.TestCase):
    @REAL
    def test_opencode_solves_a_task_through_the_gateway(self):
        qs = packs.questions({"suites": [{"repo": "suites/packs/agentic-core/v2", "categories": ["debugging"]}]})
        script = scripted([shell("ls"), shell(FIX), "Fixed and tested."])
        with FakeOllama(script) as fake, Gateway(MODEL, fake.url, 60) as gate:
            run = agent.solve({**MODEL, "base_url": gate.url}, next(iter(qs.values())), 120)
        self.assertTrue(run["agent_passed"], run.get("check_output", "") + run.get("stderr", ""))
        self.assertEqual((run["status"], run["requests"]), ("ok", 3))
        self.assertTrue(all(c["think"] == "xhigh" and c["tools"] for c in fake.chats))
        replies = [m for m in fake.chats[-1]["messages"] if m["role"] == "tool"]
        self.assertEqual([m["tool_name"] for m in replies], ["shell", "shell"])  # results go back named


class ServerTests(unittest.TestCase):
    def run_serve(self, vram="1"):
        with tempfile.TemporaryDirectory() as t:
            env = {"PATH": fake_bin(t) + os.pathsep + os.environ["PATH"], "FAKE_OLLAMA_STATE": t,
                   "FAKE_OLLAMA_VRAM": vram, "BENCH_PANEL": "1",
                   "FAKE_OLLAMA_ANSWERS": str(Path(t, "a.json")), "OLLAMA_KV_CACHE_TYPE": "f16",
                   "BENCH_OTHER_URL": "https://other.example/v1", "OLLAMA_CONTEXT_LENGTH": "2048",
                   "OLLAMA_GPU_OVERHEAD": "1"}  # the host must not win over this run's own settings
            Path(t, "a.json").write_text(json.dumps({"What is 2+2?": "4"}))
            out = io.StringIO()
            with unittest.mock.patch.dict(os.environ, env), redirect_stdout(out), unittest.mock.patch.object(
                    ollama, "install", lambda *a: None):
                m = {**MODEL, "ollama_env": {"OLLAMA_KV_CACHE_TYPE": "q8_0", "OLLAMA_FLASH_ATTENTION": 1},
                     "base_url_env": "BENCH_OTHER_URL"}
                with ollama.serve(m, 4, Path(t, "engine.log"), port=11577) as live:
                    answer = direct.chat(live, "What is 2+2?", 30)
                    digest = live["ollama_digest"]
                self.assertIsNone(ollama.alive("http://127.0.0.1:11577"))  # the server stopped with the block
            server_env = json.loads(Path(t, "env.json").read_text())
            events = [json.loads(line[len(status.MARK):]) for line in out.getvalue().splitlines()
                      if line.startswith(status.MARK)]
            return answer, digest, server_env, events

    def test_start_pull_load_answer_and_stop(self):
        answer, digest, env, events = self.run_serve()
        self.assertEqual(answer["answer"], "4")
        self.assertEqual(digest, "sha256-fake-qwen4:35b-a3b-q4_K_M")
        self.assertEqual((env["OLLAMA_HOST"], env["OLLAMA_NUM_PARALLEL"]), ("127.0.0.1:11577", "4"))
        self.assertEqual((env["OLLAMA_KV_CACHE_TYPE"], env["OLLAMA_FLASH_ATTENTION"]), ("q8_0", "1"))
        self.assertEqual(env["OLLAMA_KEEP_ALIVE"], "-1")
        self.assertEqual(("OLLAMA_CONTEXT_LENGTH" in env, env["OLLAMA_GPU_OVERHEAD"]), (False, "1"))  # unversioned: dropped
        download = [e for e in events if e["key"] == "q4:download"]
        self.assertEqual((download[-1]["state"], download[-1]["done"], download[-1]["total"]), ("done", 4.0, 4.0))
        engine = [e for e in events if e["key"] == "q4:engine"]
        self.assertEqual(engine[-1]["state"], "done")
        self.assertIn("100% 在 GPU", engine[-1]["note"])

    def test_a_model_partly_on_the_cpu_is_flagged(self):
        engine = [e for e in self.run_serve(vram="0.6")[3] if e["key"] == "q4:engine"]
        self.assertEqual(engine[-1]["state"], "warning")
        self.assertIn("60% 在 GPU", engine[-1]["note"])


if __name__ == "__main__":
    unittest.main()
