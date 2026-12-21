"""Run one agent task with a pinned OpenCode CLI inside the sandbox.

OpenCode runs as uid nobody with no network, the private folders hidden and the task's workspace as its
working directory; it reaches the model only through relay.py. A run that never reaches the model, or whose
OpenCode cannot start, is a setup failure (left unscored and retried); a run that talked to the model is
judged by the hidden check, however it ended.
"""
import base64
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

from . import events, relay, sandbox, session

VERSION = "2.5.1"
PORT = 18700
ENV = {"OPENCODE_DISABLE_MODELS_FETCH": "1", "OPENCODE_DISABLE_AUTOUPDATE": "1", "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
       "OPENCODE_DISABLE_CLAUDE_CODE": "1", "XDG_CONFIG_HOME": "/tmp/oc/config", "XDG_CACHE_HOME": "/tmp/oc/cache",
       "XDG_DATA_HOME": "/tmp/oc/data", "XDG_STATE_HOME": "/tmp/oc/state", "HOME": "/tmp/oc/home"}
NO_TOOLS = ("question", "webfetch", "websearch")  # nobody can answer a question, and there is no network
PACKAGE = (f"https://registry.npmjs.org/@opencode/cli-linux-x64/-/cli-linux-x64-{VERSION}.tgz",
           "sha512-U0NG5ofVscMnoZoDas9NUfZ+6dDc26Tm1yhBBpcR2LioteLzy4dyKjxYVFTFjS0UinqiKLn0iJfbDzG4XUONjg==")


def install(dest="/opt/opencode"):
    """Download the pinned linux-x64 OpenCode binary from npm, check its hash, and return its path.

    No Node.js is needed. /opt is used because the sandbox hides /root and the home folder."""
    path = Path(dest, "opencode")
    if path.exists():
        return str(path)
    url, integrity = PACKAGE
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp, "pkg.tgz")
        with urlopen(url, timeout=300) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)
        digest = "sha512-" + base64.b64encode(hashlib.sha512(archive.read_bytes()).digest()).decode()
        if digest != integrity:
            raise ValueError(f"OpenCode download does not match its published hash: {digest}")
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, members=[tar.getmember("package/bin/opencode")], filter="data")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(Path(tmp, "package/bin/opencode"), path)
    path.chmod(0o755)
    return str(path)


def binary():
    """Path of the pinned OpenCode binary, or raise ValueError with what to do."""
    path = shutil.which(os.environ.get("BENCH_OPENCODE", "opencode"))
    if not path:
        raise ValueError(f"OpenCode {VERSION} is not installed: run bench.ocagent.install() (the notebook does) "
                         "and set BENCH_OPENCODE to the path it returns")
    path = os.path.realpath(path)  # a symlink under a hidden folder would not resolve inside the sandbox
    out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    if out.split()[-1:] not in ([VERSION], ["v" + VERSION]):
        raise ValueError(f"expected OpenCode {VERSION}, found {out!r}")
    return path


def config(model):
    name = model["served_name"]
    rules = [{"action": "*", "resource": "*", "effect": "allow"}]
    rules += [{"action": t, "resource": "*", "effect": "deny"} for t in NO_TOOLS]
    return {"providers": {"bench": {"name": "bench", "package": "@opencode/ai/providers/openai-compatible",
                                    "settings": {"baseURL": f"http://127.0.0.1:{PORT}/v1"},
                                    "models": {name: {"name": name}}}},
            "snapshots": False, "agents": {"title": {"disabled": True}}, "permissions": rules}


def setup_problem(model):
    """A reason the harness cannot run for this model, or None."""
    if model.get("engine") == "vllm" and not model.get("tool_parser"):
        return "the model JSON needs tool_parser (vLLM tool calling) for agent tasks"
    try:
        binary()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        return str(exc)
    return None


def run(model, prompt, work, timeout):
    """Run OpenCode in `work`; returns a dict with the answer, status, events and relay counters."""
    with tempfile.TemporaryDirectory(prefix="bench-relay-", dir="/var/tmp") as tmp:
        os.chmod(tmp, 0o711)
        sock = str(Path(tmp, "model.sock"))
        with relay.Relay(model, sock, timeout) as live:
            cmd = [str(PORT), sock, binary(), "run", "--standalone", "--format", "json", "--archived", "--auto",
                   "--model", f"bench/{model['served_name']}", "--", prompt]
            env = {**ENV, "OPENCODE_CONFIG_CONTENT": json.dumps(config(model))}
            code, out, err = sandbox.run(["-c", relay.BRIDGE, *cmd], timeout=timeout, memory_mb=None, cwd=work,
                                         env=env, loopback=True)
            stats = dict(live.stats)
    lines = out.splitlines()
    answer, errors, tokens, _ = events.metrics(lines)
    if stats["requests"] == 0:
        status = "setup_error"  # OpenCode never reached the model: nothing the model did is in the workspace
    elif stats["upstream_errors"] and not stats["completion_tokens"]:
        status = "infra_error"
    else:
        status = "timeout" if code == "timeout" else "ok"
    return {"status": status, "answer": answer, "errors": errors[:5], "steps": events.step_count(lines),
            "requests": stats["requests"], "upstream_errors": stats["upstream_errors"][:5],
            "ttft_s": stats["first_token_s"], "prompt_tokens": stats["prompt_tokens"] or tokens.get("input"),
            "completion_tokens": stats["completion_tokens"] or tokens.get("output"),
            "transcript": [e for e in map(session.parse, lines[-200:]) if e],
            "stderr": err[-2000:], "exit": code}
