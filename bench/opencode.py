import os
import re
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from .data import save
from .events import metrics, status, step_count

VERSION = "2.5.1"
DENY = [{"action": "*", "resource": "*", "effect": "deny"}]


def binary():
    path = shutil.which(os.environ.get("BENCH_OPENCODE", "opencode"))
    if not path:
        raise ValueError("Install @opencode/cli@" + VERSION + " or set BENCH_OPENCODE")
    result = subprocess.run([path, "--version"], capture_output=True, text=True,
                            timeout=15, check=True)
    if result.stdout.strip().split()[-1:] not in ([VERSION], ["v" + VERSION]):
        raise ValueError(f"Expected OpenCode {VERSION}, observed {result.stdout.strip()!r}")
    return path


def endpoint_for(p):
    return os.environ.get(p.get("base_url_env", "")) or p.get("base_url", "")


def config(p):
    settings = {"permissions": DENY, "agents": {"benchmark": {
        "description": "Answer the benchmark prompt using only the supplied text.",
        "mode": "primary", "permissions": DENY}, "title": {"disabled": True}}, "snapshots": False}
    if p["route"] != "compatible":
        return settings
    endpoint = endpoint_for(p)
    url = urlsplit(endpoint)
    if url.username or url.password or url.query or url.fragment or not url.hostname or url.scheme not in (
        {"http", "https"} if url.hostname in {"localhost", "127.0.0.1", "::1"} else {"https"}
    ):
        raise ValueError("Use an HTTPS or loopback HTTP API base URL, without credentials, query or fragment")
    name = p["model"].split("/", 1)[1].split("#", 1)[0]
    provider = {"name": "Benchmark endpoint", "package": "@opencode/ai/providers/openai-compatible",
                "settings": {"baseURL": endpoint}, "models": {name: {"name": name}}}
    if "request_body" in p:
        body = p["request_body"]
        if not isinstance(body, dict) or body.keys() - {"temperature", "top_p", "top_k", "seed",
                                                       "max_tokens", "max_completion_tokens", "reasoning_effort",
                                                       "chat_template_kwargs"}:
            raise ValueError("Unsupported compatible request_body fields")
        provider["body"] = body
    key_env = p.get("api_key_env")
    if key_env:
        if not os.environ.get(key_env):
            raise ValueError(f"Missing {key_env}")
        provider["env"] = [key_env]
    settings["providers"] = {"bench-local": provider}
    return settings


def clean_logs(text, secrets):
    for secret in sorted(set(secrets), key=len, reverse=True):
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return re.sub(r"(?i)(authorization\s*[:=]\s*bearer\s+)[\w.+/=-]+",
                  r"\1[REDACTED]", text)


def run(path, p, prompt, timeout, logs):
    with tempfile.TemporaryDirectory(prefix="model-bench-") as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        save(work / "opencode.json", config(p))
        env = dict(os.environ)
        # Leave auth data in place; isolate user config/cache and disallow task-visible tools.
        env["XDG_CONFIG_HOME"] = str(Path(tmp) / "config")
        env["XDG_CACHE_HOME"] = str(Path(tmp) / "cache")
        env.pop("OPENCODE_CONFIG", None)
        env.pop("OPENCODE_CONFIG_CONTENT", None)
        env.pop("OPENCODE_CONFIG_DIR", None)
        cmd = [path, "run", "--standalone", "--format", "json", "--archived", "--agent", "benchmark",
               "--model", p["model"], "--", prompt]
        if p.get("capture_visible_reasoning"):
            cmd.insert(2, "--thinking")
        if os.name == "nt":
            raise ValueError("Use Linux, Colab, or WSL for benchmark process isolation")
        started = perf_counter()
        with subprocess.Popen(cmd, cwd=work, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
                              errors="replace") as proc:
            try:
                out, err = proc.communicate(timeout=timeout)
                timed_out = False
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                out, err = proc.communicate()
                if isinstance(exc, KeyboardInterrupt):
                    raise
                timed_out = True
        elapsed = round(perf_counter() - started, 4)
        ans, errors, tokens, invalid = metrics(out.splitlines())
        secrets = [v for k, v in env.items() if re.search(r"KEY|SECRET|TOKEN|PASSWORD", k, re.I) and len(v) > 6]
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "events.jsonl").write_text(clean_logs(out, secrets), encoding="utf-8")
        (logs / "stderr.txt").write_text(clean_logs(err, secrets), encoding="utf-8")
        (logs / "prompt.txt").write_text(clean_logs(prompt, secrets), encoding="utf-8")
        (logs / "answer.txt").write_text(clean_logs(ans, secrets), encoding="utf-8")
        return {"answer": clean_logs(ans, secrets), "tokens": tokens,
                "runtime": "timeout" if timed_out else status(proc.returncode, errors, err, ans),
                "invalid_event_lines": invalid, "wall_s": elapsed,
                "exit_code": proc.returncode, "event_steps": step_count(out.splitlines()),
                "usage_source": "opencode_step_finish"}
