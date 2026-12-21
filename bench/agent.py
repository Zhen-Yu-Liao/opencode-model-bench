"""Bash-only agent harness for workspace tasks (in the spirit of mini-SWE-agent).

Each turn the model sends one ```bash block; it runs in the sandbox inside the task's workspace (no network,
uid nobody, private folders hidden) and the output goes back as the next message. When the model submits, or
runs out of steps, time or context, the hidden check files are written over the workspace and the check runs.
"""
import gzip
import json
import re
import time
from pathlib import Path

from . import direct, sandbox

VERSION = 1
SUBMIT = "SUBMIT_FINAL_ANSWER"
BLOCK = re.compile(r"```(?:bash|sh|shell)\s*\n(.*?)```", re.S)
SYSTEM = f"""You are an autonomous software agent working in a Linux shell, inside the task's working directory.
Rules:
- Every reply contains your reasoning in a few sentences and then exactly one ```bash code block.
- The block runs as a fresh `bash -c` in the working directory; its exit code and output are sent back to you.
- There is no internet access and nothing can be installed. Python 3 with pytest is available.
- Commands time out after {{limit}} seconds. Do not start servers or interactive programs.
- When the task is complete, reply with a block that contains only: echo {SUBMIT}"""


def files_of(spec):
    with gzip.open(Path(spec["files_path"]), "rt", encoding="utf-8") as f:
        return json.load(f)


def write_tree(root, files):
    for rel, text in files.items():
        path = Path(root, rel)
        if not path.resolve().is_relative_to(Path(root).resolve()):
            raise ValueError(f"task file escapes the workspace: {rel}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        path.chmod(0o777 if rel.endswith(".sh") else 0o666)
    for d in [p for p in Path(root).rglob("*") if p.is_dir()]:
        d.chmod(0o777)


def listing(root):
    return "\n".join(sorted(str(p.relative_to(root)) for p in Path(root).rglob("*") if p.is_file()))


def clip(text, limit=6000):
    return text if len(text) <= limit else text[: limit // 2] + "\n...[output truncated]...\n" + text[-limit // 2:]


WRITER = """
import json, os, sys
for rel, text in json.load(sys.stdin).items():
    path = os.path.normpath(rel)
    if path.startswith("..") or os.path.isabs(path):
        raise SystemExit("bad path " + rel)
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.lexists(path) and not os.path.isdir(path):
        os.unlink(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
"""


def check(work, spec, tree):
    # The workspace now holds whatever the model left (symlinks included), so the hidden files are written
    # by the sandbox user, never by this process.
    status, _, err = sandbox.run(["-c", WRITER], stdin=json.dumps(tree.get("hidden", {})), cwd=work, timeout=30)
    if status != "ok":
        return False, f"could not restore the check files: {err[-500:]}"
    status, out, err = sandbox.run(spec["check"], timeout=spec.get("check_timeout", 180), cwd=work, shell=True)
    return status == "ok", clip(out + err, 3000)


BLOCKED = []


def blocked():
    """Probe the sandbox once per process; non-empty means agent tasks must not run here."""
    if not BLOCKED:
        BLOCKED.append(", ".join(sandbox.probe()))
    return BLOCKED[0]


def solve(model, q, timeout, command_limit=60):
    """Run one episode; returns a direct.chat-like result plus steps, transcript and the check verdict."""
    if blocked():
        return {"status": "skipped", "answer": "", "error": f"sandbox can still reach {blocked()}", "total_s": 0}
    spec, start = q["grader"], time.perf_counter()
    tree = files_of(spec)
    steps, transcript, tokens, first, status = 0, [], 0, None, "ok"
    with sandbox.workdir() as work:
        write_tree(work, tree["workspace"])
        intro = f"{q['prompt']}\n\nFiles in the working directory:\n{listing(work) or '(empty)'}"
        messages = [{"role": "system", "content": SYSTEM.replace("{limit}", str(command_limit))},
                    {"role": "user", "content": intro}]
        while steps < spec.get("max_steps", 30):
            left = timeout - (time.perf_counter() - start)
            if left <= 5:
                status = "timeout"
                break
            r = direct.chat(model, messages, min(left, timeout))
            steps += 1
            first = first if first is not None else r["ttft_s"]
            tokens += r.get("completion_tokens") or 0
            if r["status"] in direct.INFRA:
                return {**r, "steps": steps, "transcript": transcript, "total_s": time.perf_counter() - start}
            if r["status"] != "ok":  # truncated, timeout or context exhausted: the episode ends here
                status = r["status"]
                break
            blocks = BLOCK.findall(r["answer"])
            messages.append({"role": "assistant", "content": r["answer"]})
            if len(blocks) != 1:
                messages.append({"role": "user", "content": "Format error: reply with exactly one ```bash block."})
                transcript.append({"step": steps, "command": None, "note": f"{len(blocks)} bash blocks"})
                continue
            command = blocks[0].strip()
            if command == f"echo {SUBMIT}":
                transcript.append({"step": steps, "command": command})
                break
            code, out, err = sandbox.run(command, timeout=command_limit, cwd=work, shell=True)
            shown = clip(out + err)
            transcript.append({"step": steps, "command": command[:2000], "status": code, "output": shown[:1500]})
            note = "timed out" if code == "timeout" else ("exit code 0" if code == "ok" else "non-zero exit code")
            messages.append({"role": "user", "content": f"[{note}]\n{shown or '(no output)'}"})
        passed, check_output = check(work, spec, tree)
    total = time.perf_counter() - start
    return {"status": status, "answer": "", "reasoning": "",
            "ttft_s": first, "total_s": total, "completion_tokens": tokens, "prompt_tokens": None,
            "output_tok_s": None, "steps": steps, "transcript": transcript, "agent_passed": passed,
            "check_output": check_output, "agent_version": VERSION}
