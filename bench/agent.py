"""Agent tasks: a fresh workspace, a pinned OpenCode run inside the sandbox, then the hidden check.

OpenCode (ocagent.py) works in the task's workspace with its own tools; when it stops (done, out of time or
context), the hidden tests run in a check process its code cannot reach (agentcheck.py).
"""
import base64
import gzip
import json
import os
import queue
import threading
import time
from pathlib import Path

from . import agentcheck, dockerenv, ocagent, sandbox

VERSION = f"opencode-{ocagent.VERSION}"
UIDS = queue.SimpleQueue()  # episodes running at once each hold their own uid, so they cannot touch each other
for slot in range(max(1, int(os.environ.get("BENCH_AGENT_PARALLEL", "1")))):
    UIDS.put(sandbox.NOBODY - slot)
NOTE = ("\n\nYou are working without a human: nobody can answer questions, there is no internet access and "
        "nothing can be installed. Python 3 with pytest is available. Finish the task completely, then stop.")


def files_of(spec):
    with gzip.open(Path(spec["files_path"]), "rt", encoding="utf-8") as f:
        return json.load(f)


def write_tree(root, files):
    for rel, text in files.items():
        path = Path(root, rel)
        if not path.resolve().is_relative_to(Path(root).resolve()):
            raise ValueError(f"task file escapes the workspace: {rel}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(text["base64"]) if isinstance(text, dict) else text.encode("utf-8"))
        path.chmod(0o777 if rel.endswith(".sh") else 0o666)
    for d in [p for p in Path(root).rglob("*") if p.is_dir()]:
        d.chmod(0o777)


def listing(root):
    return "\n".join(sorted(str(p.relative_to(root)) for p in Path(root).rglob("*") if p.is_file()))


def clip(text, limit=6000):
    return text if len(text) <= limit else text[: limit // 2] + "\n...[output truncated]...\n" + text[-limit // 2:]


BLOCKED = []
PROBE_LOCK = threading.Lock()


def blocked():
    """Probe the sandbox once per process; non-empty means agent tasks must not run here."""
    with PROBE_LOCK:  # two first episodes must not both probe
        if not BLOCKED:  # without root the agent would share the caller's uid and could touch its other files
            reach = ", ".join(sandbox.probe()) if os.geteuid() == 0 else ""
            BLOCKED.append(f"sandbox can still reach {reach}" if reach else
                           "agent tasks need root (Colab runs as root)" if os.geteuid() != 0 else
                           "" if not sandbox.sandboxuid.active() else
                           "this runtime forbids network namespaces, so an agent could not be limited to the model")
    return BLOCKED[0]


def solve(model, q, timeout):
    """Run one episode; returns a direct.chat-like result plus steps, transcript and the check verdict."""
    if blocked():
        return {"status": "skipped", "answer": "", "error": blocked(), "total_s": 0,
                "agent_passed": None, "check_output": ""}
    problem = ocagent.setup_problem(model)
    if problem:
        return {"status": "setup_error", "answer": "", "error": problem, "total_s": 0, "agent_version": VERSION,
                "agent_passed": None, "check_output": ""}
    uid = UIDS.get()
    try:
        if q["grader"].get("image"):
            return dockerenv.episode(model, q, timeout, VERSION, files_of, write_tree)
        return episode(model, q, timeout, uid)
    finally:
        UIDS.put(uid)


def episode(model, q, timeout, uid=None):
    spec, start = q["grader"], time.perf_counter()
    tree = files_of(spec)
    with sandbox.workdir(uid) as work:
        write_tree(work, tree["workspace"])
        intro = f"{q['prompt']}\n\nFiles in the working directory:\n{listing(work) or '(empty)'}{NOTE}"
        r = ocagent.run(model, intro, work, timeout)
        passed, check_output = agentcheck.check(work, spec, tree) if r["status"] != "setup_error" else (None, "")
    if r["status"] == "setup_error":  # say why, so the run can be fixed and retried
        r["error"] = (r["errors"] or [r["stderr"][-500:] or "OpenCode exited before calling the model"])[0]
    return {**r, "answer": clip(r["answer"], 4000), "reasoning": "", "total_s": time.perf_counter() - start,
            "output_tok_s": None, "agent_passed": passed, "check_output": check_output, "agent_version": VERSION}
