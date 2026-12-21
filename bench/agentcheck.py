"""Grade an agent episode with its hidden tests, in a check process the model's code cannot reach.

The workspace holds whatever the model left. The hidden tests never enter it: checkrun.py runs them with
pytest from its own folder in the sandbox, imports the solution only through rpc.py (so the solution runs in
another process and only plain values come back), and prints a verdict line with a nonce that only this
process and the check process know. Code the model wrote can fail the check, but cannot report a pass.
"""
import json
import re
import secrets
from pathlib import Path

from . import sandbox

HERE = Path(__file__).parent
MODULE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def clip(text, limit=3000):
    return text if len(text) <= limit else text[: limit // 2] + "\n...[output truncated]...\n" + text[-limit // 2:]


def source(*names):
    return "\n".join((HERE / f"{name}.py").read_text(encoding="utf-8") for name in names)


def validate(tests, remote, hidden):
    """Raise ValueError unless every test file is hidden and every remote name is a plain module name."""
    if not tests or any(t not in hidden or not t.endswith(".py") for t in tests):
        raise ValueError("tests must name .py files among the hidden files")
    if any(not MODULE.fullmatch(m) for m in remote):
        raise ValueError("remote modules must be plain module names")


def verdict(out, nonce):
    """The check process's own report, or None: only a line with the nonce counts, and only one."""
    lines = [line for line in out.splitlines() if line.startswith(f"VERDICT {nonce} ")]
    try:
        result = json.loads(lines[0].split(" ", 2)[2]) if len(lines) == 1 else None
    except ValueError:
        return None
    return result if isinstance(result, dict) else None


def passed(result):
    return bool(result) and result.get("sealed") is True and result.get("code") == 0 and result.get("failed") == 0 \
        and result.get("skipped") == 0 and 0 < result.get("collected", 0) == result.get("passed")


def check(work, spec, tree):
    tests, remote, hidden = spec.get("checks"), spec.get("remote", []), tree.get("hidden", {})
    if not tests:
        return False, "this pack was built for the old pytest check; rebuild it with python -m bench.agentpack"
    validate(tests, remote, hidden)
    nonce = secrets.token_hex(16)
    job = {"nonce": nonce, "files": hidden, "tests": tests, "remote": remote, "source": source("rpc", "rpcproxy")}
    program = source("rpc", "rpcproxy", "checkrun") + "\nmain()\n"
    status, out, err = sandbox.run(["-c", program], stdin=json.dumps(job), cwd=work,
                                   timeout=spec.get("check_timeout", 180))
    result = verdict(out, nonce)
    shown = "\n".join(line for line in (out + err).splitlines() if nonce not in line)
    return status == "ok" and passed(result), clip(shown)
