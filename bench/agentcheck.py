"""Grade an agent episode: restore the hidden check files over the workspace, then run the check.

The workspace holds whatever the model left (symlinks, FIFOs, folders, a pytest.py or conftest.py), so the
hidden files are written by the sandbox user, and pytest runs isolated and is judged by its JUnit report.
"""
import json
import os
import re
import secrets
import stat
from pathlib import Path
from xml.etree import ElementTree

from . import sandbox


def clip(text, limit=3000):
    return text if len(text) <= limit else text[: limit // 2] + "\n...[output truncated]...\n" + text[-limit // 2:]


WRITER = """
import json, os, shutil, sys
def clear(p, keep_dir):  # whatever the model left there (symlink, FIFO, file, folder) goes
    if os.path.islink(p) or (os.path.lexists(p) and not os.path.isdir(p)):
        os.unlink(p)
    elif os.path.isdir(p) and not keep_dir:
        shutil.rmtree(p)
for rel, text in json.load(sys.stdin).items():
    path = os.path.normpath(rel)
    if path.startswith("..") or os.path.isabs(path):
        raise SystemExit("bad path " + rel)
    parts = path.split(os.sep)
    for i in range(1, len(parts)):
        clear(os.path.join(*parts[:i]), True)
        os.makedirs(os.path.join(*parts[:i]), exist_ok=True)
    clear(path, False)
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
"""
# The workspace may hold a pytest.py, conftest.py or pytest.ini written by the model: run the installed pytest
# in isolated mode with no conftest or config file, and trust only its JUnit report, not the exit code.
PYTEST = re.compile(r"^(python3?) -m pytest\b")


def verdict(path):
    """True only for a JUnit report with at least one test and no failure, error or skip."""
    try:  # non-blocking, and only a regular file: a FIFO or device left by the model must not hang this process
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return False
            root = ElementTree.fromstring(f.read(1 << 20))
        suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
        count = lambda key: sum(int(s.get(key, 0)) for s in suites)
        return count("tests") > 0 and count("failures") + count("errors") + count("skipped") == 0
    except (OSError, ValueError, ElementTree.ParseError):
        return False


def check(work, spec, tree):
    # The workspace now holds whatever the model left (symlinks included), so the hidden files are written
    # by the sandbox user, never by this process.
    status, _, err = sandbox.run(["-c", WRITER], stdin=json.dumps(tree.get("hidden", {})), cwd=work, timeout=30)
    if status != "ok":
        return False, f"could not restore the check files: {err[-500:]}"
    report = f".check-{secrets.token_hex(8)}.xml"
    command, n = PYTEST.subn(rf"\1 -I -m pytest --noconftest -c /dev/null --rootdir=. --junitxml={report}",
                             spec["check"])
    if n == 0:  # only a pytest run leaves a report we can trust; an exit code alone is the model's to fake
        return False, "check command must start with 'python -m pytest'"
    status, out, err = sandbox.run(command, timeout=spec.get("check_timeout", 180), cwd=work, shell=True)
    return status == "ok" and verdict(Path(work, report)), clip(out + err)
