"""SkillsBench: work from given files and hand in files, graded by each task's own official test.sh.

The model gets the task's machine without the benchmark's skills (written hints) and without network. What test.sh would
download is already in the image, so at grading time the download commands are replaced by ones that do nothing.
Tests and solution are never visible to the model; the tests are copied in after it has stopped.
"""
import re
from pathlib import Path

from . import agentpack
from .sheet2 import encoded
from .sources import selection

STUB = "#!/bin/sh\nexit 0\n"
CHECK = '''import os, re, shutil, subprocess
def test_reward():
    shutil.rmtree("/verifier", ignore_errors=True)
    shutil.copytree("/tests/verifier", "/verifier")
    shutil.rmtree("/logs/verifier", ignore_errors=True)
    os.makedirs("/logs/verifier")
    for f in os.listdir("/tests/stub"):
        os.chmod("/tests/stub/" + f, 0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(PATH="/tests/stub:" + env["PATH"], HOME="/root", UV_OFFLINE="1")
    r = subprocess.run(["bash", "/verifier/test.sh"], capture_output=True, text=True, errors="replace", env=env, timeout=TIMEOUT)
    said = r.stdout + r.stderr
    for f in os.listdir("/logs/verifier"):  # some tasks write the test output to a file instead
        if f.endswith("stdout.txt"):
            said += open("/logs/verifier/" + f, errors="replace").read()
    text = said[-2000:]
    path = "/logs/verifier/reward.txt"
    assert os.path.exists(path) and re.search("[0-9]+ (passed|failed|error)", text), "NOT GRADED " + text
    got = open(path).read().strip()
    assert float(got) == 1, "REWARD " + got + " " + text
'''


def question(task):
    task = Path(task)
    head, body = (task / "task.md").read_text(encoding="utf-8").split("\n---\n", 1)
    field = lambda k: re.search(rf"^\s*{k}:\s*(.+)$", head, re.M)[1].strip()
    limit = int(max(900, 2 * float(re.search(r"^verifier:.*?timeout_sec:\s*([\d.]+)", head, re.M | re.S)[1])))
    hidden = {f"verifier/{k}": v for k, v in encoded(task / "verifier").items()}
    hidden.update({f"stub/{n}": STUB for n in ("apt-get", "apt", "curl", "wget", "pip", "pip3")})
    hidden["test_outputs.py"] = CHECK.replace("TIMEOUT", str(limit))
    q, blob = agentpack.question(f"skb-{task.name}", field("category"), body.strip(), {}, hidden, ["test_outputs.py"])
    q["grader"].update(image=f"skillsbench:{task.name}", check_timeout=limit + 100)
    return q, blob


def pack(src):
    out, assets = [], {}
    for name in selection("skillsbench"):
        q, blob = question(Path(src) / "skillsbench/tasks" / name)
        out.append(q)
        assets.update(blob)
    return out, assets
