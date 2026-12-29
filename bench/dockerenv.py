"""Agent tasks that bring their own machine image (Terminal-Bench): OpenCode works inside a container without network.

The container has no network at all; OpenCode reaches the model only through the relay's Unix socket, as in the
sandbox. The hidden tests are copied in after OpenCode has stopped and run in the same container, because these tasks
are judged by the state of the machine (services, files, repositories) the model leaves behind.

Needs Docker and a relocatable Python with pytest in PYTHON (mounted read-only); extra packages a task's tests
import are taken from EXTRA/<task>, also only after OpenCode has stopped.
"""
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from . import ocagent

PYTHON = os.environ.get("BENCH_TB_PYTHON", "/opt/tbpy")
EXTRA = os.environ.get("BENCH_TB_EXTRA", "/opt/tbextra")
IMAGES = os.environ.get("BENCH_IMAGES")  # folder of `docker save` files: loaded for one task, unloaded after it
PY = f"{PYTHON}/bin/python3.13"
OUTPUT_BYTES = 4 << 20
NOTE = ("\n\nYou are working without a human inside this machine, as root: nobody can answer questions and there is no "
        "internet access, so nothing can be downloaded. Finish the task completely, then stop.")
STOP = ("import os\nfor p in os.listdir('/proc'):\n    if p.isdigit() and int(p) != os.getpid():\n        try:\n"
        "            if b'opencode' in open(f'/proc/{p}/cmdline', 'rb').read(): os.kill(int(p), 9)\n"
        "        except OSError: pass\n")


def docker(*args, timeout=300, **kw):
    return subprocess.run(["docker", *args], capture_output=True, text=True, errors="replace", timeout=timeout, **kw)


class stored_image:
    """Has the image ready inside the block. One kept as a file takes disk space only while its task runs."""

    def __init__(self, name):
        self.name = name
        self.file = Path(IMAGES or "/nonexistent", name.replace("/", "_").replace(":", "_") + ".tar")

    def __enter__(self):
        self.loaded = self.file.is_file() and docker("image", "inspect", self.name).returncode != 0
        if self.loaded:
            r = docker("load", "-i", str(self.file), timeout=900)
            if r.returncode:
                return r.stderr[-500:] or "docker load failed"

    def __exit__(self, *_):
        if self.loaded:
            docker("rmi", self.name)


def launcher(cid, workdir):
    """The part of ocagent.run that starts the bridge and OpenCode, for a container instead of the sandbox."""
    def launch(program, env, timeout):
        flags = [x for k, v in {**env, "HOME": "/root"}.items() for x in ("-e", f"{k}={v}")]
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(["docker", "exec", *flags, "-w", workdir, cid, PY, "-I", *program], stdout=out, stderr=err)
            try:
                code = proc.wait(timeout)
            except subprocess.TimeoutExpired:
                code = "timeout"
            docker("exec", cid, PY, "-I", "-c", STOP)
            proc.kill()
            proc.wait()
            texts = []
            for f in (out, err):
                f.seek(max(0, f.seek(0, 2) - OUTPUT_BYTES))
                texts.append(f.read().decode("utf-8", "replace"))
        return code, *texts
    return launch


def check(cid, task, spec, tree, write_tree):
    with tempfile.TemporaryDirectory() as tmp:
        write_tree(tmp, tree["hidden"])
        docker("exec", cid, "mkdir", "-p", "/logs/verifier", "/tests", "/opt/tbextra")
        docker("cp", f"{tmp}/.", f"{cid}:/tests")
        if Path(EXTRA, task).is_dir():
            docker("cp", f"{EXTRA}/{task}/.", f"{cid}:/opt/tbextra")
    try:
        r = docker("exec", "-e", "PYTHONPATH=/opt/tbextra", cid, PY, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rfE",
                   "/tests/test_outputs.py", timeout=spec.get("check_timeout", 900))
    except subprocess.TimeoutExpired:
        return False, "the hidden tests did not finish in time"
    return r.returncode == 0, (r.stdout + r.stderr)[-3000:]


def episode(model, q, timeout, version, files_of, write_tree):
    with stored_image(q["grader"]["image"]) as problem:
        if problem:
            return {"status": "setup_error", "answer": "", "error": problem, "total_s": 0, "agent_passed": None,
                    "check_output": "", "agent_version": version}
        return with_image(model, q, timeout, version, files_of, write_tree)


def with_image(model, q, timeout, version, files_of, write_tree):
    spec, start = q["grader"], time.perf_counter()
    tree, task = files_of(spec), q["id"].removeprefix("tb-")
    with tempfile.TemporaryDirectory(prefix="bench-relay-", dir="/var/tmp") as sockets:
        binary = ocagent.binary()
        made = docker("run", "-d", "--network", "none", "--memory", "4g", "--cpus", "1", "--ulimit", "fsize=4000000000",
                      "-v", f"{PYTHON}:{PYTHON}:ro",
                      "-v", f"{binary}:{binary}:ro", "-v", f"{sockets}:{sockets}", "--entrypoint", "sleep", spec["image"], str(int(timeout) + 3600),
                      timeout=600)
        cid = made.stdout.strip()
        if made.returncode:
            return {"status": "setup_error", "answer": "", "error": made.stderr[-500:], "total_s": 0, "agent_passed": None,
                    "check_output": "", "agent_version": version}
        try:
            workdir = json.loads(docker("inspect", cid).stdout)[0]["Config"]["WorkingDir"] or "/"
            workdir = spec.get("workdir", workdir)
            if tree.get("workspace"):  # the files the task starts from
                with tempfile.TemporaryDirectory() as tmp:
                    write_tree(tmp, tree["workspace"])
                    docker("cp", f"{tmp}/.", f"{cid}:{workdir}")
            r = ocagent.run(model, q["prompt"] + NOTE, workdir, timeout, launcher(cid, workdir), sockets)
            passed, output = check(cid, task, spec, tree, write_tree) if r["status"] != "setup_error" else (None, "")
        finally:
            docker("rm", "-f", cid)
    if r["status"] == "setup_error":
        r["error"] = (r["errors"] or [r["stderr"][-500:] or "OpenCode exited before calling the model"])[0]
    return {**r, "answer": r["answer"][-4000:], "reasoning": "", "total_s": time.perf_counter() - start, "output_tok_s": None,
            "agent_passed": passed, "check_output": output, "agent_version": version}
