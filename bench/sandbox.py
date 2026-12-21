"""Run model-written code as an unprivileged, network-less, resource-limited child process.

As root the child also gets its own mount namespace in which the private folders are covered by
empty tmpfs mounts; if that mount is not allowed (some containers), probe() still decides.

Code grading refuses to run unless probe() shows the child cannot read the private folders
(for example a mounted Google Drive), so a careless or hostile answer cannot touch them.
"""
import os
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

NOBODY = 65534
PROTECTED = ("/content/drive", "/root", str(Path.home()))


def prefix(paths=PROTECTED):
    """As root: new network and mount namespaces, private folders hidden under empty tmpfs, then uid nobody."""
    if shutil.which("unshare") is None:
        raise RuntimeError("Code grading needs util-linux unshare for network isolation")
    if os.geteuid() != 0:
        return ["unshare", "-rn", "--"]
    hide = [p for p in dict.fromkeys(paths) if p and p != "/" and not sys.executable.startswith(p.rstrip("/") + "/")]
    mask = " ".join(shlex.quote(p) for p in hide)
    script = f'for d in {mask}; do [ -d "$d" ] && mount -t tmpfs -o size=1m,mode=700 tmpfs "$d" 2>/dev/null; done; exec "$@"'
    drop = ["setpriv", f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups", "--"]
    return ["unshare", "-nm", "--fork", "--pid", "--propagation", "private",
            "sh", "-c", script, "sandbox", *drop]


def limits(cpu_s, memory_mb):
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.setsid()
    return apply


def run(args, stdin="", timeout=6, memory_mb=2048, cwd=None, shell=False):
    """Run `python -I args...` (or `bash -c args` with shell=True) in the sandbox: (status, stdout, stderr)."""
    cmd = [*prefix(), "bash", "-c", args] if shell else [*prefix(), sys.executable, "-I", *args]
    path = ":".join(dict.fromkeys([os.path.dirname(sys.executable), "/usr/local/bin", "/usr/bin", "/bin"]))
    env = {"PATH": path, "PYTHONHASHSEED": "0", "HOME": cwd or "/tmp", "LANG": "C.UTF-8",
           "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         env=env, cwd=cwd, preexec_fn=limits(int(timeout) + 1, memory_mb), errors="replace")
    try:
        out, err = p.communicate(stdin, timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)  # the whole session, including the namespace's init process
        p.communicate()
        return "timeout", "", ""
    if p.returncode != 0:
        return "error", out[-4000:], err[-4000:]
    return "ok", out, err


PROBE = """
import os, socket, sys
bad = []
for path in sys.argv[1:]:
    if os.path.exists(path):
        try:
            os.listdir(path)
            bad.append(path)
        except OSError:
            pass
try:
    socket.create_connection(("1.1.1.1", 53), timeout=2).close()
    bad.append("network")
except OSError:
    pass
print(",".join(bad))
"""


def probe(paths=PROTECTED):
    """Return the list of private paths (or "network") the sandbox can still reach; [] means safe."""
    with workdir() as work:
        script = Path(work) / "probe.py"
        script.write_text(PROBE, encoding="utf-8")
        status, out, err = run([str(script), *[p for p in paths if p]], timeout=10, cwd=work)
    if status != "ok":
        return [f"probe failed: {status} {err.strip()[-200:]}"]
    return [x for x in out.strip().split(",") if x]


class workdir:
    """A temporary directory the unprivileged child can read and write."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="bench-sandbox-")
        os.chmod(self.tmp.name, 0o777)
        return self.tmp.name

    def __exit__(self, *exc):
        self.tmp.cleanup()
