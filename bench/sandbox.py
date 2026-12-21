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
    return ["unshare", "-nm", "--propagation", "private", "sh", "-c", script, "sandbox", *drop]


def limits(cpu_s, memory_mb):
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.setsid()
    return apply


def run(args, stdin="", timeout=6, memory_mb=2048, cwd=None):
    """Run `python -I args...` in the sandbox. Returns (status, stdout, stderr)."""
    cmd = [*prefix(), sys.executable, "-I", *args]
    env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "HOME": cwd or "/tmp", "LANG": "C.UTF-8"}
    try:
        p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout, env=env,
                           cwd=cwd, preexec_fn=limits(int(timeout) + 1, memory_mb))
    except subprocess.TimeoutExpired:
        return "timeout", "", ""
    if p.returncode != 0:
        return "error", p.stdout[-2000:], p.stderr[-2000:]
    return "ok", p.stdout, p.stderr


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
