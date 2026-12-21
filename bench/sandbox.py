"""Run model-written code as an unprivileged, network-less, resource-limited child process.

The child gets its own network, mount and PID namespaces (a user namespace too without root): the private
folders are covered by empty tmpfs mounts and /tmp and /dev/shm by small private ones; as root the work
folder is itself a size-limited tmpfs and the child runs as uid nobody.
If a mount is not allowed (some containers), probe() still decides whether anything private is reachable.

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
REPO = str(Path(__file__).resolve().parents[1])  # task sources and hidden checks; without root also the grader itself
PROTECTED = ("/content/drive", "/root", str(Path.home()), REPO)
SCRATCH_MB, WORK_MB, OUTPUT_BYTES = 256, 512, 1 << 20
SCRATCH = ("/tmp", "/dev/shm")  # replaced by fresh empty tmpfs inside, so a home there hides nothing


# Bring up the loopback device of the new network namespace (it starts down), for a local model bridge.
LOOPBACK = ("import fcntl, socket, struct; s = socket.socket(); f = struct.unpack('16sH14s', fcntl.ioctl(s, 0x8913, "
            "struct.pack('16sH14s', b'lo', 0, b'')))[1]; fcntl.ioctl(s, 0x8914, struct.pack('16sH14s', b'lo', f | 1, b''))")


def prefix(paths=PROTECTED, loopback=False):
    """New network, mount and PID namespaces with the private folders hidden under empty tmpfs; as root the
    child then becomes uid nobody, without root it stays the caller inside an unprivileged user namespace, with no capabilities."""
    if shutil.which("unshare") is None:
        raise RuntimeError("Code grading needs util-linux unshare for network isolation")
    up = f"{shlex.quote(sys.executable)} -I -c {shlex.quote(LOOPBACK)} || exit 97; " if loopback else ""  # no bridge without lo
    hide = [p for p in dict.fromkeys(paths) if p and p != "/" and not sys.executable.startswith(p.rstrip("/") + "/")]
    mask = " ".join(shlex.quote(p) for p in hide)
    script = (up + f'for d in {mask}; do [ -d "$d" ] && mount -t tmpfs -o size=1m,mode=000 tmpfs "$d" 2>/dev/null; done; '
              f'for d in {" ".join(SCRATCH)}; do [ -d "$d" ] && mount -t tmpfs -o size={SCRATCH_MB}m,mode=1777 tmpfs "$d" '
              '2>/dev/null; done; exec "$@"')
    if os.geteuid() != 0:  # a user namespace masks too; dropping every capability makes the mode-000 masks bite
        caps = ["setpriv", "--bounding-set=-all", "--inh-caps=-all", "--no-new-privs", "--"]
        return ["unshare", "-rnm", "--fork", "--pid", "--propagation", "private",
                "sh", "-c", script, "sandbox", *caps]
    drop = ["setpriv", f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups", "--"]
    return ["unshare", "-nm", "--fork", "--pid", "--propagation", "private",
            "sh", "-c", script, "sandbox", *drop]


def limits(cpu_s, memory_mb, data_mb=None, cap=None):
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        if memory_mb:  # None for runtimes that reserve large virtual address space (the OpenCode binary)
            resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
        if data_mb:  # caps heap per process but not PROT_NONE reservations, so OpenCode still starts
            resource.setrlimit(resource.RLIMIT_DATA, (data_mb << 20, data_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if os.geteuid() == 0:  # the child becomes uid nobody, so this caps a fork bomb without touching the caller
            resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))
        if cap is not None:  # a total memory cap for the whole tree, before any namespace is made
            cap.join()
        os.setsid()
    return apply


def run(args, stdin="", timeout=6, memory_mb=2048, cwd=None, shell=False, env=None, loopback=False, data_mb=None, cap=None, hide=PROTECTED):
    """Run `python -I args...` (or `bash -c args` with shell=True) in the sandbox: (status, stdout, stderr)."""
    base = prefix(hide, loopback=loopback)
    cmd = [*base, "bash", "-c", args] if shell else [*base, sys.executable, "-I", *args]
    path = ":".join(dict.fromkeys([os.path.dirname(sys.executable), "/usr/local/bin", "/usr/bin", "/bin"]))
    env = {"PATH": path, "PYTHONHASHSEED": "0", "HOME": cwd or "/tmp", "LANG": "C.UTF-8",
           "PYTHONDONTWRITEBYTECODE": "1", **(env or {})}
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:  # bounded by RLIMIT_FSIZE
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out, stderr=err, env=env, cwd=cwd,  # nosemgrep
                             preexec_fn=limits(int(timeout) + 1, memory_mb, data_mb, cap))
        try:
            p.communicate(stdin.encode(), timeout=timeout)
        except subprocess.TimeoutExpired:
            try:  # limits() made the child a session leader, so this is the whole session
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:  # it ended on its own in the meantime
                pass
            p.communicate()
            return "timeout", tail(out), tail(err)
        status = "ok" if p.returncode == 0 else "error"
        if status == "ok" and out.seek(0, os.SEEK_END) > OUTPUT_BYTES:
            status = "output_limit"  # only the tail is kept, so the output cannot be graded as complete
        return status, tail(out), tail(err)


def tail(f, limit=OUTPUT_BYTES):
    """Last `limit` bytes of a captured stream, decoded leniently."""
    size = f.seek(0, os.SEEK_END)
    f.seek(max(0, size - limit))
    return f.read().decode("utf-8", "replace")


PROBE = """
import os, socket, sys
bad = []
for path in sys.argv[1:]:
    if os.path.exists(path) and (os.access(path, os.R_OK) or os.access(path, os.X_OK)):
        bad.append(path)  # listing or traversing would let code open files it can name
try:
    socket.create_connection(("1.1.1.1", 53), timeout=2).close()
    bad.append("network")
except OSError:
    pass
print(",".join(bad))
"""


def probe(paths=PROTECTED):
    """Return the list of private paths (or "network") the sandbox can still reach; [] means safe."""
    try:  # no unshare or mount, or no temp folder: report it, never abort the report
        with workdir() as work:
            script = Path(work) / "probe.py"
            script.write_text(PROBE, encoding="utf-8")
            status, out, err = run([str(script), *[p for p in paths if p and p not in SCRATCH]], timeout=10, cwd=work)
    except (RuntimeError, OSError) as exc:
        return [f"probe failed: {exc}"]
    if status != "ok":
        return [f"probe failed: {status} {err.strip()[-200:]}"]
    return [x for x in out.strip().split(",") if x]


class workdir:
    """A temporary folder only the sandbox user (and root) can use; a size-limited tmpfs when root."""

    def __enter__(self):
        root = os.geteuid() == 0
        base = "/var/tmp" if os.path.isdir("/var/tmp") else None  # /tmp is replaced inside the sandbox
        self.path, self.mounted = tempfile.mkdtemp(prefix="bench-sandbox-", dir=base), False
        if root:
            opts = f"size={WORK_MB}m,mode=700,uid={NOBODY},gid={NOBODY}"
            self.mounted = subprocess.run(["mount", "-t", "tmpfs", "-o", opts, "tmpfs", self.path],
                                          capture_output=True).returncode == 0
            if not self.mounted:
                os.chown(self.path, NOBODY, NOBODY)
        os.chmod(self.path, 0o700)
        return self.path

    def __exit__(self, *exc):
        if self.mounted:
            subprocess.run(["umount", "-l", self.path], capture_output=True)
        shutil.rmtree(self.path, ignore_errors=True)
