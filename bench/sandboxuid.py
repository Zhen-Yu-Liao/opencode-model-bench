"""The sandbox where namespaces are forbidden (Google Colab refuses unshare even to root).

Each run gets a fresh unprivileged uid, no capabilities, no_new_privs and a seccomp filter that refuses network
sockets; the private folders are closed by their permissions instead of being masked. Afterwards every process
of that uid is killed, which a PID namespace would otherwise do. sandbox.probe() still decides whether it is safe.
Agent episodes need the model over local TCP, which this cannot limit to the model, so they are refused here.
"""
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from functools import lru_cache

NOBODY, WORK_MB = 65534, 512
SHARED = ("/tmp", "/dev/shm", "/var/tmp")  # work folders there are made by root, so runs need no write
OWNERS = {}  # work folder -> the uid its runs use

# Runs first in the child: install the filter, then exec the real command. x86_64 only; any other arch is killed.
SECCOMP = r"""
import ctypes, os, struct, sys
def op(code, k, jt=0, jf=0):
    return struct.pack("HBBI", code, jt, jf, k)
LD, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
ALLOW, EPERM, KILL = 0x7FFF0000, 0x00050001, 0x80000000
prog = b"".join([
    op(LD, 4), op(JEQ, 0xC000003E, 1, 0), op(RET, KILL),           # arch must be x86_64
    op(LD, 0), op(JGE, 0x40000000, 6, 0), op(JEQ, 425, 5, 0),       # x32 calls, io_uring_setup: refused
    op(JEQ, 41, 0, 5), op(LD, 16),                                  # socket(domain, ...); jumps count from the next
    op(JEQ, 2, 2, 0), op(JEQ, 10, 1, 0), op(JEQ, 17, 0, 1),         # AF_INET, AF_INET6, AF_PACKET: refused
    op(RET, EPERM), op(RET, ALLOW)])
class Prog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_char_p)]
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(Prog(len(prog) // 8, prog)), 0, 0):
    sys.exit("the network filter could not be installed (errno %d)" % ctypes.get_errno())  # no filter, no run
os.execvp(sys.argv[1], sys.argv[1:])
"""


@lru_cache(maxsize=1)
def namespaces():
    """True where unshare works (the normal sandbox); forced off by BENCH_SANDBOX=uid for tests."""
    if os.environ.get("BENCH_SANDBOX") == "uid":
        return False
    try:
        return subprocess.run(["unshare", "-n", "--fork", "true"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def active():
    """This sandbox is the one in use: root, but namespaces are refused (without root, user namespaces serve)."""
    return os.geteuid() == 0 and not namespaces()


def fresh_uid():
    return 200000 + secrets.randbelow(1_000_000)  # no account needs to exist for a uid


def prefix(uid, loopback, paths):
    if loopback:
        raise RuntimeError("this runtime forbids network isolation, so agent episodes cannot be limited to the model")
    inside(paths)
    close(paths)
    close(SHARED, 0o002)  # shared scratch: no new files from the sandbox's uids (runs get a private TMPDIR)
    return ["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups", "--bounding-set=-all", "--inh-caps=-all",
            "--no-new-privs", "--", sys.executable, "-I", "-c", SECCOMP]


def inside(paths):
    """Refuse an interpreter under a folder about to be closed: the run could not load it (e.g. /root/.pyenv)."""
    homes = {os.path.realpath(d) for d in (sys.prefix, sys.base_prefix, os.path.dirname(sys.executable))}
    for p in filter(None, map(os.path.realpath, filter(None, paths))):
        if any(h == p or h.startswith(p + os.sep) for h in homes):
            raise RuntimeError(f"Python lives under {p}, which this sandbox closes; run with a system Python")


def close(paths, bits=0o077):
    """Take group and other access off root-owned folders, which a mount namespace would hide otherwise."""
    for p in paths:
        try:
            st = os.stat(p)
            if st.st_uid == 0 and st.st_mode & bits:
                os.chmod(p, st.st_mode & ~bits)
        except OSError:  # missing, or a mount that keeps its own permissions: the probe checks it
            pass


def private_tmp(uid):
    """A temporary folder only this run's uid can use, in place of the shared /tmp."""
    path = tempfile.mkdtemp(prefix="bench-tmp-", dir="/var/tmp" if os.path.isdir("/var/tmp") else None)
    os.chown(path, uid, uid)
    return path


KILL_ALL = "import os, signal\ntry:\n    os.kill(-1, signal.SIGKILL)\nexcept ProcessLookupError:\n    pass"


def sweep(uid):
    """Kill every process the run's uid left behind (kill -1 as that uid spares only the killer itself)."""
    for _ in range(100):  # again until none is left: a process forking during kill(-1) can escape one pass
        kill = [sys.executable, "-I", "-c", KILL_ALL]  # kill(2) itself: kill(1) parses "-1" differently by version
        subprocess.run(["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups", "--", *kill],
                       capture_output=True, timeout=10)
        if not leftovers(uid):  # SIGKILL is not instant: wait until they are gone, so a cgroup can be removed after
            return
        time.sleep(0.05)


def leftovers(uid):
    return [pid for pid in os.listdir("/proc") if pid.isdigit() and owned(pid, uid)]


def owned(pid, uid):
    """A live process of uid; a zombie holds nothing and waits on a parent outside the run to reap it."""
    try:
        if os.stat(f"/proc/{pid}").st_uid != uid:
            return False
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


class workdir:
    """A temporary folder only the sandbox user (and root) can use; a size-limited tmpfs when root."""

    def __enter__(self):
        root = os.geteuid() == 0
        base = "/var/tmp" if os.path.isdir("/var/tmp") else None  # /tmp is replaced inside the sandbox
        self.path, self.mounted = tempfile.mkdtemp(prefix="bench-sandbox-", dir=base), False
        self.uid = fresh_uid() if active() else NOBODY
        OWNERS[self.path] = self.uid  # every run in this folder uses its uid
        if root:
            opts = f"size={WORK_MB}m,mode=700,uid={self.uid},gid={self.uid}"
            self.mounted = subprocess.run(["mount", "-t", "tmpfs", "-o", opts, "tmpfs", self.path],
                                          capture_output=True).returncode == 0
            if not self.mounted:
                os.chown(self.path, self.uid, self.uid)
        os.chmod(self.path, 0o700)
        return self.path

    def __exit__(self, *exc):
        OWNERS.pop(self.path, None)
        if self.mounted:
            subprocess.run(["umount", "-l", self.path], capture_output=True)
        shutil.rmtree(self.path, ignore_errors=True)
