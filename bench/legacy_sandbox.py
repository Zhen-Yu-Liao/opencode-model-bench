"""Disposable OS namespaces for legacy Python. Never run a candidate on the host."""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryFile

LIMIT = 1_048_576
BOOTSTRAP = """import sys, os, ctypes as C
class Comparison(C.Structure):
    _fields_ = [('arg', C.c_uint), ('op', C.c_int), ('a', C.c_uint64), ('b', C.c_uint64)]
lib = C.CDLL('libseccomp.so.2')
lib.seccomp_init.argtypes = [C.c_uint32]
lib.seccomp_init.restype = C.c_void_p
lib.seccomp_syscall_resolve_name.argtypes = [C.c_char_p]
lib.seccomp_rule_add_array.argtypes = [C.c_void_p, C.c_uint32, C.c_int, C.c_uint, C.POINTER(Comparison)]
lib.seccomp_load.argtypes = lib.seccomp_release.argtypes = [C.c_void_p]
ctx = lib.seccomp_init(0x7fff0000)
if not ctx: raise RuntimeError('seccomp initialization failed')
def deny(name, action=0x00050001, comparison=None):
    syscall = lib.seccomp_syscall_resolve_name(name.encode())
    if syscall < 0 or lib.seccomp_rule_add_array(ctx, action, syscall, int(comparison is not None),
                                                  C.byref(comparison) if comparison else None):
        raise RuntimeError('seccomp rule failed: '+name)
for name in ('socket','socketpair','connect','bind','execve','execveat','fork','vfork','unshare','setns'):
    deny(name)
deny('clone', comparison=Comparison(0,7,0x10000,0))  # deny non-thread clones
deny('clone3',0x00050026)  # ENOSYS lets libc fall back to clone for threads
if lib.seccomp_load(ctx): raise RuntimeError('seccomp load failed')
lib.seccomp_release(ctx)
sys.path.insert(0, '/case')
if os.path.isdir('/bench-deps'):
    sys.path.append('/bench-deps')
code = sys.argv[1]
sys.argv = ['benchmark']
exec(compile(code, '<candidate>', 'exec'), {'__name__':'__main__'})
"""


def runtime():
    found = [shutil.which(x) for x in ("bwrap", "prlimit")]
    if not all(found) or not sys.platform.startswith("linux"):
        raise RuntimeError("Python sandbox unavailable: Linux, bwrap and prlimit are required")
    return found


def command(candidate, code, output_pdf=False, deps=None):
    bwrap, limit = runtime()
    root = Path(candidate).resolve(strict=True)
    output = root / "work"
    if output.is_symlink() or output.resolve().parent != root or not output.is_dir():
        raise ValueError("Missing isolated case output directory")
    cmd = [limit, "--cpu=45:46", "--as=3221225472", "--fsize=8388608",
           "--nofile=96", "--core=0", "--", bwrap, "--unshare-all", "--unshare-user", "--new-session",
           "--disable-userns", "--die-with-parent", "--clearenv",
           "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin",
           "--setenv", "LC_ALL", "C.UTF-8", "--setenv", "OPENBLAS_NUM_THREADS", "1",
           "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind-try", "/usr/lib64", "/usr/lib64",
           "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--ro-bind", str(Path("/usr/bin/python3").resolve(strict=True)), "/usr/bin/python3",
           "--dev", "/dev", "--tmpfs", "/tmp",
           "--ro-bind", str(root), "/case", "--bind", str(output), "/case/work",
           "--chdir", "/case"]
    if deps:
        p = Path(deps).resolve(strict=True)
        if not p.is_dir() or p.is_relative_to(root) or str(p).startswith("/content/drive/"):
            raise ValueError("Dependencies must use a dedicated local read-only path")
        cmd += ["--ro-bind", str(p), "/bench-deps"]
    if output_pdf:
        p = root / "final_report.pdf"
        if p.is_symlink() or not p.is_file():
            raise ValueError("Expected a regular fixed PDF output file")
        cmd += ["--bind", str(p), "/case/final_report.pdf"]
    return cmd + ["--", "/usr/bin/python3", "-I", "-B", "-c", BOOTSTRAP, code]


def invoke(candidate, code, *, timeout=45, output_pdf=False, deps=None):
    if not isinstance(code, str) or len(code.encode("utf-8")) > 60_000:
        raise ValueError("Sandbox input must be bounded Python source text")
    with TemporaryFile() as out, TemporaryFile() as err:
        cmd = command(candidate, code, output_pdf, deps)
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                             env={"PATH": "/usr/bin:/bin"}, start_new_session=True)
        try:
            status = p.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(p.pid, 9)
            except ProcessLookupError:
                pass
            p.wait()
            raise
        out.seek(0)
        err.seek(0)
        return {"exit_code": status, "stdout": out.read(LIMIT).decode(errors="replace"),
                "stderr": err.read(LIMIT).decode(errors="replace")}


def preflight(candidate, deps=None, needs=()):
    """Require actual positive work and denied access on every runtime before the first GPU launch."""
    imports = [m for m in needs if m in ("fitz", "docx", "openpyxl", "reportlab")]
    if len(imports) != len(needs):
        raise ValueError("Unapproved dependency canary")
    marker = "legacy-workspace-probe-only"
    probe_path = Path(candidate) / ".probe-input"
    probe_path.touch(exist_ok=False)
    try:
        probe = invoke(candidate, """
import os, socket, subprocess
assert open('/case/.probe-input').read()== ''
try:
    open('/case/.probe-input','w')
    raise AssertionError('read-only input writable')
except OSError:
    pass
assert not os.path.exists('/content/drive') and not os.path.exists('/proc/1/root')
assert not os.path.exists('/workspace') and not os.path.exists('/home/agent')
try:
    socket.socket()
    raise AssertionError('network egress available')
except OSError:
    pass
try:
    subprocess.run(['/usr/bin/python3','-c','pass'],check=True)
    raise AssertionError('subprocess executable available')
except PermissionError:
    pass
open('/case/work/.probe-output','w').write('write_ok')
""" + "\n".join("import "+m for m in imports) + "\nprint("+repr(marker)+")\n", timeout=15, deps=deps)
        checked = Path(candidate) / "work/.probe-output"
        if (probe["exit_code"] != 0 or probe["stdout"].strip() != marker or not checked.is_file()
                or checked.is_symlink() or checked.read_text() != "write_ok"):
            reason=(probe["stderr"].strip() or "canary did not verify")[:400]
            raise RuntimeError("Python sandbox not verified; no candidate executed. " + reason)
    finally:
        probe_path.unlink(missing_ok=True)
        (Path(candidate)/"work/.probe-output").unlink(missing_ok=True)
