"""The check process: pytest on the hidden tests in the sandbox after an agent episode, never running model code.

Tests come from a fresh folder, deleted once collected; only then does the solution start, in another process
(rpc.py). Not dumpable, so the model's processes (same uid) cannot trace it; it kills them all before printing a
verdict line with the grader's nonce. Sent as source text, so it imports nothing from the repo.
"""
import contextlib
import ctypes
import importlib.machinery
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import types

try:
    from .rpc import Endpoint, Proxy, RPCError
except ImportError:
    pass

SERVER = """
import os, sys  # noqa: E401
sys.path.insert(0, os.getcwd())
END = Endpoint(int(sys.argv[1]), int(sys.argv[2]), trusted=False)
while True:
    END.serve(END.recv())
"""


class Client:
    def __init__(self, source):
        self.source, self.end, self.ready, self.modules = source, None, False, {}

    def module(self, name):
        if not self.ready:
            raise RPCError("the solution may only be used inside tests")
        if self.end is None:
            (r1, w1), (r2, w2) = os.pipe(), os.pipe()
            self.proc = subprocess.Popen([sys.executable, "-I", "-c", self.source + SERVER, str(r1), str(w2)],
                                         pass_fds=(r1, w2), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
            os.close(r1), os.close(w2)
            self.end = Endpoint(r2, w1, trusted=True)
        if name not in self.modules:
            self.modules[name] = self.end.request("import", None, name)
        return self.modules[name]


class Lazy(Proxy):
    """A name imported from the solution while tests are still being collected; resolved afterwards."""
    __slots__ = ("_rpc_path",)

    def __init__(self, path):
        object.__setattr__(self, "_rpc_path", path)

    def _rpc_resolve(self):
        target = CLIENT.module(self._rpc_path[0])
        for part in self._rpc_path[1:]:
            target = getattr(target, part)
        return target

    def _rpc(self, op, args=(), kw=None, name=None):
        target = self._rpc_resolve()
        if not isinstance(target, Proxy):
            raise RPCError(f"{'.'.join(self._rpc_path)} is not an object of the solution")
        return target._rpc(op, args, kw, name)


class Remote(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Lazy((self.__name__, name)) if not CLIENT.ready else getattr(CLIENT.module(self.__name__), name)


class Finder:
    def __init__(self, names):
        self.names = set(names)

    def find_spec(self, name, path=None, target=None):
        return importlib.machinery.ModuleSpec(name, self) if name in self.names else None

    def create_module(self, spec):
        return Remote(spec.name)

    def exec_module(self, module):
        pass


class Tally:
    def __init__(self):
        self.passed, self.failed, self.skipped, self.collected = 0, 0, 0, 0

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)
        shutil.rmtree(ROOT)  # every test file is read: the solution's processes must not find them (or their inputs)
        CLIENT.ready = True
        for module in {item.module for item in session.items if getattr(item, "module", None)}:
            for key, value in list(vars(module).items()):
                if isinstance(value, Lazy):  # names bound at import; exception classes must be real classes
                    with contextlib.suppress(Exception):  # a solution that fails to import fails each test instead
                        setattr(module, key, value._rpc_resolve())

    def pytest_runtest_logreport(self, report):
        if report.failed or hasattr(report, "wasxfail"):
            self.failed += 1
        elif report.skipped:
            self.skipped += 1
        elif report.when == "call":
            self.passed += 1


def write(root, files):
    for rel, text in files.items():
        path = os.path.join(root, os.path.normpath(rel))
        if not path.startswith(root + os.sep):
            raise SystemExit(f"bad path {rel}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "x", encoding="utf-8") as f:
            f.write(text)


def main():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0: no ptrace, /proc/<pid>/mem or fd access by the same uid
    spec = json.loads(sys.stdin.read())
    solo = os.getpid() == 1 or os.environ.get("BENCH_SANDBOX_OWN_UID") == str(os.getuid())  # PID ns init, or own uid
    sealed = libc.prctl(3, 0, 0, 0, 0) == 0 and solo  # PR_GET_DUMPABLE, and it can reach every other process
    global CLIENT, ROOT
    CLIENT, ROOT = Client(spec["source"]), tempfile.mkdtemp(prefix="check-")
    write(ROOT, spec["files"])
    sys.path[:] = [p for p in sys.path if p and os.path.abspath(p) != os.getcwd()]  # never the workspace
    sys.meta_path.insert(0, Finder(spec["remote"]))
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    import pytest
    tally = Tally()
    code = pytest.main([*[os.path.join(ROOT, t) for t in spec["tests"]], "-q", "-p", "no:cacheprovider", "--noconftest",
                        "-c", os.devnull, "--rootdir", ROOT, "--import-mode=importlib"], plugins=[tally])
    if solo:  # kill every other process of the sandbox, the model's included
        with contextlib.suppress(ProcessLookupError, ChildProcessError):
            os.kill(-1, signal.SIGKILL)
            while True:
                os.wait()
    result = {"code": int(code), "sealed": sealed, **vars(tally)}
    sys.stdout.write(f"\nVERDICT {spec['nonce']} {json.dumps(result)}\n")
    sys.stdout.flush()
    os._exit(0)
