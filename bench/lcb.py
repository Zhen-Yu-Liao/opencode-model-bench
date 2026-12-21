"""LiveCodeBench-style code grading: stdin/stdout programs and LeetCode-style functions."""
import base64
import gzip
import io
import json
import pickle
import zlib
from pathlib import Path

from . import answers, sandbox

VERSION = 1  # bump when grading semantics change, so cached verdicts are recomputed

HARNESS = """
import json, sys
source, func, argfile = sys.argv[1], sys.argv[2], sys.argv[3]
scope = {"__name__": "solution"}
exec(compile(open(source).read(), "solution.py", "exec"), scope)
args = [json.loads(line) for line in open(argfile).read().splitlines() if line.strip()]
target = scope["Solution"]() if "Solution" in scope else None
fn = getattr(target, func) if target is not None else scope[func]
print(json.dumps(fn(*args)))
"""


class StrOnly(pickle.Unpickler):
    def find_class(self, module, name):  # the dataset stores a pickled str; refuse anything else
        raise pickle.UnpicklingError(f"refusing {module}.{name}")


def private_tests(blob):
    """LiveCodeBench lite stores private tests as base64(zlib(pickle(json string)))."""
    try:
        raw = json.loads(blob)
    except ValueError:
        raw = StrOnly(io.BytesIO(zlib.decompress(base64.b64decode(blob.encode())))).load()
        raw = json.loads(raw)
    return raw


def last_json(out):
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return object()  # never equal to an expected value


def same_output(got, expected):
    a = [line.strip() for line in got.strip().splitlines()]
    b = [line.strip() for line in expected.strip().splitlines()]
    if a == b:
        return True
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        tx, ty = x.split(), y.split()
        if len(tx) != len(ty):
            return False
        for u, v in zip(tx, ty):
            if u != v:
                try:
                    if abs(float(u) - float(v)) > 1e-6 * max(1.0, abs(float(v))):
                        return False
                except ValueError:
                    return False
    return True


def grade(spec, response, time_limit=6):
    """Return {"passed": bool, "passed_tests": k, "total": n} for one answer."""
    source = answers.code(response)
    if not source:
        return {"passed": False, "passed_tests": 0, "total": 0, "reason": "no code block"}
    with gzip.open(Path(spec["tests_path"]), "rt", encoding="utf-8") as f:
        tests = json.load(f)
    passed = 0
    with sandbox.workdir() as work:
        (Path(work) / "solution.py").write_text(source, encoding="utf-8")
        (Path(work) / "harness.py").write_text(HARNESS, encoding="utf-8")
        for i, t in enumerate(tests):
            if t["testtype"] == "functional":
                args = Path(work) / f"args{i}.txt"
                args.write_text(t["input"], encoding="utf-8")
                status, out, _ = sandbox.run(["harness.py", "solution.py", spec["func_name"], args.name],
                                             timeout=time_limit, cwd=work)
                ok = status == "ok" and last_json(out) == json.loads(t["output"])
            else:
                status, out, _ = sandbox.run(["solution.py"], stdin=t["input"], timeout=time_limit, cwd=work)
                ok = status == "ok" and same_output(out, t["output"])
            if not ok:
                return {"passed": False, "passed_tests": passed, "total": len(tests), "reason": f"test {i}: {status}"}
            passed += 1
    return {"passed": True, "passed_tests": passed, "total": len(tests)}
