"""LiveCodeBench-style code grading: stdin/stdout programs and LeetCode-style functions."""
import base64
import gzip
import io
import json
import math
import pickle
import re
import zlib
from pathlib import Path

from . import answers, sandbox

VERSION = 2  # bump when grading semantics change, so cached verdicts are recomputed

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
    except (IndexError, ValueError, RecursionError):
        return object()  # never equal to an expected value


def strict_equal(a, b):
    """== without Python's True == 1 and with lists, dicts and floats compared element by element."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(strict_equal(a[k], b[k]) for k in a)
    return type(a) in (int, float) and type(b) in (int, float) and a == b or type(a) is type(b) and a == b


def canon_int(s):
    digits = s.lstrip("-").lstrip("0") or "0"
    return ("-" if s.startswith("-") and digits != "0" else "") + digits


def same_token(u, v):
    if u == v:
        return True
    if re.fullmatch(r"-?\d+", u) and re.fullmatch(r"-?\d+", v):
        return canon_int(u) == canon_int(v)  # exact for integers of any size, without int()'s digit limit
    try:
        x, y = float(u), float(v)
    except ValueError:
        return False
    return math.isfinite(x) and math.isfinite(y) and abs(x - y) <= 1e-6 * max(1.0, abs(y))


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
        if not all(same_token(u, v) for u, v in zip(tx, ty)):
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
        # Every file is written before any untrusted code runs, so the answer cannot plant a symlink
        # that a later write by this (privileged) process would follow.
        (Path(work) / "solution.py").write_text(source, encoding="utf-8")
        (Path(work) / "harness.py").write_text(HARNESS, encoding="utf-8")
        for i, t in enumerate(tests):
            if t["testtype"] == "functional":
                (Path(work) / f"args{i}.txt").write_text(t["input"], encoding="utf-8")
        for i, t in enumerate(tests):
            if t["testtype"] == "functional":
                status, out, _ = sandbox.run(["harness.py", "solution.py", spec["func_name"], f"args{i}.txt"],
                                             timeout=time_limit, cwd=work)
                ok = status == "ok" and strict_equal(last_json(out), json.loads(t["output"]))
            else:
                status, out, _ = sandbox.run(["solution.py"], stdin=t["input"], timeout=time_limit, cwd=work)
                ok = status == "ok" and same_output(out, t["output"])
            if not ok:
                return {"passed": False, "passed_tests": passed, "total": len(tests), "reason": f"test {i}: {status}"}
            passed += 1
    return {"passed": True, "passed_tests": passed, "total": len(tests)}
