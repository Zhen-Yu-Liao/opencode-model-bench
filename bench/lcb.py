"""LiveCodeBench-style code grading: stdin/stdout programs and LeetCode-style functions."""
import base64
import gzip
import io
import json
import pickle
import zlib
from pathlib import Path

from . import answers, sandbox
from .compare import last_json, same_output, strict_equal

VERSION = 4  # bump when grading semantics change, so cached verdicts are recomputed

# LiveCodeBench's own grader puts these imports before every answer (its starter code uses List without importing it).
PREAMBLE = """\
from string import *
from re import *
from datetime import *
from collections import *
from heapq import *
from bisect import *
from copy import *
from math import *
from random import *
from statistics import *
from itertools import *
from functools import *
from operator import *
from io import *
from sys import *
from json import *
from builtins import *
from typing import *
import string
import re
import datetime
import collections
import heapq
import bisect
import copy
import math
import random
import statistics
import itertools
import functools
import operator
import io
import sys
import json
sys.setrecursionlimit(50000)
"""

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


def with_imports(source):
    """The answer with LiveCodeBench's imports in front; a __future__ import must stay first."""
    lines = source.splitlines(keepends=True)
    future = [x for x in lines if x.startswith("from __future__ import")]
    rest = [x for x in lines if not x.startswith("from __future__ import")]
    return "".join(x.rstrip("\n") + "\n" for x in future) + PREAMBLE + "\n" + "".join(rest)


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
        (Path(work) / "solution.py").write_text(with_imports(source), encoding="utf-8")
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
