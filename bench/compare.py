"""How a program's output is compared with the expected one (see lcb.py)."""
import json
import math
import re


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
