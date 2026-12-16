import json
import math
import re

from . import legacy_logic


def compare(actual, expected):
    if isinstance(expected, (bool, str)) or expected is None:
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, (int, float)):
        return type(actual) in (int, float) and actual == expected
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            compare(a, b) for a, b in zip(actual, expected))
    return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
        compare(actual[k], expected[k]) for k in expected)


def score(spec, response):
    value = response.strip()
    kind = spec["kind"]
    if kind == "legacy_fields":
        return legacy_logic.evaluate(spec, value)["pass"]
    if not value:
        return False
    if kind == "exact":
        return value == spec["value"]
    if kind == "number":
        try:
            return math.isclose(float(value), spec["value"], rel_tol=0, abs_tol=spec.get("atol", 0))
        except ValueError:
            return False
    if kind == "json":
        try:
            return compare(json.loads(value), spec["value"])
        except (ValueError, RecursionError):
            return False
    if kind == "regex":
        return re.fullmatch(spec["value"], value) is not None
    if kind == "ifeval":
        return all(ifeval(name, opts, value) for name, opts in spec["checks"])
    raise ValueError("Unknown grader")


def relation(op, n, target):
    return {"less than": n < target, "at least": n >= target}[op]


def ifeval(name, opts, value):
    if name == "punctuation:no_comma":
        return "," not in value
    if name == "startend:quotation":
        return len(value) > 1 and value.startswith('"') and value.endswith('"')
    if name == "keywords:forbidden_words":
        return all(not re.search(r"\b" + re.escape(word) + r"\b", value, re.I)
                   for word in opts["forbidden_words"])
    if name == "length_constraints:number_words":
        return relation(opts["relation"], len(re.findall(r"\w+", value)), opts["num_words"])
    raise ValueError(f"Unsupported IFEval instruction: {name}")
