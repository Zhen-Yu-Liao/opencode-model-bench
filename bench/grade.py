import json
import math
import re

from . import answers, bbeh, ifbench_rules, ifeval_rules, legacy_logic, zhgrade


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
    if spec["kind"] == "ifbench":  # checked on the raw response, as IFBench's own evaluation does
        return ifbench_rules.check(spec, response)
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
    if kind == "bbeh":
        return bbeh.check(value, spec["value"])
    if kind == "zh":
        return zhgrade.check(spec, value)
    if kind == "zebra":
        return answers.zebra(value, spec["value"])
    if kind == "choice":
        return answers.choice(value, spec["letters"]) == spec["value"]
    if kind == "math":
        return answers.same_math(answers.final(value), spec["value"])
    if kind == "int":
        return answers.integer(value) == int(spec["value"])
    if kind == "exact_norm":
        got = answers.final(value)
        return answers.normalize_text(got) == answers.normalize_text(spec["value"]) or answers.same_math(
            got, spec["value"])
    raise ValueError("Unknown grader")


def ifeval(name, opts, value):
    if name not in ifeval_rules.RULES:
        raise ValueError(f"Unsupported IFEval instruction: {name}")
    return ifeval_rules.check(name, opts, value)
