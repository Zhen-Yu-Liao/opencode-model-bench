import json
import re

TOKEN_KEYS = ("input", "output", "reasoning", "cache_read", "cache_write", "provider_total")


def metrics(lines):
    answer, errors, steps, seen = [], [], [], set()
    invalid = 0
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            invalid += 1
            continue
        if not isinstance(event, dict):
            invalid += 1
            continue
        part = event.get("part") or {}
        kind = event.get("type")
        if kind == "text" and isinstance(part.get("text"), str):
            answer.append(part["text"])
        elif kind == "error":
            errors.append(str(event.get("error")))
        elif kind == "step_finish" and isinstance(part.get("tokens"), dict):
            pid = part.get("id")
            if not pid or pid not in seen:
                steps.append(part["tokens"])
                if pid:
                    seen.add(pid)
    def field(step, key):
        if key.startswith("cache_"):
            return (step.get("cache") or {}).get(key.removeprefix("cache_"))
        return step.get("total" if key == "provider_total" else key)
    tokens = {}
    for key in TOKEN_KEYS:
        values = [field(step, key) for step in steps]
        tokens[key] = sum(values) if values and all(type(v) is int and v >= 0 for v in values) else None
    if not steps:
        tokens = dict.fromkeys(TOKEN_KEYS)
    return "".join(answer), errors, tokens, invalid


def step_count(lines):
    ids = set()
    unknown = 0
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("type") != "step_finish":
            continue
        pid = (event.get("part") or {}).get("id")
        if pid:
            ids.add(pid)
        else:
            unknown += 1
    return len(ids) + unknown


def status(code, errors, stderr, answer):
    evidence = " ".join(errors) + " " + stderr
    if errors or code != 0:
        if re.search(r"\b429\b|rate.?limit|quota|resource_exhausted", evidence, re.I):
            return "quota"
        if re.search(r"\b401\b|\b403\b|auth_required|unauthorized|invalid api key", evidence, re.I):
            return "auth"
        return "infra_error"
    return "ok" if answer.strip() else "no_text"


def estimated_cost(p, tokens):
    rate = p.get("rates_usd_per_m")
    if p["route"] not in {"native_api", "compatible"} or not rate:
        return None
    fields = {"input", "output", "cache_read", "cache_write"}
    if not fields <= rate.keys() or any(tokens[k] is None for k in fields):
        return None
    output = tokens["output"]
    if rate.get("output_excludes_reasoning"):
        if tokens["reasoning"] is None:
            return None
        output += tokens["reasoning"]
    return (rate["output"] * output + sum(rate[k] * tokens[k] for k in fields - {"output"})) / 1e6
