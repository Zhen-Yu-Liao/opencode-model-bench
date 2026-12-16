import hashlib
import json
import math
import random
import re
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_text(canonical(value) + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def ident(value):
    if not isinstance(value, str) or not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}", value):
        raise ValueError(f"Invalid ID: {value!r}")
    return value


def unique(items):
    ids = [ident(item.get("id")) for item in items]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("IDs must be non-empty and unique")
    return {item["id"]: item for item in items}


def integer(value, key, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} must be an integer from {low} to {high}")
    return value


def experiment(config):
    c = load(config)
    if "models" in c:
        if "profiles" in c or not isinstance(c["models"], dict):
            raise ValueError("Use either a models map or legacy profiles, not both")
        profiles = {}
        for key, path in c["models"].items():
            model = load(Path(config).resolve().parent / path)
            if "id" in model and model["id"] != key:
                raise ValueError("Model file id must match the models map key")
            profiles[ident(key)] = {**model, "id": key}
        if not profiles:
            raise ValueError("Models map is empty")
    else:
        profiles = unique(c["profiles"])
    pack = Path(c.get("suite", "suites/smoke.jsonl"))
    tasks = unique(jsonl(pack if pack.is_absolute() else ROOT / pack))
    for task in tasks.values():
        if not isinstance(task["prompt"], str) or not task["prompt"].strip():
            raise ValueError("Missing task prompt")
        if task["grader"]["kind"] not in {"exact", "number", "json", "regex", "ifeval", "legacy_fields"}:
            raise ValueError("Unsupported grader")
    for p in profiles.values():
        if p["route"] not in {"demo", "compatible", "subscription", "native_api"}:
            raise ValueError("Unknown route")
        if p["route"] != "demo" and ("/" not in p["model"] or p["model"].startswith("-")):
            raise ValueError("Expected provider/model[#variant]")
        if p["route"] == "compatible" and (not p["model"].startswith("bench-local/") or not (p.get("base_url_env") or p.get("base_url"))):
            raise ValueError("Compatible routes use bench-local/model and base_url or base_url_env")
        for name in ("base_url_env", "api_key_env"):
            if name in p and not re.fullmatch("[A-Z_][A-Z0-9_]*", p[name]):
                raise ValueError(f"{name} must name an environment variable")
        rates = p.get("rates_usd_per_m", {})
        if any(not math.isfinite(v) or v < 0 for v in rates.values()):
            raise ValueError("Rates must be finite and nonnegative")
    for p in profiles.values():
        if p["route"] != "compatible" and "request_body" in p:
            raise ValueError("request_body only applies to compatible profiles")
        if not isinstance(p.get("deployment_requested", {}), dict):
            raise ValueError("deployment_requested must be an object")
    c = {**c, "sample_ms": integer(c.get("sample_ms", 500), "sample_ms", 0, 60000),
         "repeats": integer(c.get("repeats", 1), "repeats", 1, 20),
         "timeout_s": integer(c.get("timeout_s", 120), "timeout_s", 1, 3600),
         "max_attempts": integer(c.get("max_attempts", 36), "max_attempts", 1, 100000)}
    if 0 < c["sample_ms"] < 100:
        raise ValueError("sample_ms is zero (off) or at least 100")
    pairs = [(p, t, i) for t in tasks for i in range(c["repeats"]) for p in profiles]
    random.Random(c.get("seed", 42)).shuffle(pairs)
    if len(pairs) > c["max_attempts"]:
        raise ValueError(f"Plan has {len(pairs)} attempts, above max_attempts")
    return c, profiles, tasks, pairs
