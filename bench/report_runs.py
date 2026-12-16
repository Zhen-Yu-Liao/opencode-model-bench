"""Scope results by run; keep legacy flat v0.2 folders readable."""
from . import names
from .data import digest, load


def group(m):
    return f"{m['run_tag']} · {m['run_id'][:8]}"


def manifests(root):
    items = []
    for f in root.glob("models/*/v*/runs/*/run.json"):
        m = load(f)
        if not m.get("run_tag"):
            model = load(f.parents[2] / "model.json")["settings"]
            m["run_tag"] = names.tag({**model, "id": m["profile"]}, m["version"], m["runtime"])
        items.append((f.parent, m))
    return sorted(items, key=lambda x: x[1]["started_unix"])


def legacy_keys(out):
    recorded = sorted((load(f) for f in (out / "manifests").glob("*") if f.is_file()
                       and not f.name.startswith(".")), key=lambda x: x["created_unix"])
    latest = {(e["profile"], e["task"], e["repeat"]): e["attempt_id"]
              for m in recorded for e in m["expected"]}
    return set(latest.values()) if recorded else {f.stem for f in (out / "attempts").glob("*.json")}


def selected(root, run_ids):
    items = {m["run_id"]: (dest, m) for dest, m in manifests(root) if m["run_id"] in run_ids}
    missing = set(run_ids) - items.keys()
    if missing:
        raise ValueError("Unknown run IDs: " + ", ".join(sorted(missing)))
    return [items[i] for i in dict.fromkeys(run_ids)]


def expected(root, tasks, scope=None):
    prompts = {k: digest(t["prompt"]) for k, t in tasks.items()}
    return (len(legacy_keys(root)) if scope is None else 0) + sum(
        sum(e["task"] in prompts and e.get("prompt_sha256", prompts[e["task"]]) == prompts[e["task"]]
            for e in m["expected"]) for _, m in (manifests(root) if scope is None else scope))


def sources(root, scope=None):
    keys = legacy_keys(root) if scope is None else set()
    for f in sorted((root / "attempts").glob("*.json")):
        if f.stem in keys:
            yield f, {}
    for dest, m in (manifests(root) if scope is None else scope):
        for e in m["expected"]:
            f = dest / "attempts" / (e["attempt_id"] + ".json")
            if f.is_file():
                yield f, {"profile": group(m), "model_id": m["profile"],
                          "model_version": m["version"], "run_id": m["run_id"], "run_tag": m["run_tag"],
                          "hardware_label": m["runtime"]["label"]}


def stage_times(root, rows, scope=None):
    current_labels = {r["profile"] for r in rows}
    result = []
    for dest, m in (manifests(root) if scope is None else scope):
        label = group(m)
        if label not in current_labels and (dest / "attempts").exists():
            continue
        for f in sorted((dest / "segments").glob("*.json")):
            a = load(f)
            result.append({"profile": label, "warmup_wall_s": a.get("warmup_wall_s"),
                           "warmup_status": a.get("warmup_status"),
                           "formal_wall_s": a.get("formal_wall_s"),
                           "managed_start_to_ready_s": a.get("managed_start_to_ready_s")})
    return result


def baseline_label(rows, baseline):
    if any(r["profile"] == baseline for r in rows):
        return baseline
    # Earliest run of this model in the store is the default paired reference.
    return next((r["profile"] for r in rows if r.get("model_id") == baseline), baseline)


def probes(files):
    from statistics import median
    from .phases import nonnegative
    result = []
    for file in files:
        obj = load(file)
        rows = [r for r in obj["rows"] if r["status"] == "ok"]

        def med(key, phase=True, divisor=1):
            values = [nonnegative((r.get("phases") or {}).get(key) if phase else r.get(key)) for r in rows]
            known = [v for v in values if v is not None]
            return median(known) / divisor if known else None

        result.append({"profile": obj["profile"], "transport": obj["transport"], "samples": len(rows),
                       "concurrency": obj["concurrency"], "visible_s": med("first_visible_text_s", False),
                       "ttft_s": med("time_to_first_token_ms", divisor=1000),
                       "queue_s": med("queue_time_ms", divisor=1000),
                       "prefill_tok_s": med("prefill_uncached_tok_s"), "decode_tok_s": med("decode_tok_s")})
    return result
