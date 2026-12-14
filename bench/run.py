import os
import time
from pathlib import Path

from . import data, hardware, observed, opencode
from .events import estimated_cost, TOKEN_KEYS

CODE = data.digest([(p.name, p.read_text(encoding="utf-8"))
                    for p in sorted(Path(__file__).parent.glob("*.py"))
                    if p.name in {"data.py", "events.py", "hardware.py", "observed.py", "opencode.py", "run.py"}])


def profile_fingerprint(c, p, prompt):
    public = {k: v for k, v in p.items() if k != "rates_usd_per_m"}
    endpoint = opencode.endpoint_for(p) if p["route"] == "compatible" else ""
    return data.digest([CODE, opencode.VERSION, c["timeout_s"], c.get("sample_ms", 500), public, data.digest(endpoint), prompt])


def identity(plan, p, t, repeat):
    c, profiles, tasks, _ = plan
    return data.digest([p, t, repeat, profile_fingerprint(c, profiles[p], tasks[t]["prompt"])])


def index_jobs(plan, output, selected):
    c, profiles, tasks, pairs = plan
    rows = []
    for p, t, r in pairs:
        if selected and p != selected:
            continue
        rows.append((p, t, r, identity(plan, p, t, r)))
    data.save(output / "manifests" / data.digest(rows), {
        "expected": [{"profile": p, "task": t, "repeat": r, "attempt_id": key} for p, t, r, key in rows],
        "profiles": {p: profiles[p] for p, *_ in rows}, "engine_version": opencode.VERSION,
        "runner_sha256": CODE, "sample_ms": c["sample_ms"],
        "created_unix": time.time()})
    return rows


def run_plan(plan, output, selected=None, retry_infra=False, demo=False):
    c, profiles, tasks, _ = plan
    if selected and selected not in profiles:
        raise ValueError(f"Unknown profile {selected}")
    selected_profiles = [profiles[p] for p in profiles if not selected or selected == p]
    routes = {}

    if demo != all(p["route"] == "demo" for p in selected_profiles):
        raise ValueError("Demo and live routes must be run separately")
    if any(p["route"] == "demo" for p in selected_profiles) and not demo:
        raise ValueError("Select a non-demo profile for a live run")
    exe = None if demo else opencode.binary()
    if exe:
        for p in selected_profiles:
            opencode.config(p)
            if p["route"] == "compatible":
                endpoint = opencode.endpoint_for(p)
                routes[p["id"]] = endpoint
                p["observed"] = observed.inspect(p, endpoint, os.environ.get(p.get("api_key_env", "")))
    rows = index_jobs(plan, output, selected)
    for p, t, r, key in rows:
        saved = output / "attempts" / (key + ".json")
        if saved.exists():
            prior = data.load(saved)
            if not retry_infra or prior["runtime"] not in {"auth", "quota", "infra_error"}:
                print(f"skip {p}/{t}/{r}", flush=True)
                continue
        profile, task = profiles[p], tasks[t]
        sent_at = time.time()
        if demo:
            answer = task.get("demo_answer", "")
            result = {"answer": answer, "runtime": "ok", "wall_s": None,
                      "usage_source": "synthetic", "tokens": dict.fromkeys(TOKEN_KEYS)}
        else:
            logs = output / "traces" / key / str(sent_at)
            if c["sample_ms"] and p in routes and hardware.local_endpoint(routes[p]):
                with hardware.Sampler(c["sample_ms"]) as sampler:
                    result = opencode.run(exe, profile, task["prompt"], c["timeout_s"], logs)
                result["hardware"] = sampler.save(logs / "hardware.jsonl")
            else:
                result = opencode.run(exe, profile, task["prompt"], c["timeout_s"], logs)
            result["trace_dir"] = str(logs.relative_to(output))
        result.update({"attempt_id": key, "profile": p, "task": t, "repeat": r,
                       "family": task["family"], "source": task["source"], "sent_unix": sent_at,
                       "prompt_sha256": data.digest(task["prompt"]), "is_demo": demo,
                       "estimated_api_usd": estimated_cost(profile, result["tokens"])})
        if saved.exists():
            data.save(output / "prior" / key / f"{sent_at}.json", prior)
        data.save(saved, result)
        print(f"{p}/{t}/{r}: {result['runtime']}", flush=True)
        if result["runtime"] in {"auth", "quota", "infra_error"}:
            print("Stopped after infrastructure error. Fix it and use --retry-infra.", flush=True)
            return False
    return True
