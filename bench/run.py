import os
import time
from pathlib import Path

from . import data, opencode
from .events import estimated_cost, TOKEN_KEYS

CODE = data.digest([(p.name, p.read_text(encoding="utf-8"))
                    for p in sorted(Path(__file__).parent.glob("*.py"))
                    if p.name in {"data.py", "events.py", "opencode.py", "run.py"}])
WORKER = Path(__file__).parent


def profile_fingerprint(c, p, prompt):
    public = {k: v for k, v in p.items() if k != "rates_usd_per_m"}
    endpoint = os.environ.get(p.get("base_url_env", ""), "") if p["route"] == "compatible" else ""
    return data.digest([CODE, opencode.VERSION, c["timeout_s"], public, data.digest(endpoint), prompt])


def identity(plan, p, t, repeat):
    c, profiles, tasks, _ = plan
    return data.digest([p, t, repeat, profile_fingerprint(c, profiles[p], tasks[t]["prompt"])])


def index_jobs(plan, output, selected):
    c, profiles, tasks, pairs = plan
    if selected and selected not in profiles:
        raise ValueError(f"Unknown profile {selected}")
    rows = []
    for p, t, r in pairs:
        if selected and p != selected:
            continue
        rows.append((p, t, r, identity(plan, p, t, r)))
    data.save(output / "manifests" / data.digest(rows), {
        "expected": [{"profile": p, "task": t, "repeat": r, "attempt_id": key} for p, t, r, key in rows],
        "profiles": profiles, "engine_version": opencode.VERSION, "runner_sha256": CODE,
        "created_unix": time.time()})
    return rows


def run_plan(plan, output, selected=None, retry_infra=False, demo=False):
    c, profiles, tasks, _ = plan
    rows = index_jobs(plan, output, selected)
    selected_profiles = [profiles[p] for p in dict.fromkeys(row[0] for row in rows)]
    if demo != all(p["route"] == "demo" for p in selected_profiles):
        raise ValueError("Demo and live routes must be run separately")
    if any(p["route"] == "demo" for p in selected_profiles) and not demo:
        raise ValueError("Select a non-demo profile for a live run")
    exe = None if demo else opencode.binary()
    if exe:
        for p in selected_profiles:
            opencode.config(p)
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
            result = opencode.run(exe, profile, task["prompt"], c["timeout_s"], output / "traces" / key)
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
