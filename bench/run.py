import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import data, hardware, observed, opencode, storage
from .events import estimated_cost, TOKEN_KEYS

CODE = data.digest([(p.name, p.read_text(encoding="utf-8"))
                    for p in sorted(Path(__file__).parent.glob("*.py"))
                    if p.name in {"data.py", "events.py", "hardware.py", "observed.py", "opencode.py",
                                  "run.py", "storage.py", "session.py"}])
RETRYABLE = {"auth", "quota", "infra_error", "interrupted"}
WARMUP = "Return exactly the word READY. Do not use tools."


def profile_fingerprint(c, p, prompt):
    public = {k: v for k, v in p.items() if k not in {"rates_usd_per_m", "notes", "description"}}
    return data.digest([CODE, opencode.VERSION, c["timeout_s"], c.get("sample_ms", 500), public,
                        storage.endpoint_identity(p), prompt])


def identity(plan, p, t, repeat):
    c, profiles, tasks, _ = plan
    return data.digest([p, t, repeat, profile_fingerprint(c, profiles[p], tasks[t]["prompt"])])


def pending(root, expected, retry):
    for job in expected:
        saved = root / "attempts" / (job["attempt_id"] + ".json")
        if saved.exists() and (not retry or data.load(saved)["runtime"] not in RETRYABLE):
            print(f"skip {job['profile']}/{job['task']}/{job['repeat']}", flush=True)
        else:
            yield job


def attempt(exe, p, prompt, c, logs, sample):
    if sample and c["sample_ms"]:
        with hardware.Sampler(c["sample_ms"]) as sampler:
            result = opencode.run(exe, p, prompt, c["timeout_s"], logs)
        result["hardware"] = sampler.save(logs / "hardware.jsonl")
    else:
        result = opencode.run(exe, p, prompt, c["timeout_s"], logs)
    return result


def run_profile(plan, output, name, exe, retry, new):
    c, profiles, tasks, pairs = plan
    p = profiles[name]
    model = storage.revision(output, p)
    runtime = storage.machine(p)
    expected = [{"profile": name, "task": t, "repeat": r, "attempt_id": identity(plan, name, t, r),
                 "prompt_sha256": data.digest(tasks[t]["prompt"])}
                for n, t, r in pairs if n == name]
    spec = {"profile": name, "version": model.name, "runtime": runtime, "expected": expected,
            "runner_sha256": CODE, "opencode_version": opencode.VERSION, "sample_ms": c["sample_ms"],
            "model_fingerprint": data.load(model / "model.json")["fingerprint"],
            "phase_policy": "one warmup per invocation; single concurrency"}
    dest = storage.run_dir(model, spec, new)
    jobs = list(pending(dest, expected, retry))
    if not jobs:
        return True
    print(f"{name}-{model.name} · {runtime['label']} · {dest.name}", flush=True)
    segment = dest / "segments" / (uuid4().hex + ".json")
    timings = {"started_unix": time.time(), "warmup_wall_s": None, "formal_wall_s": None,
               "managed_start_to_ready_s": c.get("managed_start_to_ready_s"),
               "cu_window_id": c.get("cu_window_id")}
    data.save(segment, timings)
    samples = p["route"] == "compatible" and hardware.local_endpoint(opencode.endpoint_for(p))
    try:
        if exe:
            with TemporaryDirectory(prefix="bench-warmup-") as tmp:
                log = Path(tmp)
                warm = opencode.run(exe, p, WARMUP, c["timeout_s"], log)
                storage.checkpoint(dest / "warmups", segment.stem, log, warm)
                timings.update({"warmup_wall_s": warm["wall_s"], "warmup_status": warm["runtime"]})
                data.save(segment, timings)
                if warm["runtime"] in RETRYABLE or warm["runtime"] == "timeout":
                    print("Warmup stopped before grading. Check the private warmup trace.", flush=True)
                    return False
        start = time.perf_counter()
        try:
            for job in jobs:
                if not run_job(exe, p, c, tasks[job["task"]], job, dest, samples):
                    return False
        finally:
            timings["formal_wall_s"] = time.perf_counter() - start
    finally:
        data.save(segment, {**timings, "finished_unix": time.time()})
    return True


def run_job(exe, p, c, task, job, dest, samples):
    key = job["attempt_id"]
    sent_at = time.time()
    with TemporaryDirectory(prefix="bench-question-") as tmp:
        logs = Path(tmp) if exe else None
        result = (attempt(exe, p, task["prompt"], c, logs, samples) if exe else
                  {"answer": task.get("demo_answer", ""), "runtime": "ok", "wall_s": None,
                   "usage_source": "synthetic", "tokens": dict.fromkeys(TOKEN_KEYS)})
        result.update({**job, "family": task["family"], "source": task["source"],
                       "sent_unix": sent_at, "cu_window_id": c.get("cu_window_id"), "prompt_sha256": data.digest(task["prompt"]),
                       "is_demo": not exe, "estimated_api_usd": estimated_cost(p, result["tokens"])})
        storage.checkpoint(dest, key, logs, result)
    print(f"{job['profile']}/{job['task']}/{job['repeat']}: {result['runtime']}", flush=True)
    if result["runtime"] in RETRYABLE:
        print("Stopped after infrastructure error or interruption. Use --retry-infra.", flush=True)
        return False
    return True


def run_plan(plan, output, selected=None, retry_infra=False, demo=False, new=False):
    _, profiles, _, _ = plan
    names = [selected] if selected else list(profiles)
    if any((profiles[n]["route"] == "demo") != demo for n in names):
        raise ValueError("Demo and live routes must be run separately")
    exe = None if demo else opencode.binary()
    for n in names:
        p = profiles[n]
        if exe:
            opencode.config(p)
        if p["route"] == "compatible":
            p["observed"] = observed.inspect(p, opencode.endpoint_for(p), os.environ.get(p.get("api_key_env", "")))
        if not run_profile(plan, output, n, exe, retry_infra, new):
            return False
    return True
