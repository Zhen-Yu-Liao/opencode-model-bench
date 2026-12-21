"""Ask every selected question of one served model, checkpoint each answer, then time a serial sample."""
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Lock

from . import agent, data, direct, packs
from .progress import Progress

RETRY = direct.INFRA | {"skipped"}  # saved but asked again on the next run
STOP_AFTER = 3  # consecutive infrastructure failures before the run stops instead of burning the queue


def done(path, q):
    if not path.exists():
        return False
    saved = data.load(path)
    return saved.get("prompt_sha256") == q["prompt_sha256"] and saved["status"] not in RETRY


def record(path, q, repeat, model, meta, result):
    data.save(path, {"uid": q["uid"], "repeat": repeat, "benchmark": q["benchmark"],
                     "category": q.get("category"), "prompt_sha256": q["prompt_sha256"],
                     "model": model["id"], **meta, **result, "finished_unix": time.time()})


def ask_all(folder, model, qs, jobs, cfg, concurrency, meta, phase):
    sub = folder / ("attempts" if phase == "quality" else "speed")
    pending = [(u, r) for u, r in jobs if not done(sub / packs.attempt_name(u, r), qs[u])]
    bar = Progress(folder / "progress.jsonl", f"{folder.name} {phase}", len(jobs), len(pending))
    bar.record("start", f"{len(pending)} to run, concurrency {concurrency}")
    lock, failures, stopped = Lock(), [0], False
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        queue = iter(pending)
        running = {}

        def submit():
            for u, r in queue:
                q = qs[u]
                job = (agent.solve, q) if q["grader"]["kind"] == "agent" else (direct.chat, q["prompt"])
                running[pool.submit(job[0], model, job[1], cfg["timeout_s"])] = (u, r)
                return True
            return False

        for _ in range(concurrency):
            submit()
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            # Failures before successes: a batch that has any success ends the streak, whatever its set order.
            batch = sorted(((running.pop(f), f.result()) for f in finished),
                           key=lambda job: job[1]["status"] not in direct.INFRA)
            for (u, r), result in batch:
                record(sub / packs.attempt_name(u, r), qs[u], r, model,
                       {**meta, "phase": phase, "concurrency": concurrency}, result)
                with lock:
                    failures[0] = failures[0] + 1 if result["status"] in direct.INFRA else 0
                    bar.done += 1
                    bar.record("saved", f"{u} r{r}: {result['status']}", status=result["status"])
            stopped = stopped or failures[0] >= STOP_AFTER  # judged once the whole batch has updated the streak
            for _ in batch if not stopped else ():
                submit()
    if stopped:
        bar.record("blocked", "endpoint keeps failing; fix it and run again to retry only those")
    return not stopped


def run_model(folder, model, qs, cfg, meta, concurrency=None):
    concurrency = max(1, int(concurrency or model.get("concurrency", cfg.get("concurrency", 1))))
    jobs = [(u, r) for u in sorted(qs) for r in range(qs[u]["repeats"])]
    started = time.time()
    ok = ask_all(folder, model, qs, jobs, cfg, concurrency, meta, "quality")
    single = {u: q for u, q in qs.items() if q["grader"]["kind"] != "agent"}  # speed is single-turn only
    sample = packs.sample_of(cfg, single)
    if ok and sample:
        ok = ask_all(folder, model, qs, [(u, 0) for u in sample], cfg, 1, meta, "speed")
    with (folder / "runs.jsonl").open("a", encoding="utf-8") as log:
        log.write(data.canonical({**meta, "started_unix": started, "finished_unix": time.time(),
                                  "concurrency": concurrency, "jobs": len(jobs), "ok": ok}) + "\n")
    return ok
