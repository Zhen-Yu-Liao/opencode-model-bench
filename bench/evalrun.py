"""Ask every selected question of one served model, checkpoint each answer, then time a serial sample."""
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Lock

from . import agent, data, direct, images, packs, speedtest
from .progress import Progress

RETRY = direct.INFRA | {"skipped", "setup_error"}  # saved but asked again on the next run
STOP_AFTER = 3  # consecutive infrastructure failures before the run stops instead of burning the queue


def done(path, q):
    if not path.exists():
        return False
    saved = data.load(path)
    return saved.get("prompt_sha256") == q["prompt_sha256"] and saved["status"] not in RETRY


def remaining(folder, qs, cfg):
    """Answers still to collect, quality and the speed sample; 0 means the model need not be started at all."""
    jobs = [(u, r) for u in sorted(qs) for r in range(qs[u]["repeats"])]
    left = sum(not done(folder / "attempts" / packs.attempt_name(u, r), qs[u]) for u, r in jobs)
    left += bool(cfg.get("speed_test")) and not (folder / "speed_test.json").exists()
    return left + sum(not done(folder / "speed" / packs.attempt_name(u, 0), qs[u]) for u in packs.sample_of(cfg, qs) or ())


def held(folder, cfg):
    """Agent tasks for this model run on another machine through this server and have not reported back yet."""
    return bool(cfg.get("hold_s")) and not (folder / "agent_done").exists()


def hold(folder, cfg, live):
    """Keep the server up until the other machine writes agent_done (or hold_s has passed)."""
    start = time.monotonic()
    while held(folder, cfg) and time.monotonic() - start < cfg["hold_s"]:
        print(f"{folder.name}: 等 agent 題跑完（已等 {int(time.monotonic() - start) // 60} 分鐘）", flush=True)
        time.sleep(30)


def record(path, q, repeat, model, meta, result):
    data.save(path, {"uid": q["uid"], "repeat": repeat, "benchmark": q["benchmark"],
                     "category": q.get("category"), "prompt_sha256": q["prompt_sha256"],
                     "model": model["id"], **meta, **result, "finished_unix": time.time()})


def ask_all(folder, model, qs, jobs, cfg, concurrency, meta, phase):
    sub = folder / ("attempts" if phase == "quality" else "speed")
    pending = [(u, r) for u, r in jobs if not done(sub / packs.attempt_name(u, r), qs[u])]
    title = f"{model['id']}：" + ("作答" if phase == "quality" else "速度量測（單併發）")
    bar = Progress(folder / "progress.jsonl", f"{folder.name} {phase}", len(jobs), len(pending), title)
    bar.record("start", f"還有 {len(pending)} 題要問（之前已存 {len(jobs) - len(pending)} 題），同時問 {concurrency} 題")
    lock, failures, stopped = Lock(), [0], False
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        queue = iter(pending)
        running = {}

        def submit():
            for u, r in queue:
                q = qs[u]
                job = (agent.solve, q) if q["grader"]["kind"] == "agent" else (direct.chat, images.chat_prompt(q))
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
        bar.record("blocked", "模型伺服器連續出錯，已停止；修好後重跑這格只會重問失敗的題目")
    return not stopped


def run_model(folder, model, qs, cfg, meta, concurrency=None):
    if held(folder, cfg):  # tells the other machine where this model is served
        data.save(folder / "agent_url.json", {k: model[k] for k in ("base_url", "served_name")})
    concurrency = max(1, int(concurrency or model.get("concurrency", cfg.get("concurrency", 1))))
    jobs = [(u, r) for u in sorted(qs) for r in range(qs[u]["repeats"])]
    started, own = time.time(), cfg.get("agent")
    late = [j for j in jobs if own and qs[j[0]]["grader"]["kind"] == "agent"]  # agent tasks with limits of their own
    first = [j for j in jobs if j not in late]
    ok = not first or ask_all(folder, model, qs, first, cfg, concurrency, meta, "quality")
    if ok and late:
        limits = {k: own[k] for k in ("context", "max_tokens") if k in own}
        ok = ask_all(folder, {**model, **limits}, qs, late, {**cfg, **own}, own.get("concurrency", 1), meta, "quality")
    sample = packs.sample_of(cfg, qs)
    if ok and sample:
        ok = ask_all(folder, model, qs, [(u, 0) for u in sample], cfg, 1, meta, "speed")
    if ok and cfg.get("speed_test"):
        speedtest.measure(folder, model, qs)
    with (folder / "runs.jsonl").open("a", encoding="utf-8") as log:
        log.write(data.canonical({**meta, "started_unix": started, "finished_unix": time.time(),
                                  "concurrency": concurrency, "jobs": len(jobs), "ok": ok}) + "\n")
    return ok
