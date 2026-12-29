"""Direct-API benchmark: python -m bench.eval plan|run|report --config configs/eval.json."""
import argparse
import subprocess
import sys
from pathlib import Path

from . import data, evalrun, fit, launch, modelcfg, packs, scoring, status, storage, storelock, weights


def config(path, overrides, only):
    cfg, base = data.load(path), Path(path).resolve().parent
    models = dict(cfg.get("models", {}))
    for item in overrides:
        name, _, file = item.partition("=")
        if not file:
            raise ValueError("--model takes NAME=path/to/model.json")
        models[name] = str(Path(file).resolve())
    if only:
        missing = set(only) - models.keys()
        if missing:
            raise ValueError("Unknown models: " + ", ".join(sorted(missing)))
        models = {k: models[k] for k in only}
    if not models:
        raise ValueError("No models: add a models map to the config or pass --model NAME=file.json")
    cfg["models"] = {k: base / v for k, v in models.items()}
    cfg.setdefault("timeout_s", 1800)
    if cfg.get("questions"):  # a lock file beside the config (see lock.py)
        cfg["questions"] = data.load(base / cfg["questions"])["questions"]
    return cfg


def check_fit(cfg, name, m, qs):
    """GPU capacity check for vLLM models; also fills an unset context so it is part of the version."""
    if m["engine"] != "vllm" or not cfg.get("fit_check", True):
        return None
    try:
        p = fit.plan(m, fit.prompt_tokens(qs), int(m.get("concurrency", cfg.get("concurrency", 1))))
    except (OSError, KeyError, ValueError) as exc:
        p = {"fits": False, "reason": f"無法估算：{exc}"}
    if p.get("context") and not m.get("context"):
        m["context"] = p["context"]
    print(fit.describe(name, p), flush=True)
    return p


def plan(cfg, store, write=False):
    qs = packs.questions(cfg)
    rows = []
    for name, path in cfg["models"].items():
        m = modelcfg.load(name, path)
        m["engine_version"] = launch.engine_version(m)
        m["fit"] = check_fit(cfg, name, m, qs)
        refused = m["fit"] is not None and not m["fit"]["fits"]
        folder, n, changed = modelcfg.version(store, m, write=write and not refused)
        jobs = sum(q["repeats"] for q in qs.values())
        have = sum(evalrun.done(folder / "attempts" / packs.attempt_name(u, r), q)
                   for u, q in qs.items() for r in range(q["repeats"]))
        action = "new version" if changed and n > 1 else ("continue" if have else "start")
        rows.append((m, folder, n, changed, jobs, have, action))
        print(f"{name}: {folder.name} [{action}] {have}/{jobs} answered"
              + (f"; changed: {', '.join(changed)}" if changed and n > 1 else ""), flush=True)
    return qs, rows


def same_weights(folder, digest):
    """An Ollama tag can move to other weights; answers from two sets of weights never share a version folder."""
    path = folder / "ollama_weights.json"  # model.json is rewritten from the settings on every run
    saved = data.load(path)["digest"] if path.exists() else digest
    if saved != digest:
        raise ValueError(f"the Ollama tag now points to other weights ({saved[:19]} -> {digest[:19]}), "
                         f"so {folder.name} cannot continue; give the model another name in MODELS to start a new folder")
    data.save(path, {"digest": digest})
    return digest


def run_one(cfg, a, m, folder, n, qs, later):
    """Start one model's server, ask everything, stop it; False if it did not finish (the next model still runs)."""
    if not evalrun.remaining(folder, qs, cfg) and not evalrun.held(folder, cfg):  # a resumed run must not start (or download) a finished model
        status.emit(f"{m['id']}:engine", f"{m['id']}：已完成", note="全部題目都答過了，不用再啟動", state="done", force=True)
        print(f"{m['id']}: 全部題目都答過了，略過啟動", flush=True)
        return True
    concurrency = cap = int(m.get("concurrency", cfg.get("concurrency", 1)))
    if m["fit"] is not None:
        if not m["fit"]["fits"]:
            status.emit(f"{m['id']}:engine", f"{m['id']}：略過", note=m["fit"]["reason"], state="failed")
            print(f"Skipped {m['id']}: {m['fit']['reason']}", flush=True)
            return False
        concurrency = m["fit"]["concurrency"]
    meta = {"model_version": n, "gpu": modelcfg.gpu_label(m), "engine_version": m.get("engine_version"),
            "served_name": m["served_name"]}
    try:
        seqs = cap if m["engine"] == "vllm" else concurrency  # the server may batch up to the cap; vLLM then
        with launch.endpoint(m, seqs, folder / "engine.log", a.port) as live:  # says how many really fit
            if live.get("kv_concurrency"):
                concurrency = launch.batch(live, cap, concurrency, cfg.get("batch_factor", 2))
                print(f"{m['id']}: vLLM 實際可放 {live['kv_concurrency']:.1f} 個完整長度的請求，同時答 {concurrency} 題",
                      flush=True)
            if live.get("speculative"):  # lossless speed-up; kept in each answer for the record
                meta["speculative"] = True
            if live.get("ollama_digest"):
                meta["ollama_digest"] = same_weights(folder, live["ollama_digest"])
            done = evalrun.run_model(folder, live, qs, cfg, meta, concurrency)
            evalrun.hold(folder, cfg, live)
    except (RuntimeError, TimeoutError, OSError, ValueError, subprocess.SubprocessError) as exc:  # this model only
        print(f"{m['id']} stopped: {exc}", flush=True)
        return False
    if done and cfg.get("free_disk") and m["engine"] == "vllm" and all(o.get("hf_repo") != m["hf_repo"] for o in later):
        if weights.free(m["hf_repo"]):
            status.emit(f"{m['id']}:download", f"{m['id']}：下載權重", note="已評測完，刪掉權重騰出磁碟空間 · "
                        + status.disk_note(), state="done", force=True)
    return done


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cmd", choices=["plan", "run", "report"])
    cli.add_argument("--config", required=True)
    cli.add_argument("--store", required=True, help="Private results folder, e.g. on mounted Drive")
    cli.add_argument("--out", default="runs/eval-report")
    cli.add_argument("--model", action="append", default=[], help="NAME=path/to/model.json (repeatable)")
    cli.add_argument("--only", action="append", default=[], help="Run only these model names")
    cli.add_argument("--port", type=int, default=8000)
    a = cli.parse_args(argv)
    cfg = config(a.config, a.model, a.only)
    store = storage.root_for(Path(a.out), a.store)
    if a.cmd == "report":
        qs = packs.questions(cfg)
        with storelock.lock(store):
            return scoring.report(store, qs, Path(a.out), packs.sample_of(cfg, qs), cfg.get("baseline"))
    if a.cmd == "plan":
        plan(cfg, store, write=False)
        return 0
    with storelock.lock(store):  # version numbers and checkpoints have one writer at a time
        qs, rows = plan(cfg, store, write=True)
        ok = True
        for i, (m, folder, n, _, _, _, _) in enumerate(rows, 1):
            status.emit("models", "整體進度（模型依序評測）", i - 1, len(rows), "個", f"現在：{m['id']} v{n}", force=True)
            print(f"Model {i}/{len(rows)}: {m['id']} v{n}", flush=True)
            ok = run_one(cfg, a, m, folder, n, qs, [r[0] for r in rows[i:]]) and ok
        status.emit("models", "整體進度（模型依序評測）", len(rows), len(rows), "個",
                    "全部跑完" if ok else "有模型沒有跑完，見上方訊息", "done" if ok else "warning")
        scoring.report(store, qs, Path(a.out), packs.sample_of(cfg, qs), cfg.get("baseline"))
    return 0 if ok else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"Benchmark stopped: {exc}")
