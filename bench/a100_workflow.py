"""GPU entry point and exact run selection for each invocation."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import data, hardware, opencode, run, storage
from .a100 import CONFIG
from .a100_report import render
from .serve import ready, serve


def main(ollama, qwen4_preflight):
    cli = argparse.ArgumentParser(description="Run the pinned A100 profiles sequentially")
    cli.add_argument("--profile")
    cli.add_argument("--config", default=CONFIG)
    cli.add_argument("--out", default="runs/a100")
    cli.add_argument("--store", required=True)
    cli.add_argument("--retry-infra", action="store_true")
    args = cli.parse_args()
    plan = data.experiment(args.config)
    profiles, tasks = plan[1:3]
    ids = [args.profile] if args.profile else list(profiles)
    if any(p not in profiles for p in ids):
        cli.error("unknown profile")
    gpu = hardware.inventory()
    if len(gpu) != 1 or "A100" not in gpu[0]["name"] or int(gpu[0]["capacity_mib"]) < 75000:
        cli.error("Select a single A100 80GB; this preset never falls back to another GPU")
    opencode.binary()
    out = Path(args.out)
    root = storage.root_for(out, args.store)
    if out.resolve().is_relative_to(root.resolve()):
        cli.error("--out must be outside the private store")
    logdir = root / "launches"
    logdir.mkdir(parents=True, exist_ok=True)
    batch = uuid4().hex[:12]
    run_ids = []
    print(f"A100 batch: {batch}", flush=True)

    def record(dest):
        run_ids.append(data.load(dest / "run.json")["run_id"])
        data.save(root / "batches" / (batch + ".json"), {"run_ids": run_ids, "suite": plan[0].get("suite", "suites/smoke.jsonl")})
        print(f"Run: {run_ids[-1]}", flush=True)

    for i, name in enumerate(ids, 1):
        p = profiles[name]
        log = logdir / f"{name}-{uuid4().hex[:10]}.log"
        print(f"模型 {i}/{len(ids)} · {name} · 正在準備引擎\n引擎 log: {log}", flush=True)
        with TemporaryDirectory() as temp:
            if p["engine"] == "vllm":
                spec = Path(temp) / "deployment.json"
                data.save(spec, {"engine": "vllm", **p["deployment_requested"]})
                with serve(spec, log, timeout=3600):
                    print(f"{name} · 引擎就緒，開始評測", flush=True)
                    ok = run.run_plan(plan, root, name, args.retry_infra, on_run=record)
            else:
                with ollama(p, log) as env:
                    qwen4_preflight(p, env, log)
                    if not ready(p["base_url"], p["deployment_requested"]["served_name"]):
                        raise RuntimeError("Qwen4 alias is not visible at the compatible endpoint")
                    print(f"{name} · 引擎就緒，開始評測", flush=True)
                    ok = run.run_plan(plan, root, name, args.retry_infra, on_run=record)
        render(root, out, tasks, run_ids)
        if not ok:
            return 2
    print(out / "report.html")
    return 0
