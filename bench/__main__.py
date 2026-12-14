import argparse
import json
import sys
from pathlib import Path

from . import cu, data, opencode, report, report_runs, run, storage
from .import_public import fetch


def main():
    cli = argparse.ArgumentParser(description="Small reproducible OpenCode benchmark")
    cli.add_argument("cmd", choices=["plan", "doctor", "run", "demo", "report", "fetch-ifeval"])
    cli.add_argument("--config", default="configs/demo.json")
    cli.add_argument("--out", default="runs/local")
    cli.add_argument("--profile")
    cli.add_argument("--store", help="Private persistent directory, e.g. a mounted Drive folder")
    cli.add_argument("--new-run", action="store_true", help="Rerun without replacing old attempts")
    cli.add_argument("--cu", action="store_true", help="Read account-level Google Colab CLI usage")
    cli.add_argument("--baseline")
    cli.add_argument("--probe", action="append", default=[], help="Add a separate engine probe JSON to the report")
    cli.add_argument("--retry-infra", action="store_true")
    cli.add_argument("--take", type=int, default=12)
    cli.add_argument("--seed", type=int, default=42)
    a = cli.parse_args()
    if a.cmd == "fetch-ifeval":
        fetch(a.out, a.take, a.seed)
        return 0
    plan = data.experiment(a.config)
    _, profiles, tasks, pairs = plan
    if a.profile and a.profile not in profiles:
        raise ValueError(f"Unknown profile {a.profile}")
    ids = [a.profile] if a.profile else list(profiles)
    out = Path(a.out)
    if a.cmd == "plan":
        print(json.dumps({"profiles": ids, "tasks": len(tasks), "attempts": sum(x[0] in ids for x in pairs)},
                         ensure_ascii=False))
    elif a.cmd == "doctor":
        opencode.binary()
        for p in ids:
            if profiles[p]["route"] != "demo":
                opencode.config(profiles[p])
        print("Binary and config validated. Run one known prompt to verify authentication and tools policy.")
    elif a.cmd in {"run", "demo", "report"}:
        root = storage.root_for(out, a.store)
        if out.resolve() != root.resolve() and out.resolve().is_relative_to(root.resolve()):
            raise ValueError("Place the report outside the private store, or use the store root")
        ok = True
        if a.cmd != "report":
            if a.cu and a.cmd == "demo":
                cli.error("--cu only applies to live runs")
            with cu.measure(root, a.cu, ids) as window_id:
                if window_id:
                    plan[0]["cu_window_id"] = window_id
                ok = run.run_plan(plan, root, a.profile, a.retry_infra, demo=a.cmd == "demo", new=a.new_run)
        stats = report.write(out, report.collect(root, tasks), a.baseline or ids[0],
                             root=root, expected=report_runs.expected(root, tasks), probes=a.probe)
        print(f"{out / 'report.html'} ({stats['recorded']}/{stats['expected']} attempts)")
        return 0 if ok else 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"Benchmark stopped: {exc}")
