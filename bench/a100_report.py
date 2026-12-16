"""Rebuild an exact, previously recorded comparison without starting engines."""
import argparse
import html
from pathlib import Path

from . import data, report, report_runs, storage
from .a100 import CONFIG


def render(root, out, tasks, run_ids):
    scope = report_runs.selected(root, run_ids)
    return report.write(out, report.collect(root, tasks, scope), report_runs.group(scope[0][1]),
                        root=root, expected=report_runs.expected(root, tasks, scope), scope=scope)


def private_review(root, tasks, run_ids):
    scope = report_runs.selected(root, run_ids)
    esc = lambda value: html.escape(str(value))
    lines = []
    for row in report.collect(root, tasks, scope):
        task = tasks[row["task"]]
        note = "通過" if row["pass"] else "未通過／未評分"
        lines.append(f'<details><summary>{esc(row["profile"])} · {esc(row["task"])} · {note}</summary>'
                     f'<h3>題目</h3><pre>{esc(task["prompt"])}</pre>'
                     f'<h3>評分規則</h3><pre>{esc(data.canonical(task["grader"]))}</pre>'
                     f'<h3>回答</h3><pre>{esc(row["answer"])}</pre>'
                     f'<p>執行狀態：{esc(row["runtime"])}</p></details>')
    dest = root / "reviews" / ("review-" + data.digest(run_ids)[:12] + ".html")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text('<!doctype html><html lang="zh-Hant"><meta charset="utf-8">'
                    '<meta name="viewport" content="width=device-width, initial-scale=1">'
                    '<title>私人作答明細</title><style>body{max-width:60rem;margin:auto;padding:1.25rem;'
                    'font:16px/1.55 system-ui}pre,summary{white-space:pre-wrap;overflow-wrap:anywhere}'
                    'details{padding:.8rem;border-bottom:1px solid #ccc}</style>'
                    '<h1>私人作答明細</h1><p>含題目與原始回答，分享前請先檢查。</p>'
                    + "".join(lines), encoding="utf-8")
    return dest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", required=True)
    cli.add_argument("--out", default="runs/a100")
    cli.add_argument("--config", default=CONFIG)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--run-id", action="append", help="exact ID; repeat to compare")
    choice.add_argument("--batch", help="batch ID printed by the GPU runner")
    choice.add_argument("--list-runs", action="store_true")
    cli.add_argument("--private-review", action="store_true")
    args = cli.parse_args()
    out = Path(args.out)
    root = storage.root_for(out, args.store)
    if not root.is_dir():
        cli.error("Private store not found")
    if out.resolve().is_relative_to(root.resolve()):
        cli.error("--out must be outside the private store")
    if args.list_runs:
        for _, m in report_runs.manifests(root):
            print(m["run_id"], m["run_tag"])
        return
    try:
        batch = data.load(root / "batches" / (data.ident(args.batch) + ".json")) if args.batch else {}
        run_ids = batch.get("run_ids") if args.batch else args.run_id
        if not run_ids:
            raise ValueError("No runs selected")
        _, _, tasks, _ = data.experiment(args.config)
        suite = data.load(args.config).get("suite", "suites/smoke.jsonl")
        if batch.get("suite") and batch["suite"] != suite:
            raise ValueError("Batch uses a different suite; pass the original --config")
        result = render(root, out, tasks, run_ids)
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    print(f"{result['recorded']}/{result['expected']} · {out / 'report.html'}")
    if args.private_review:
        print(f"私有作答明細: {private_review(root, tasks, run_ids)}")


if __name__ == "__main__":
    main()
