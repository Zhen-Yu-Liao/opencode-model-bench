import csv
import json
import random
from collections import Counter, defaultdict
from statistics import mean, median

from . import cu, legacy_logic, report_runs
from .data import ROOT, digest, load
from .grade import score
from .telemetry_csv import export


def collect(out, tasks, scope=None):
    rows = []
    code = (ROOT / "bench/grade.py").read_text(encoding="utf-8")
    logic_code = (ROOT / "bench/legacy_logic.py").read_text(encoding="utf-8")
    for file, group in report_runs.sources(out, scope):
        a = load(file)
        t = tasks.get(a["task"])
        if not t or a["prompt_sha256"] != digest(t["prompt"]):
            continue
        source = code + logic_code if t["grader"]["kind"] == "legacy_fields" else code
        a["grader_sha256"] = digest([t["grader"], source])
        a["pass"] = (score(t["grader"], a["answer"]) if a["runtime"] == "ok"
                     else False if a["runtime"] in {"timeout", "no_text"} else None)
        if t["grader"]["kind"] == "legacy_fields" and a["runtime"] == "ok":
            rubric = legacy_logic.evaluate(t["grader"], a["answer"])
            a.update(rubric_points=rubric["points"], rubric_max=rubric["max_points"],
                     rubric_format_ok=rubric["format_ok"])
        if a.get("trace_dir"):
            a["trace_dir"] = str((file.parent.parent / a["trace_dir"]).relative_to(out))
        rows.append({**a, **group})
    return rows


def paired(rows, baseline):
    samples = defaultdict(dict)
    for r in rows:
        if r["pass"] is not None:
            samples[(r["profile"], r["is_demo"])][(r["task"], r["repeat"])] = int(r["pass"])
    result = []
    rng = random.Random(42)
    for (name, demo), got in sorted(samples.items()):
        ref = samples.get((baseline, demo), {})
        keys = sorted(got.keys() & ref.keys())
        if not keys or name == baseline:
            continue
        by_task = defaultdict(list)
        for task, rep in keys:
            by_task[task].append(got[(task, rep)] - ref[(task, rep)])
        ds = [mean(v) for v in by_task.values()]
        boot = sorted(mean(rng.choices(ds, k=len(ds))) for _ in range(2000)) if len(ds) >= 5 else []
        result.append({"profile": name, "demo": demo, "tasks": len(ds), "delta": mean(ds),
                       "ci95": [boot[50], boot[1949]] if boot else None})
    return result


def counts(rows):
    d = defaultdict(list)
    for r in rows:
        d[(r["profile"], r["source"], r["family"], r["is_demo"])].append(r)
    summaries = []
    for (p, src, fam, demo), rs in sorted(d.items()):
        valid = [r for r in rs if r["pass"] is not None]
        passed = sum(r["pass"] is True for r in valid)
        times = sorted(r["wall_s"] for r in rs if r["runtime"] == "ok" and r["wall_s"] is not None)
        cost = [r["estimated_api_usd"] for r in rs]
        visible = [r["cli_first_visible_event_s"] for r in rs if r["runtime"] == "ok"
                   and r.get("cli_first_visible_event_s") is not None]
        summaries.append({"profile": p, "source": src, "family": fam, "demo": demo, "attempts": len(rs),
                          "scored": len(valid), "passed": passed,
                          "pass_rate": passed / len(valid) if valid else None,
                          "median_s": median(times) if times else None,
                          "median_cli_visible_s": median(visible) if visible else None,
                          "failures": dict(Counter(r["runtime"] if r["runtime"] != "ok" else "wrong_answer"
                                                   for r in rs if r["pass"] is not True)),
                          "p95_s": times[(95 * len(times) + 99) // 100 - 1] if len(times) >= 100 else None,
                          "usd_per_pass": sum(cost) / passed if passed and all(x is not None for x in cost) else None})
    return summaries


def write(out, rows, baseline, root=None, expected=None, probes=(), scope=None):
    root = out if root is None else root
    baseline = report_runs.baseline_label(rows, baseline)
    results = {"summary": counts(rows), "paired": paired(rows, baseline),
               "expected": len(rows) if expected is None else expected, "recorded": len(rows),
               "baseline": baseline, "run_ids": [m["run_id"] for _, m in scope] if scope is not None else None,
               "cu_windows": cu.public_windows(root, rows, scoped=scope is not None),
               "stages": report_runs.stage_times(root, rows, scope), "probes": report_runs.probes(probes)}
    out.mkdir(parents=True, exist_ok=True)
    results["telemetry"] = export(out, rows)
    (out / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    columns = ["task", "profile", "repeat", "source", "family", "runtime", "pass",
               "wall_s", "estimated_api_usd", "is_demo", "attempt_id", "grader_sha256", "model_id",
               "model_version", "run_tag", "hardware_label", "run_id", "cli_first_event_s", "cli_first_visible_event_s",
               "rubric_points", "rubric_max", "rubric_format_ok"]
    with (out / "attempts.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    safe_rows = [{k: r.get(k) for k in columns} for r in rows]
    def script_data(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = (ROOT / "bench/dashboard.html").read_text(encoding="utf-8")
    page = template.replace("<!--BENCH_DATA-->", script_data({**results, "rows": safe_rows}))
    (out / "report.html").write_text(page, encoding="utf-8")
    return results
