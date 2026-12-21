"""Grade saved answers (never calls a model) and summarise them per model version and benchmark."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from . import data, grade

WRONG = {"truncated", "timeout", "request_error"}  # the model's fault: scored as incorrect
COLUMNS = ["model", "model_version", "gpu", "folder", "uid", "benchmark", "category", "repeat", "status",
           "correct", "ttft_s", "total_s", "completion_tokens", "output_tok_s", "concurrency"]


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def judge(q, a):
    if a["status"] == "ok":
        return grade.score(q["grader"], a["answer"])
    return False if a["status"] in WRONG else None


def collect(store, qs, sample=None):
    rows = []
    for folder in sorted(Path(store, "results").glob("*_v*")):
        if not (folder / "model.json").exists():
            continue
        for phase in ("attempts", "speed"):
            for f in sorted((folder / phase).glob("*.json")):
                a = data.load(f)
                q = qs.get(a["uid"])
                if not q or q["prompt_sha256"] != a["prompt_sha256"] or a.get("repeat", 0) >= q["repeats"]:
                    continue
                if phase == "speed" and sample is not None and a["uid"] not in sample:
                    continue  # timed before questions were added: no longer in the shared sample
                rows.append({**a, "folder": folder.name, "phase": phase, "correct": judge(q, a)})
    return rows


def med(values):
    known = [v for v in values if v is not None]
    return median(known) if known else None


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["phase"] == "attempts":
            groups[(r["folder"], r["benchmark"])].append(r)
    summary = []
    for (folder, bench), rs in sorted(groups.items()):
        scored = [r for r in rs if r["correct"] is not None]
        k = sum(r["correct"] for r in scored)
        per_q = defaultdict(list)  # repeats of one question are averaged, so n counts questions
        for r in scored:
            per_q[r["uid"]].append(float(r["correct"]))
        means = [sum(v) / len(v) for v in per_q.values()]
        summary.append({"folder": folder, "model": rs[0]["model"], "benchmark": bench, "answered": len(rs),
                        "scored": len(scored), "correct": k, "questions": len(means),
                        "accuracy": sum(means) / len(means) if means else None,
                        "ci95": wilson(sum(means), len(means)),
                        "statuses": dict(sorted({s: sum(r["status"] == s for r in rs)
                                                 for s in {r["status"] for r in rs}}.items()))})
    speed = defaultdict(list)
    for r in rows:
        if r["phase"] == "speed" and r["status"] == "ok":
            speed[r["folder"]].append(r)
    timing = [{"folder": f, "samples": len(rs), "ttft_s": med(r["ttft_s"] for r in rs),
               "total_s": med(r["total_s"] for r in rs), "output_tok_s": med(r["output_tok_s"] for r in rs)}
              for f, rs in sorted(speed.items())]
    return {"summary": summary, "speed": timing}


def report(store, qs, out, sample=None):
    rows = collect(store, qs, sample)
    result = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "attempts.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(r for r in rows if r["phase"] == "attempts")
    print(f"{out / 'summary.json'} ({len(rows)} answers)")
    return 0
