"""Grade saved answers (never calls a model) and summarise them per model version and benchmark."""
import csv
import io
import json
import os
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from . import data, evaldash, grade, ifbench_rules, lcb, sandbox, status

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


class CodeGrader:
    """Runs code tests once per (answer, tests) pair and caches the verdict in the store."""

    def __init__(self, store):
        self.cache, self.blocked = Path(store) / "cache" / "code", None

    def unavailable(self):
        if self.blocked is None:
            reach = sandbox.probe()
            self.blocked = ", ".join(reach)
            if reach:
                print(f"Code questions left unscored: the sandbox can still reach {self.blocked}", flush=True)
        return bool(self.blocked)

    def __call__(self, spec, answer):
        if self.unavailable():
            return None
        path = self.cache / (data.digest([answer, spec["tests_sha256"], spec.get("func_name"), lcb.VERSION]) + ".json")
        if not path.exists():
            data.save(path, lcb.grade(spec, answer))
        return data.load(path)["passed"]


def judge(q, a, code=None):
    if q["grader"]["kind"] == "agent":  # the final workspace decides, however the episode ended
        return a.get("agent_passed") if a["status"] not in {"infra_error", "auth", "quota", "skipped", "setup_error"} else None
    if q["grader"]["kind"] == "code" and (code is None or code.unavailable()):
        return None  # without the sandbox no code answer is scored, not even a truncated one
    if q["grader"]["kind"] == "ifbench" and ifbench_rules.registry() is None:
        return None  # without the official checkers no IFBench answer is scored, failed ones included
    if a["status"] != "ok":
        return False if a["status"] in WRONG else None
    if q["grader"]["kind"] == "code":
        return code(q["grader"], a["answer"])
    return grade.score(q["grader"], a["answer"])


def collect(store, qs, sample=None):
    rows, code = [], CodeGrader(store)
    files = [(folder, phase, f) for folder in sorted(Path(store, "results").glob("*_v*"))
             if (folder / "model.json").exists() for phase in ("attempts", "speed")
             for f in sorted((folder / phase).glob("*.json"))]
    for i, (folder, phase, f) in enumerate(files, 1):
        a = data.load(f)
        q = qs.get(a["uid"])
        status.emit("grade", "評分（程式題會實際執行測試）", i, len(files), "份答案", folder.name)
        if not q or q["prompt_sha256"] != a["prompt_sha256"] or a.get("repeat", 0) >= q["repeats"]:
            continue
        if phase == "speed" and sample is not None and a["uid"] not in sample:
            continue  # timed before questions were added: no longer in the shared sample
        rows.append({**a, "folder": folder.name, "phase": phase, "correct": judge(q, a, code)})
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


def report(store, qs, out, sample=None, baseline=None):
    """Write summary.json, attempts.csv and dashboard.html together: all are built first, then swapped in."""
    status.emit("report", "評分並產生報表", note="評分中", force=True)
    rows = collect(store, qs, sample)
    status.emit("grade", "評分（程式題會實際執行測試）", len(rows), len(rows), "份答案", "評分完成", "done")
    result = summarize(rows)
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(r for r in rows if r["phase"] == "attempts")
    files = {"summary.json": json.dumps(result, ensure_ascii=False, indent=2), "attempts.csv": table.getvalue(),
             "dashboard.html": evaldash.page(Path(store), rows, result, baseline)}
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / f".{name}.new").write_text(text, encoding="utf-8", newline="")
    for name in files:
        os.replace(out / f".{name}.new", out / name)
    print(f"{out / 'summary.json'} ({len(rows)} answers), {out / 'dashboard.html'}")
    status.emit("report", "評分並產生報表", note=str(out / "dashboard.html"), state="done")
    return 0
