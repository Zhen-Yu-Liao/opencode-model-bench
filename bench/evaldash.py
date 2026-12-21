"""Write the single-file evaluation dashboard (dashboard.html) from collected answers."""
import json
import time
from collections import defaultdict
from statistics import median

from . import data, dashstats as st

PARTS = ("evaldash.html", "evaldash_a.js", "evaldash_b.js")


def heat(rows, folders):
    """Category accuracy with repeats of a question averaged first: [sum of question means, questions]."""
    per_q = defaultdict(list)
    for r in rows:
        if r["phase"] == "attempts" and r["correct"] is not None:
            per_q[(f"{r['benchmark']} · {r.get('category') or '—'}", r["folder"], r["uid"])].append(float(r["correct"]))
    cells = defaultdict(lambda: [0.0, 0])
    for (key, folder, _), v in per_q.items():
        c = cells[(key, folder)]
        c[0], c[1] = c[0] + sum(v) / len(v), c[1] + 1
    keys = sorted({k for k, _ in cells})
    return {"rows": keys, "cells": {f: {k: [round(cells[(k, f)][0], 4), cells[(k, f)][1]] for k in keys
                                        if (k, f) in cells} for f in folders}}


def speed(rows, folders):
    out, ecdf = [], {}
    for f in folders:
        rs = [r for r in rows if r["folder"] == f and r["phase"] == "speed" and r["status"] == "ok"]
        known = lambda key: [r[key] for r in rs if r.get(key) is not None]  # noqa: E731
        ecdf[f] = sorted(round(v, 3) for v in known("total_s"))
        out.append({"folder": f, "n": len(rs), "tok_s": median(known("output_tok_s")) if known("output_tok_s") else None,
                    "ttft": median(known("ttft_s")) if known("ttft_s") else None,
                    "total": median(ecdf[f]) if ecdf[f] else None})
    return out, ecdf


def payload(store, rows, summary, baseline=None):
    folders = sorted({r["folder"] for r in rows})
    names = st.labels(store, folders)
    folders.sort(key=lambda f: (names[f]["model"], names[f]["version"], f))
    scores = st.per_question(rows)
    over = st.overall(scores, folders)
    sp, ecdf = speed(rows, folders)
    accs = {o["folder"]: o["acc"] for o in over}
    points = [{"folder": s["folder"], "acc": accs[s["folder"]], "tok_s": s["tok_s"]} for s in sp
              if s["tok_s"] is not None and accs[s["folder"]] is not None]
    named = [f for f in folders if names[f]["model"] == baseline]
    base = baseline if baseline in folders else (named[-1] if named else None if baseline else
                                                 (folders[0] if folders else None))
    if baseline and base is None:  # never compare against a stand-in the reader did not choose
        print(f"Baseline {baseline} has no results here; the dashboard shows no paired differences", flush=True)
    status = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["phase"] == "attempts":
            key = r["status"] if r["status"] != "ok" else ("正確" if r["correct"] else "錯誤" if r["correct"] is not None
                                                           else "未計分")
            status[r["folder"]][key] += 1
    return {"generated": time.strftime("%Y-%m-%d %H:%M"), "baseline": base,
            "models": [{"folder": f, **{k: names[f][k] for k in ("label", "model", "version", "gpu", "settings")}}
                       for f in folders],
            "table": summary["summary"], "overall": over, "speed": sp, "pareto": st.pareto(points),
            "heat": heat(rows, folders), "paired": st.paired(scores, folders, base) if base else [],
            "ecdf": ecdf, "status": {f: dict(v) for f, v in status.items()}, "matrix": st.matrix(scores, folders, {r["uid"] for r in rows if r["phase"] == "attempts"})}


def render(info):
    html, *scripts = [(data.ROOT / "bench" / p).read_text(encoding="utf-8") for p in PARTS]
    blob = json.dumps(info, ensure_ascii=False).replace("</", "<\\/")
    code = "\n".join(scripts)
    html = html.replace("/*CODE*/", code.replace("</script", "<\\/script"), 1)
    return html.replace("/*DATA*/", blob, 1)


def page(store, rows, summary, baseline=None):
    return render(payload(store, rows, summary, baseline))
