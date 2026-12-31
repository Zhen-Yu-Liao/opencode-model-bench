"""Final scores of a locked experiment, from one or more stores: python -m bench.reproduce score.

A question counts once per model (the newest answer that is not an infrastructure failure). Not finishing is a wrong
answer: a direct answer cut at the output limit, or an agent task still running at its time limit, even if what it left
behind would pass. The one exception is a task the model had handed in while the tool only waited for a background
command. Answers without a verdict (missing, or no grader installed) are listed and never silently counted as wrong.
"""
import itertools
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

from . import scoring

SAME = {"zebralogic-extreme": "zebralogic"}  # one kind of question, drawn in two rounds


def kind_of(q):
    """The line of the scorecard a question counts in; a Chinese pack mixes several kinds."""
    name = q["benchmark"]
    return q["category"] if name.startswith("zh-") else SAME.get(name, name)


def handed_in(answer):
    steps = answer.get("transcript") or []
    steps = json.loads(steps) if isinstance(steps, str) else steps
    return bool(steps) and steps[-1].get("type") == "background_wait"


def verdict(q, row, cap=None):
    """True, False, or None when the answer could not be graded."""
    if row["correct"] is None:
        return None
    if q["grader"]["kind"] == "agent":
        return bool(row["correct"]) and (row["status"] != "timeout" or handed_in(row))
    return bool(row["correct"]) and (cap is None or (row.get("completion_tokens") or 0) <= cap)


def newest(stores, qs):
    """{model: {uid: row}} over all stores and version folders."""
    out = defaultdict(dict)
    for store in stores:
        for row in scoring.collect(store, qs):
            if row["phase"] != "attempts" or row["correct"] is None and row["uid"] in out[row["model"]]:
                continue
            old = out[row["model"]].get(row["uid"])
            if old is None or old["correct"] is None or row["finished_unix"] > old["finished_unix"]:
                out[row["model"]][row["uid"]] = row
    return dict(out)


def score(rows, qs, lock, cap=None):
    """Counts for one model: all questions (full) and the discriminating ones (main)."""
    got = {u: verdict(qs[u], r, cap) for u, r in rows.items() if u in lock}
    result = {"missing": sorted(set(lock) - set(got)), "ungraded": sorted(u for u, v in got.items() if v is None)}
    for part in ("full", "main"):
        uids = [u for u, x in lock.items() if part == "full" or x["main"]]
        ok, n = Counter(), Counter()
        for u in uids:
            kind = kind_of(qs[u])
            n[kind] += 1
            ok[kind] += got.get(u) is True
        result[part] = {"correct": sum(ok.values()), "of": len(uids), "by_kind": {k: [ok[k], n[k]] for k in sorted(n)}}
    return result, got


def mcnemar(a, b, uids):
    """Exact paired test on the questions both models have a verdict for: (only a right, only b right, p)."""
    both = [u for u in uids if a.get(u) is not None and b.get(u) is not None]
    x = sum(a[u] and not b[u] for u in both)
    y = sum(b[u] and not a[u] for u in both)
    tail = sum(comb(x + y, j) for j in range(min(x, y) + 1)) / 2 ** (x + y)
    return x, y, min(1.0, 2 * tail)


def table(scores, part):
    models = list(scores)
    lines = ["| | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
    total = next(iter(scores.values()))[part]
    lines.append(f"| **總分（{total['of']}）** | " + " | ".join(f"**{scores[m][part]['correct']}**" for m in models) + " |")
    for kind, (_, n) in total["by_kind"].items():
        lines.append(f"| {kind}（{n}） | " + " | ".join(str(scores[m][part]["by_kind"][kind][0]) for m in models) + " |")
    return lines


def write(stores, qs, lock, out, cap=None):
    rows = newest(stores, qs)
    if not rows:
        raise ValueError("no answers to score in " + ", ".join(map(str, stores)))
    scores, got = {}, {}
    for model in sorted(rows):
        scores[model], got[model] = score(rows[model], qs, lock, cap)
    pairs = [{"a": a, "b": b, **dict(zip(("only_a", "only_b", "p"), mcnemar(got[a], got[b], lock), strict=True))}
             for a, b in itertools.combinations(sorted(rows), 2)]
    text = [f"# 成績（{'輸出上限 ' + format(cap, ',') if cap else '不另設輸出上限'}）", "", *table(scores, "full"), ""]
    if not all(x["main"] for x in lock.values()):
        text += ["只算「有鑑別度」的題目：", "", *table(scores, "main"), ""]
    text += ["兩兩配對比較（全部題目，精確 McNemar 檢定）：", "",
            "| A | B | 只有 A 對 | 只有 B 對 | p |", "|---|---|---|---|---|"]
    text += [f"| {p['a']} | {p['b']} | {p['only_a']} | {p['only_b']} | {p['p']:.3f} |" for p in pairs]
    for m, s in scores.items():
        if s["missing"] or s["ungraded"]:
            text += ["", f"注意：{m} 有 {len(s['missing'])} 題沒有答案、{len(s['ungraded'])} 題無法評分，分數還不完整。"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scorecard.json").write_text(json.dumps({"cap": cap, "models": scores, "pairs": pairs}, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    (out / "scorecard.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text), flush=True)
    return scores
