"""Numbers behind the evaluation dashboard. Holds ids, scores and timings only, never prompts or answers."""
import hashlib
import hmac
import random
import secrets
from collections import defaultdict
from statistics import mean

from . import data

TAG_KEY = secrets.token_bytes(16)  # per report run: tags tell versions apart but cannot confirm a guessed prompt


def flat(settings, prefix=""):
    out = {}
    for k, v in settings.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        elif k == "system_prompt" and v:  # the text stays private; versions are still told apart
            out[f"{prefix}{k}"] = "#" + hmac.new(TAG_KEY, str(v).encode(), hashlib.sha256).hexdigest()[:8]
        else:
            out[f"{prefix}{k}"] = v
    return out


def labels(store, folders):
    """Name each result folder; versions of one model are told apart by the settings that differ."""
    info = {}
    for name in folders:
        path = store / "results" / name / "model.json"
        m = data.load(path) if path.exists() else {"id": name, "version": 0, "settings": {}}
        gpu = m.get("gpu") or name.removeprefix(m["id"] + "_").rsplit("_v", 1)[0]
        info[name] = {"model": m["id"], "version": m["version"], "gpu": gpu, "settings": flat(m["settings"])}
    by_model = defaultdict(list)
    for name, i in info.items():
        by_model[i["model"]].append(name)
    out = {}
    for model, names in by_model.items():
        names.sort(key=lambda n: (info[n]["version"], n))
        keys = sorted({k for n in names for k in info[n]["settings"]})
        differ = [k for k in keys if len({repr(info[n]["settings"].get(k)) for n in names}) > 1]
        gpus = len({info[n]["gpu"] for n in names}) > 1
        for n in names:
            i = info[n]
            text = model + (f" v{i['version']}" if len({info[x]["version"] for x in names}) > 1 else "")
            notes = [f"{k}={i['settings'].get(k, '預設')}" for k in differ if k.split(".")[0] != "vllm_args"]
            notes += [i["gpu"]] if gpus else []
            out[n] = {**i, "label": text + (f"（{', '.join(notes)}）" if notes else "")}
    return out


def per_question(rows):
    """{(folder, uid): mean correctness over repeats}, scored attempts only."""
    groups = defaultdict(list)
    for r in rows:
        if r["phase"] == "attempts" and r["correct"] is not None:
            groups[(r["folder"], r["uid"])].append(float(r["correct"]))
    return {k: mean(v) for k, v in groups.items()}


def macro(scores, folder, by_bench, picks=None):
    """Mean over benchmarks of the mean over that benchmark's questions."""
    means = []
    for bench, uids in by_bench.items():
        chosen = picks[bench] if picks else uids
        vals = [scores[(folder, u)] for u in chosen if (folder, u) in scores]
        if vals:
            means.append(mean(vals))
    return mean(means) if means else None


def bootstrap(stat, by_bench, n=1000, seed=0):
    """95% interval of stat(picks) when questions are resampled within each benchmark."""
    rng, values = random.Random(seed), []
    for _ in range(n):
        picks = {b: [rng.choice(u) for _ in u] for b, u in by_bench.items() if u}
        v = stat(picks)
        if v is not None:
            values.append(v)
    if not values:
        return None
    values.sort()
    return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]]


def benches_of(scores, folders):
    by_bench = defaultdict(set)
    for f, uid in scores:
        if f in folders:
            by_bench[uid.split("/")[0]].add(uid)
    return {b: sorted(u) for b, u in sorted(by_bench.items())}


def overall(scores, folders):
    """Macro accuracy over every benchmark any folder was scored on; None for a folder missing one of them,
    since an average over fewer benchmarks is not comparable. The interval resamples the folder's own questions."""
    out = []
    for f in folders:
        own = {b: [u for u in uids if (f, u) in scores] for b, uids in benches_of(scores, folders).items()}
        missing = sorted(b for b, uids in own.items() if not uids)
        out.append({"folder": f, "acc": None if missing else macro(scores, f, own), "missing": missing,
                    "ci": None if missing else bootstrap(lambda p, f=f, own=own: macro(scores, f, own, p), own, n=400)})
    return out


def paired(scores, folders, baseline):
    """Per benchmark and overall: folder minus baseline on the questions both answered."""
    out = []
    for f in folders:
        if f == baseline:
            continue
        both = {k[1] for k in scores if k[0] == f} & {k[1] for k in scores if k[0] == baseline}
        by_bench = defaultdict(list)
        for uid in sorted(both):
            by_bench[uid.split("/")[0]].append(uid)
        diff = {(f, u): scores[(f, u)] - scores[(baseline, u)] for u in both}
        for bench, uids in [*sorted(by_bench.items()), ("整體（各題組平均）", None)]:
            sub = {bench: uids} if uids else dict(by_bench)
            if not sub:
                continue
            ci = bootstrap(lambda p: macro(diff, f, sub, p), sub, n=600)
            out.append({"folder": f, "bench": bench, "diff": macro(diff, f, sub), "ci": ci,
                        "n": sum(len(u) for u in sub.values())})
    return out


def pareto(points):
    """Folders not beaten on both accuracy and speed by another folder."""
    front = []
    for p in points:
        if not any(q["acc"] >= p["acc"] and q["tok_s"] >= p["tok_s"] and (q["acc"], q["tok_s"]) != (p["acc"], p["tok_s"])
                   for q in points):
            front.append(p["folder"])
    return front


def matrix(scores, folders, selected=()):
    """Per benchmark: question ids (version/id) and, per folder, its mean correctness or None if unscored.
    `selected` adds questions nobody was scored on, so they show as unscored rather than vanish."""
    by_bench = defaultdict(set)
    for u in [*selected, *(uid for f, uid in scores if f in folders)]:
        by_bench[u.split("/")[0]].add(u)
    out = {}
    for bench, uids in sorted((b, sorted(u)) for b, u in by_bench.items()):
        out[bench] = {"ids": [u.split("/", 1)[-1] for u in uids],
                      "cells": {f: [scores.get((f, u)) for u in uids] for f in folders}}
    return out
