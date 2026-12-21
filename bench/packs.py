"""Versioned question packs (kept on Drive or in the repo) and the suite list a config selects."""
import hashlib
import os
import random
from pathlib import Path

from . import data

AGENT_HARNESS = "opencode-2.5.1"  # a new harness version re-runs the agent tasks, nothing else
GRADERS = {"exact", "number", "json", "regex", "choice", "math", "int", "exact_norm", "ifeval", "ifbench", "code", "agent"}


def root_of(cfg):
    value = os.environ.get("BENCH_SUITE_ROOT") or cfg.get("suite_root") or "suites/packs"
    path = Path(value).expanduser()
    return path if path.is_absolute() else data.ROOT / path


def load_pack(folder):
    folder = Path(folder)
    meta = data.load(folder / "pack.json")
    raw = (folder / "questions.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["questions_sha256"]:
        raise ValueError(f"{folder}: questions.jsonl does not match pack.json; rebuild the pack")
    rows = data.jsonl(folder / "questions.jsonl")
    for q in rows:
        data.ident(q["id"])
        if not isinstance(q.get("prompt"), str) or not q["prompt"].strip():
            raise ValueError(f"{folder}: question {q['id']} has no prompt")
        if q["grader"]["kind"] not in GRADERS:
            raise ValueError(f"{folder}: question {q['id']} uses unknown grader {q['grader']['kind']}")
    for rel, sha in meta.get("assets", {}).items():
        if hashlib.sha256((folder / rel).read_bytes()).hexdigest() != sha:
            raise ValueError(f"{folder}: asset {rel} does not match pack.json")
    if len({q["id"] for q in rows}) != len(rows) or len(rows) != meta["count"]:
        raise ValueError(f"{folder}: duplicate IDs or a count that differs from pack.json")
    return meta, rows


def select(rows, spec):
    rows = [q for q in rows if not spec.get("categories") or q.get("category") in spec["categories"]]
    take = spec.get("take")
    if take and take < len(rows):
        # Stratified by category so a small take still covers every category.
        rng = random.Random(spec.get("seed", 42))
        groups = {}
        for q in rows:
            groups.setdefault(q.get("category", ""), []).append(q)
        for g in groups.values():
            rng.shuffle(g)
        picked, order = [], sorted(groups)
        while len(picked) < take:
            for name in order:
                if groups[name] and len(picked) < take:
                    picked.append(groups[name].pop())
        rows = sorted(picked, key=lambda q: q["id"])
    return rows


def prompt_key(q):
    """What an answer depends on; an agent task also depends on its files and check command."""
    g = q["grader"]
    if g["kind"] != "agent":
        return data.digest(q["prompt"])
    return data.digest([q["prompt"], g["files_sha256"], g["check"], g.get("max_steps", 30), AGENT_HARNESS])


def questions(cfg):
    """All selected questions, each with a unique uid "pack/version/id" and its repeat count."""
    out = {}
    for spec in cfg["suites"]:
        folder = root_of(cfg) / spec["pack"] if "pack" in spec else data.ROOT / spec["repo"]
        meta, rows = load_pack(folder)
        for q in select(rows, spec):
            uid = f"{meta['name']}/{meta['version']}/{q['id']}"
            if "__" in uid or uid.count("/") != 2:  # attempt files join the parts with "__"
                raise ValueError(f"{uid}: pack names, versions and ids may not contain '/' or '__'")
            for key in ("tests", "files"):  # assets of code and agent questions
                if key in q["grader"]:
                    q = {**q, "grader": {**q["grader"], f"{key}_path": str(folder / q["grader"][key])}}
            out[uid] = {**q, "uid": uid, "benchmark": meta["name"], "license": meta.get("license"),
                        "repeats": spec.get("repeats", q.get("repeats", 1)),
                        "prompt_sha256": prompt_key(q)}
    if not out:
        raise ValueError("The config selects no questions")
    return out


def write_pack(folder, name, version, rows, assets=None, **meta):
    """Used by pack builders: write questions.jsonl (and assets) with a pack.json pinning their hashes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for rel, blob in (assets or {}).items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(blob)
    if assets:
        meta["assets"] = {rel: hashlib.sha256(blob).hexdigest() for rel, blob in assets.items()}
    raw = "".join(data.canonical(r) + "\n" for r in rows).encode()
    (folder / "questions.jsonl").write_bytes(raw)
    data.save(folder / "pack.json", {"name": name, "version": version, "count": len(rows),
                                     "questions_sha256": hashlib.sha256(raw).hexdigest(), **meta})
    return folder


def attempt_name(uid, repeat):
    return uid.replace("/", "__") + f"__r{repeat}.json"


def speed_sample(qs, n, seed=42):
    """The fixed subset timed at concurrency 1: the same uids for every model, ranked by hash so
    adding questions only swaps in new picks and keeps most earlier ones."""
    return sorted(sorted(qs, key=lambda u: data.digest([seed, u]))[:n])
