"""Versioned question packs (kept on Drive or in the repo) and the suite list a config selects."""
import hashlib
import os
import random
import shutil
from pathlib import Path

from . import data, lock

AGENT_HARNESS = "opencode-2.5.1"  # a new harness version re-runs the agent tasks, nothing else
GRADERS = {"exact", "number", "json", "regex", "choice", "math", "int", "exact_norm", "ifeval", "ifbench", "code", "agent", "zebra", "bbeh", "zh"}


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
        return data.digest([q["prompt"], [i["sha256"] for i in q["images"]]]) if q.get("images") else data.digest(q["prompt"])
    return data.digest([q["prompt"], g["files_sha256"], g.get("checks"), g.get("remote"), g.get("max_steps", 30),
                        AGENT_HARNESS])


def questions(cfg):
    """All selected questions, each with a unique uid "pack/version/id" and its repeat count."""
    out = {}
    for spec in cfg["suites"]:
        folder = root_of(cfg) / spec["pack"] if "pack" in spec else data.ROOT / spec["repo"]
        meta, rows = load_pack(folder)
        for q in select(rows, spec):
            uid = f"{data.ident(meta['name'])}/{data.ident(str(meta['version']))}/{q['id']}"
            if "__" in uid:  # attempt files join the parts with "__"
                raise ValueError(f"{uid}: pack names, versions and ids may not contain '__'")
            if uid in out:  # a second suite entry would silently replace the first one's settings
                raise ValueError(f"{uid} is selected by two suite entries; list each question once")
            repeats = spec.get("repeats", q.get("repeats", 1))
            if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
                raise ValueError(f"{uid}: repeats must be a whole number of at least 1, not {repeats!r}")
            for key in ("tests", "files"):  # assets of code and agent questions
                if key in q["grader"]:
                    q = {**q, "grader": {**q["grader"], f"{key}_path": str(folder / q["grader"][key])}}
            if q.get("images"):  # [{"file", "sha256"}]: the prompt marks each one's place as <image N>
                q = {**q, "images": [{**i, "path": str(folder / i["file"])} for i in q["images"]]}
            out[uid] = {**q, "uid": uid, "benchmark": meta["name"], "license": meta.get("license"),
                        "repeats": repeats, "prompt_sha256": prompt_key(q)}
    out = lock.locked(out, cfg["questions"]) if cfg.get("questions") else out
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
    staged = folder / ".questions.jsonl.new", folder / ".pack.json.new"
    staged[0].write_bytes(raw)  # both files are complete before either replaces the old pack
    data.save(staged[1], {"name": name, "version": version, "count": len(rows),
                          "questions_sha256": hashlib.sha256(raw).hexdigest(), **meta})
    old, backup = folder / "questions.jsonl", folder / ".questions.jsonl.old"
    if old.exists():
        shutil.copy2(old, backup)  # kept until the new pack.json is in place
    os.replace(staged[0], old)
    try:
        os.replace(staged[1], folder / "pack.json")
    except OSError:
        if backup.exists():
            os.replace(backup, old)  # the old questions match the old pack.json again
        raise
    backup.unlink(missing_ok=True)
    return folder


def attempt_name(uid, repeat):
    return uid.replace("/", "__") + f"__r{repeat}.json"


def sample_of(cfg, qs):
    """The speed sample a config asks for (default 20 single-turn questions); runs and reports both use it."""
    n = cfg.get("speed_sample", 20)
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError(f"speed_sample must be a whole number of at least 0, not {n!r}")
    single = [u for u, q in qs.items() if q.get("grader", {}).get("kind") != "agent"]  # timing is single-turn only
    return speed_sample(single, n, cfg.get("seed", 42))


def speed_sample(qs, n, seed=42):
    """The fixed subset timed at concurrency 1: the same uids for every model, ranked by hash so
    adding questions only swaps in new picks and keeps most earlier ones."""
    return sorted(sorted(qs, key=lambda u: data.digest([seed, u]))[:n])
