"""Move trusted owner-provided case inputs into a private, non-executable inventory."""
import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from . import data
from .a100 import CONFIG

PREFIX = "qwen38benchmark"
MODES = {
    "closed_book": "ready",
    "vision": "image_adapter_required",
    "read_only": "image_and_read_workspace_required",
    "python_workspace": "isolated_file_workspace_required",
    "coding_workspace": "isolated_code_workspace_required",
    "function_calling": "local_tool_trace_adapter_required",
}
def logic_rubric(reference):
    sections = re.split(r"^## ", reference, flags=re.M)
    required = {"easy": ["FAIL", "PASS"], "hard": ["COUNT", "SMALLEST"]}
    out = {}
    for section in sections[1:]:
        level = section.splitlines()[0].split()[-1].casefold()
        if level in required:
            fields = dict(re.findall(r"^- `([A-Z]+): ([^`]+)`", section, re.M))
            if list(fields) != required[level]:
                raise ValueError(f"Ambiguous reference fields: {level}")
        elif level == "medium":
            fields = {lot: f"{tester},{mode}" for lot, tester, mode in re.findall(
                r"^\| (L[1-4]) \| (K[1-4]) \| ([a-z]+) \|$", section, re.M)}
            if list(fields) != ["L1", "L2", "L3", "L4"]:
                raise ValueError("Incomplete medium reference table")
        else:
            continue
        out[level] = {"fields": fields, "max_sentences": 2 if level == "easy" else 3,
                      "partial": level == "hard"}
    if set(out) != {"easy", "medium", "hard"}:
        raise ValueError("Incomplete Task 1 reference")
    return out


def archive_path(value):
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or "\\" in value or ".." in path.parts:
        raise ValueError(f"Invalid archive member path: {value!r}")
    return path.as_posix()


def collect(archive, out):
    files, inventory, ready = {}, [], []
    with ZipFile(archive) as z:
        listings = {x.filename: x for x in z.infolist()}
        if len(listings) != len(z.infolist()):
            raise ValueError("ZIP contains duplicate member names")

        def take(task, part, role):
            key = archive_path(part)
            entry = listings[f"{PREFIX}/{task}/{key}"]
            if entry.file_size > 32 * 1024**2:
                raise ValueError(f"Oversized ZIP benchmark input: {key}")
            raw = z.read(entry)
            dest = f"{role}/{task}/{key}"
            files[dest] = raw
            return {"path": dest, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}, raw

        for i in range(1, 11):
            task = f"task{i}"
            _, b = take(task, "task.json", "evaluator")
            spec = json.loads(b)
            if spec["task_id"] != i:
                raise ValueError(f"Unexpected task ID: {task}")
            for name in ("reference.md", "evaluation.json", "題目說明.md",
                         "evaluate.py", "check.py", "docs/case.json"):
                if f"{PREFIX}/{task}/{name}" in listings:
                    take(task, name, "evaluator")
            rubric = logic_rubric(files["evaluator/task1/reference.md"].decode("utf-8")) if i == 1 else {}
            for case in spec["cases"]:
                case_id = data.ident(f"legacy-{task}-{case['id']}")
                mode = spec["tool_mode"]
                state = "staged_session_required" if "turns" in case else MODES[mode]
                turns = []
                for turn in case.get("turns", [case]):
                    prompt_file, prompt = take(task, turn["prompt"], "candidate")
                    attachments = [take(task, path, "candidate")[0] for path in turn["attachments"]]
                    turns.append({"id": turn["id"], "prompt_file": prompt_file,
                                  "attachments": attachments})
                entry = {"id": case_id, "title": case["title"], "mode": mode, "state": state,
                         "case_id_original": case["id"], "task": i, "turns": turns,
                         "required_outputs": spec["required_outputs"],
                         "mutable_paths": spec.get("mutable_paths", []),
                         "timeout_seconds": spec["timeout_seconds"],
                         "reference_file": f"evaluator/{task}/reference.md"}
                inventory.append(entry)
                if state == "ready":
                    if i != 1 or case["id"] not in rubric or turns[0]["attachments"]:
                        raise ValueError(f"Closed-book case has no vetted grader: {case_id}")
                    ready.append({"id": case_id, "family": "logic", "source": "qwen38-legacy-task1-v1",
                                  "prompt": prompt.decode("utf-8"), "grader": {
                                      "kind": "legacy_fields", **rubric[case["id"]]}})

    if len({x["id"] for x in inventory}) != 15 or len(ready) != 3:
        raise ValueError("Expected exactly 15 known cases, including three closed-book cases")
    for rel, raw in files.items():
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    with Path(archive).open("rb") as source:
        source_sha = hashlib.file_digest(source, "sha256").hexdigest()
    data.save(out / "inventory.json", {"source_sha256": source_sha, "cases": inventory,
              "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}})
    suite = out / "task1.jsonl"
    suite.write_text("".join(data.canonical(t) + "\n" for t in ready), encoding="utf-8")
    base = (data.ROOT / CONFIG).resolve()
    cfg = data.load(base)
    cfg.update(suite=str(suite), max_attempts=len(ready)*len(cfg["models"]), timeout_s=900)
    cfg["models"] = {k: str(base.parent / v) for k, v in cfg["models"].items()}
    data.save(out / "experiment.task1.a100.json", cfg)
    return inventory, len(files)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--zip", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True, help="new private directory outside the repo")
    args = cli.parse_args()
    out = args.out.expanduser().resolve()
    if out.is_relative_to(data.ROOT) or out.exists():
        cli.error("--out must be a new private directory outside the repo")
    cases, files = collect(args.zip, out)
    print(f"Imported {len(cases)} cases in {files} source files; 3 closed-book cases ready.")
    print(out / "experiment.task1.a100.json")


if __name__ == "__main__":
    main()
