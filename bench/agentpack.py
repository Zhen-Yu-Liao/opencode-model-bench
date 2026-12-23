"""Build agent (workspace) packs: from task folders, or from Aider's polyglot benchmark (Python exercises).

python -m bench.agentpack dir suites/src/agentic-core --out suites/packs
python -m bench.agentpack polyglot --out /content/drive/MyDrive/LLMBench/suites
A task folder holds task.json ({"category", "checks", "remote", "max_steps"}), prompt.md, workspace/ and hidden/.
After the episode the hidden `checks` (pytest files) run with pytest in a check process the model's code cannot reach
(agentcheck.py); the `remote` modules (the solution) are imported there only through a separate process.
"""
import argparse
import gzip
import hashlib
import io
import json
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

from . import agent, agentcheck, packrows, packs, sandbox

POLYGLOT = ("Aider-AI/polyglot-benchmark", "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f")
VERSION = "v2"  # v2: graded by the isolated check process instead of pytest in the solution's own process
POLYGLOT_PROMPT = """{instructions}

Implement the solution in `{solution}` (keep its names and signatures). Use only the Python standard library.
The tests are in `{test}`; run them with `python -m pytest -q {test}`. They are restored before grading,
so editing them does not help."""


def tree(root):
    root = Path(root)
    return {str(p.relative_to(root)): p.read_text(encoding="utf-8") for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def question(qid, category, prompt, workspace, hidden, tests, remote=(), max_steps=30):
    try:
        agentcheck.validate(tests, remote, hidden)
    except ValueError as exc:
        raise ValueError(f"{qid}: {exc}") from None
    raw = json.dumps({"workspace": workspace, "hidden": hidden}, sort_keys=True).encode()
    blob = gzip.compress(raw, mtime=0)
    rel = f"tasks/{packrows.safe_id(qid)}.json.gz"
    # Hash the uncompressed files: gzip bytes differ between zlib builds, the task does not.
    grader = {"kind": "agent", "files": rel, "files_sha256": hashlib.sha256(raw).hexdigest(),
              "checks": list(tests), "remote": list(remote), "max_steps": max_steps}
    return {"id": packrows.safe_id(qid), "category": category, "prompt": prompt, "grader": grader}, {rel: blob}


def from_dir(src, out, name=None, version=VERSION, license_="original tasks written for this repo", take=None):
    src = Path(src)
    rows, assets = [], {}
    for task in sorted(p for p in src.iterdir() if (p / "task.json").exists())[:take]:
        meta = json.loads((task / "task.json").read_text(encoding="utf-8"))
        q, files = question(task.name, meta["category"], (task / "prompt.md").read_text(encoding="utf-8").strip(),
                            tree(task / "workspace"), tree(task / "hidden"), meta["checks"],
                            meta.get("remote", []), meta.get("max_steps", 30))
        rows.append(q)
        assets.update(files)
    folder = Path(out) / (name or src.name) / version
    packs.write_pack(folder, name or src.name, version, rows, assets, license=license_, source=str(src))
    print(f"{folder}: {len(rows)} tasks")
    return folder


def exercise(folder):
    """One Exercism-style Python exercise folder -> ((question, assets), reference solution) or None."""
    cfg = json.loads((folder / ".meta" / "config.json").read_text(encoding="utf-8"))["files"]
    if len(cfg.get("solution", [])) != 1 or len(cfg.get("test", [])) != 1:
        return None
    solution, test = cfg["solution"][0], cfg["test"][0]
    docs = folder / ".docs"
    text = "\n\n".join(p.read_text(encoding="utf-8").strip() for p in
                       [docs / "introduction.md", docs / "instructions.md", docs / "instructions.append.md"] if p.exists())
    files = {solution: (folder / solution).read_text(encoding="utf-8"),
             test: (folder / test).read_text(encoding="utf-8")}
    prompt = POLYGLOT_PROMPT.format(instructions=text, solution=solution, test=test)
    made = question(f"python-{folder.name}", "python", prompt, files, {test: files[test]}, [test],
                    [Path(solution).stem], 20)
    example = folder / ".meta" / "example.py"
    return made, example.read_text(encoding="utf-8") if example.exists() else None


def reference_passes(made, example):
    """Keep an exercise only if its reference solution passes the isolated check and the starting stub fails it."""
    (row, assets), results = made, []
    tree = json.loads(gzip.decompress(next(iter(assets.values()))))
    solution = row["grader"]["remote"][0] + ".py"
    for code in (example, tree["workspace"][solution]):
        with sandbox.workdir() as work:
            agent.write_tree(work, {**tree["workspace"], solution: code})
            results.append(agentcheck.check(work, row["grader"], tree)[0])
    return example is not None and results == [True, False]


def polyglot(out, archive=None, take=None, seed=42, verify=True):
    repo, commit = POLYGLOT
    if verify and (reach := sandbox.probe()):  # each exercise's reference solution runs in the sandbox
        raise RuntimeError("building this pack checks every exercise in the sandbox, which is not usable here: "
                           + ", ".join(reach))
    if archive is None:
        with urlopen(f"https://codeload.github.com/{repo}/tar.gz/{commit}", timeout=120) as response:
            archive = response.read()
    rows, assets = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            tar.extractall(tmp, filter="data")  # data only: nothing from the archive is executed here
        base = next(Path(tmp).iterdir()) / "python" / "exercises" / "practice"
        for folder in sorted(p for p in base.iterdir() if (p / ".meta" / "config.json").exists()):
            made, example = exercise(folder) or (None, None)
            if made and (not verify or reference_passes(made, example)):
                rows.append(made[0])
                assets.update(made[1])
            elif made:
                print(f"left out {folder.name}: its reference solution does not pass the isolated check")
    picked = packs.select(rows, {"take": take, "seed": seed})
    keep = {q["grader"]["files"] for q in picked}
    folder = Path(out) / "aider-polyglot-python" / VERSION
    packs.write_pack(folder, "aider-polyglot-python", VERSION, picked, {k: v for k, v in assets.items() if k in keep},
                     license="Exercism exercises (MIT), selected by Aider's polyglot benchmark",
                     source=f"https://github.com/{repo}", revision=commit, available=len(rows))
    print(f"{folder}: {len(picked)} of {len(rows)} exercises")
    return folder


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("source", help="'polyglot' or a folder of task folders")
    cli.add_argument("--out", required=True)
    cli.add_argument("--take", type=int)
    a = cli.parse_args()
    polyglot(a.out, take=a.take) if a.source == "polyglot" else from_dir(a.source, a.out, take=a.take)


if __name__ == "__main__":
    main()
