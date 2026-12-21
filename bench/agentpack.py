"""Build agent (workspace) packs: from task folders, or from Aider's polyglot benchmark (Python exercises).

python -m bench.agentpack dir suites/src/agentic-core --out suites/packs
python -m bench.agentpack polyglot --out /content/drive/MyDrive/LLMBench/suites
A task folder holds task.json ({"category", "check", "max_steps"}), prompt.md, workspace/ and hidden/.
Hidden files are written over the workspace after the episode, then `check` runs in the sandbox.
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

from . import agentcheck, packrows, packs

POLYGLOT = ("Aider-AI/polyglot-benchmark", "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f")
POLYGLOT_PROMPT = """{instructions}

Implement the solution in `{solution}` (keep its names and signatures). Use only the Python standard library.
The tests are in `{test}`; run them with `python -m pytest -q {test}`. They are restored before grading,
so editing them does not help."""


def tree(root):
    root = Path(root)
    return {str(p.relative_to(root)): p.read_text(encoding="utf-8") for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def question(qid, category, prompt, workspace, hidden, check, max_steps=30):
    if not agentcheck.PYTEST.match(check):
        raise ValueError(f"{qid}: check must start with 'python -m pytest' (its JUnit report decides the verdict)")
    raw = json.dumps({"workspace": workspace, "hidden": hidden}, sort_keys=True).encode()
    blob = gzip.compress(raw, mtime=0)
    rel = f"tasks/{packrows.safe_id(qid)}.json.gz"
    # Hash the uncompressed files: gzip bytes differ between zlib builds, the task does not.
    grader = {"kind": "agent", "files": rel, "files_sha256": hashlib.sha256(raw).hexdigest(), "check": check,
              "max_steps": max_steps}
    return {"id": packrows.safe_id(qid), "category": category, "prompt": prompt, "grader": grader}, {rel: blob}


def from_dir(src, out, name=None, version="v1", license_="original tasks written for this repo", take=None):
    src = Path(src)
    rows, assets = [], {}
    for task in sorted(p for p in src.iterdir() if (p / "task.json").exists())[:take]:
        meta = json.loads((task / "task.json").read_text(encoding="utf-8"))
        q, files = question(task.name, meta["category"], (task / "prompt.md").read_text(encoding="utf-8").strip(),
                            tree(task / "workspace"), tree(task / "hidden"), meta["check"],
                            meta.get("max_steps", 30))
        rows.append(q)
        assets.update(files)
    folder = Path(out) / (name or src.name) / version
    packs.write_pack(folder, name or src.name, version, rows, assets, license=license_, source=str(src))
    print(f"{folder}: {len(rows)} tasks")
    return folder


def exercise(folder):
    """One Exercism-style Python exercise folder -> (question, assets) or None."""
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
    return question(f"python-{folder.name}", "python", prompt, files, {test: files[test]},
                    f"python -m pytest -q -p no:cacheprovider {test}", 20)


def polyglot(out, archive=None, take=None, seed=42):
    repo, commit = POLYGLOT
    if archive is None:
        with urlopen(f"https://codeload.github.com/{repo}/tar.gz/{commit}", timeout=120) as response:
            archive = response.read()
    rows, assets = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            tar.extractall(tmp, filter="data")  # data only: nothing from the archive is executed here
        base = next(Path(tmp).iterdir()) / "python" / "exercises" / "practice"
        for folder in sorted(p for p in base.iterdir() if (p / ".meta" / "config.json").exists()):
            made = exercise(folder)
            if made:
                rows.append(made[0])
                assets.update(made[1])
    picked = packs.select(rows, {"take": take, "seed": seed})
    keep = {q["grader"]["files"] for q in picked}
    folder = Path(out) / "aider-polyglot-python" / "v1"
    packs.write_pack(folder, "aider-polyglot-python", "v1", picked, {k: v for k, v in assets.items() if k in keep},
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
