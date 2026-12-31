"""The 240 Traditional Chinese questions (experiments/zh-240): two private packages with questions, answers and graders.

Their sources forbid publishing some of the questions, so this repository holds only names and hashes. A package is taken
from a folder (--packages) or read from Google Drive, and used only if its SHA-256 is the one in experiment.json.
"""
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from . import data, drive, packs, saved, sources, taskimages

SINGLE, AGENT = "zh-single-96", "zh-agent-144"


def fetch(cfg, home, folder=None):
    """Get and unpack the packages of the selected packs; {pack name: folder}, empty for a public experiment."""
    out = {}
    for spec in cfg.get("packages", []):
        if any(s["pack"].split("/")[0] == spec["pack"] for s in cfg["suites"]):
            out[spec["pack"]] = one(spec, home / "packages", folder)
    return out


def one(spec, store, folder):
    ready = store / spec["sha256"][:16]  # a new version of a package never mixes with an old one
    inside = ready / Path(spec["file"]).stem
    if inside.is_dir():
        return inside
    store.mkdir(parents=True, exist_ok=True)
    archive = store / (spec["sha256"][:16] + ".zip")
    if folder:
        shutil.copyfile(Path(folder) / spec["file"], archive)
    else:
        drive.download(spec["file"], spec["sha256"], archive)
    if sources.sha256(archive) != spec["sha256"]:
        archive.unlink()
        raise ValueError(f"{spec['file']} is not the version this experiment uses")
    staged = store / (ready.name + ".part")
    shutil.rmtree(staged, ignore_errors=True)
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            path = Path(z.extract(item, staged))
            if path.is_file() and item.external_attr >> 16:  # extract() forgets which scripts are executable
                path.chmod((item.external_attr >> 16) & 0o777)
    staged.rename(ready)
    archive.unlink()
    print("完成", spec["file"], flush=True)
    return inside


def script(folder, name, *args):
    subprocess.run([sys.executable, str(folder / name), *map(str, args)], check=True, cwd=data.ROOT)


def images(folder, home, locked, packages=None):
    """The machines of these agent tasks: the kept ones are fetched, any other is built by the package's own script."""
    ids = {u.split("/")[2] for u in locked["questions"] if u.startswith(AGENT)}
    items = [x for x in json.loads((folder / "items.json").read_text(encoding="utf-8")) if x["id"] in ids]
    listed = data.load(data.ROOT / "experiments/zh-240/containers.json")
    build = saved.restore(items, listed, home, packages)
    sheet = home / "images" / saved.archive(saved.SHEET)
    if sheet.exists() and not taskimages.have(saved.SHEET):  # many tasks share it, so it stays loaded
        taskimages.run("docker", "load", "-q", "-i", sheet)
    if build:
        sources.fetch_repo("spreadsheetbench2", home / "downloads")  # its Dockerfile makes the spreadsheet machine
        script(folder, "prepare.py", "--src", home / "downloads", *build)


def question(folder, x):
    """One single-turn question of the package as a pack row, with its files."""
    q, files = {"id": x["id"], "category": x["type"], "prompt": x["prompt"], "source": x["source"]}, {}
    kind = x["grader"]
    if kind == "table":
        grader = {"kind": "zebra", "value": x["answer"]}
    elif kind == "code":
        blob = (folder / x["tests"]).read_bytes()
        files[x["tests"]] = blob
        grader = {"kind": "code", "tests": x["tests"], "tests_sha256": data.digest(blob.hex()), "func_name": x.get("func_name")}
    else:
        grader = {"kind": "zh", "form": kind, **{k: x[k] for k in ("lo", "hi", "rules") if k in x}}
        if kind == "pair":
            grader["value"] = x["answer"]
    if x.get("image"):
        files[x["image"]] = (folder / x["image"]).read_bytes()
        q["images"] = [{"file": x["image"], "sha256": sources.sha256(folder / x["image"])}]
        q["prompt"] = "<image 1>\n" + q["prompt"]
    return {**q, "grader": grader}, files


def build(name, folder, suites):
    if name == AGENT:
        return script(folder, "to_pack.py", suites)
    rows, assets = [], {}
    for x in json.loads((folder / "items.json").read_text(encoding="utf-8")):
        q, files = question(folder, x)
        rows.append(q)
        assets.update(files)
    packs.write_pack(suites / name / "v1", name, "v1", rows, assets, license="各來源自己的授權，僅供內部使用",
                     source="公開 benchmark 的繁體中文翻譯")
