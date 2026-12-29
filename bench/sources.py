"""Download the public benchmarks behind the 215 questions, each at a fixed version.

python -m bench.sources --out <folder>
Files are checked against their SHA-256; Git repositories are checked out at a commit. What is already there is kept.
The gated sets (GPQA, HLE) are fetched by packbuild.py, which needs HF_TOKEN.
"""
import argparse
import hashlib
import shutil
import subprocess
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

from . import data

EXPERIMENT = data.ROOT / "experiments/five-models"
FILES = {  # local name: (Hugging Face dataset, commit, file, SHA-256)
    "zebralogic.parquet": ("WildEval/ZebraLogic", "0a473f5a0054835754ed156d5a79c6ce27178bb1",
                           "grid_mode/test-00000-of-00001.parquet",
                           "545cd5cce9c54575c7f74769b8f1250b8bb94f5745519c83b99b8db01f95924d"),
    "livecodebench.jsonl": ("livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
                            "test6.jsonl", "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"),
    "mmmu_pro_0.parquet": ("MMMU/MMMU_Pro", "0d7426df4ccb3d8704a992fe6850abee7c262127",
                           "standard (10 options)/test-00000-of-00002.parquet",
                           "1a4e66a232e89fd3f3b4cb8090ca429c046b0cd00c8171a8c38b31ad518ea957"),
    "mmmu_pro_1.parquet": ("MMMU/MMMU_Pro", "0d7426df4ccb3d8704a992fe6850abee7c262127",
                           "standard (10 options)/test-00001-of-00002.parquet",
                           "cdb73c3bfbfc79401c354e50e8f9baf245c5520e7d035f10574452645c37c751"),
    "eee.parquet": ("afdsafas/EEE-Bench", "c1ce92edc0082e0598ba088ff331985b80acebe2", "data/testmini.parquet",
                    "bdbd2e678cf26ceef17d973a5218f7d38ec50d83fd46fd4bd2c87640325e6599"),
    "hmmt.parquet": ("MathArena/hmmt_feb_2026", "589a53fe152febc0f4f99f3e561007bf8da8e664",
                     "data/train-00000-of-00001.parquet",
                     "0b66a6f02933030bec1785e1e6284eeb633bb101267418b4bc12b5091ed829cb"),
    "longbench.json": ("zai-org/LongBench-v2", "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9", "data.json",
                       "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"),
    "spreadsheetbench.tar.gz": ("KAKA22/SpreadsheetBench", "ab0b742b0fc95b946f212d80ac7771b5531272e4",
                                "spreadsheetbench_verified_400.tar.gz",
                                "10ef893dd29cb13ab97143ea787e68cdc9574a13873ab9a54e50b31dc03fc949"),
    "spreadsheetbench2-data.zip": ("KAKA22/SpreadsheetBench-v2", "639f0bb8ddcc547cc35d40b8270458935cc8da64",
                                   "spreadsheetbench-v2-verified.zip",
                                   "217f73179be93137f0c56e33c926e2ac9501398b6db506d2f14c017912d06d1c"),
}
REPOS = {  # local name: (GitHub repository, commit)
    "bbeh": ("google-deepmind/bbeh", "80d12ca916b7158f22293fcf3144f4d3d854d4be"),
    "kramabench": ("mitdbg/KramaBench", "2038d17c6a04423bc4957bfbb87d53d7693a33e8"),
    "terminalbench": ("harbor-framework/terminal-bench-2-1", "12b7565679ce5006230b820666353673a133db93"),
    "spreadsheetbench2": ("RUCKBReasoning/SpreadsheetBench-2", "3f71185636520f659f1edf303bd1b4d5451bb46b"),
    "skillsbench": ("benchflow-ai/skillsbench", "c4fd665ad7221c9071263668fd77adf6ad3703d7"),
}


def selection(name):
    """Tasks chosen by hand-written rules that a rebuild cannot cheaply repeat (see selection.json)."""
    return data.load(EXPERIMENT / "selection.json")[name]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def opened(url, tries=5):
    """The Hub answers 429 when an address asks too often; its window is five minutes long."""
    for left in range(tries, 0, -1):
        try:
            return urlopen(url, timeout=120)
        except HTTPError as exc:
            if left == 1 or not (exc.code == 429 or exc.code >= 500):
                raise
            time.sleep(min(300, int(exc.headers.get("Retry-After") or 60)))


def fetch_file(name, out):
    repo, revision, path, want = FILES[name]
    dest = out / name
    if not dest.exists():
        part = dest.with_name(name + ".part")
        with opened(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(path)}") as r:
            with open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        part.rename(dest)
    if sha256(dest) != want:
        raise ValueError(f"{dest} is not the pinned file; delete it and run again")
    return dest


def unpack(archive, folder):
    if folder.exists():
        return
    staged = folder.with_name(folder.name + ".part")
    shutil.rmtree(staged, ignore_errors=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(staged)
    else:
        with tarfile.open(archive) as t:
            t.extractall(staged, filter="data")
    staged.rename(folder)


def fetch_repo(name, out):
    repo, commit = REPOS[name]
    dest = out / name
    def git(*args):
        return subprocess.run(["git", "-C", str(dest), *args], check=True, capture_output=True, text=True).stdout.strip()
    if not (dest / ".git").is_dir():
        dest.mkdir(parents=True)
        git("init", "-q")
        git("remote", "add", "origin", f"https://github.com/{repo}.git")
    if subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() != commit:
        git("fetch", "-q", "--depth", "1", "origin", commit)
        git("checkout", "-q", commit)
    return dest


def fetch(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def one(name):
        if name in REPOS:
            fetch_repo(name, out)
        else:
            path = fetch_file(name, out)
            if name.endswith((".zip", ".tar.gz")):
                unpack(path, out / name.split(".")[0])
        print("完成", name, flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, [*FILES, *REPOS]))


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--out", required=True)
    fetch(cli.parse_args().out)


if __name__ == "__main__":
    main()
