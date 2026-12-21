"""Build a question pack from a pinned public dataset revision (run once, e.g. in Colab, writes to Drive).

python -m bench.packbuild gpqa-diamond --out /content/drive/MyDrive/LLMBench/suites
Gated datasets (GPQA, HLE) need HF_TOKEN from an account that accepted their terms.
"""
import argparse
import json
import os
from pathlib import Path

from . import packrows, packs

SPECS = {
    "mmlu-pro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be",
                 "data/test-00000-of-00001.parquet", "MIT", packrows.mmlu_pro, 140),
    "gpqa-diamond": ("Idavidrein/gpqa", "83022cefff930aea54f654c0b282e74b9eeda5c6", "gpqa_diamond.csv",
                     "CC BY 4.0; gated: do not publish examples", packrows.gpqa, None),
    "aime-2025": ("math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b", "test.jsonl", "Apache-2.0",
                  packrows.aime, None),
    "hle-text": ("cais/hle", "5a81a4c7271a2a2a312b9a690f0c2fde837e4c29", "data/test-00000-of-00001.parquet",
                 "MIT; gated", packrows.hle, 150),
    "ifeval": ("google/IFEval", "44e38fe4c27c8b499a575c6186fae6bb41b4c592", "ifeval_input_data.jsonl",
               "Apache-2.0", packrows.ifeval, None),
    # IFBench (allenai/IFBench) as packaged by NVIDIA on PyPI; the wheel carries the test set and the checkers.
    "ifbench": ("pip:nvidia-ifbench", "26.3", "ifbench/data/IFBench_test.jsonl", "Apache-2.0", packrows.ifbench, None),
    "livecodebench-v6": ("livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
                         "test6.jsonl", "CC (see the dataset card)", packrows.livecodebench, 100),
}


def plain(value):
    """numpy arrays and scalars from pandas into JSON-ready Python values."""
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def read_rows(path):
    path = str(path)
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    import pandas as pd  # preinstalled on Colab; only pack building needs it
    frame = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    return [plain(r) for r in frame.to_dict("records")]


def download(repo, revision, filename):
    if repo.startswith("pip:"):  # a data file inside an installed, pinned package
        from importlib import metadata
        dist = metadata.distribution(repo[4:])
        if dist.version != revision:
            raise SystemExit(f"{repo[4:]} {revision} is needed, found {dist.version}: pip install {repo[4:]}=={revision}")
        return dist.locate_file(filename)
    from huggingface_hub import hf_hub_download  # preinstalled on Colab
    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision,
                           token=os.environ.get("HF_TOKEN") or None)


def build(name, out, take=None, seed=42, rows=None):
    repo, revision, filename, license_, convert, default_take = SPECS[name]
    rows = read_rows(download(repo, revision, filename)) if rows is None else rows
    questions, assets, skipped = [], {}, 0
    for row in rows:
        made = convert(row, seed) if convert is packrows.gpqa else convert(row)
        if made is None:
            skipped += 1
            continue
        if isinstance(made, tuple):
            made, files = made
            if assets.keys() & files.keys():  # two ids that sanitize alike would share test data
                raise ValueError(f"{name}: test file {sorted(assets.keys() & files.keys())[0]} is used twice")
            assets.update(files)
        questions.append(made)
    picked = packs.select(questions, {"take": default_take if take is None else take, "seed": seed})
    keep = {q["grader"]["tests"] for q in picked if "tests" in q["grader"]}
    folder = Path(out) / name / "v1"
    packs.write_pack(folder, name, "v1", picked, {k: v for k, v in assets.items() if k in keep},
                     license=license_, source=repo if repo.startswith("pip:") else f"https://huggingface.co/datasets/{repo}", revision=revision,
                     file=filename, seed=seed, skipped_rows=skipped, available=len(questions))
    print(f"{folder}: {len(picked)} of {len(questions)} questions ({skipped} rows skipped)")
    return folder


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("names", nargs="+", choices=[*SPECS, "all"])
    cli.add_argument("--out", required=True, help="suite_root, e.g. a Drive folder")
    cli.add_argument("--take", type=int, help="override the default number of questions")
    cli.add_argument("--seed", type=int, default=42)
    a = cli.parse_args()
    for name in (SPECS if "all" in a.names else a.names):
        build(name, a.out, a.take, a.seed)


if __name__ == "__main__":
    main()
