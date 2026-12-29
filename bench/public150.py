"""Build the small public question set (fixed answers, graded by program) from local copies of the datasets.

python -m bench.public150 --src <downloads> --out <suite root> [--only zebralogic ...]
Difficulty quotas are easy:medium:hard = 2:3:5 where the dataset publishes a difficulty.
"""
import argparse
import json
from pathlib import Path

from . import bbeh, packbuild, packrows, packs, public150agent, public150hard, public150more, public150pic, sheet2, skillspack
from .public150draw import QUOTA20, harder, quota, rows_of

ZEBRA = {"easy": ("2*2 2*3 2*4 2*5 2*6 3*2 3*3 4*2", 4), "medium": ("3*4 3*5 3*6 4*3 4*4 5*2 6*2", 6),
         "hard": ("4*5 5*3 4*6 5*4 6*3", 5), "extreme": ("5*5 6*4 5*6 6*5 6*6", 5)}


def zebralogic(src):
    size = {s: name for name, (sizes, _) in ZEBRA.items() for s in sizes.split()}
    picked = quota(rows_of(src / "zebralogic.parquet"), lambda r: size[r["size"]], {k: n for k, (_, n) in ZEBRA.items()})
    return [zebra_question(level, r) for level, r in picked], {}


def zebra_question(level, r):
    head, table = r["solution"]["header"], r["solution"]["rows"]
    blank = {f"House {row[0]}": dict.fromkeys(head[1:], "___") for row in table}
    want = {f"House {row[0]}": dict(zip(head[1:], row[1:], strict=True)) for row in table}
    prompt = (f"Solve this logic grid puzzle.\n\n{r['puzzle'].strip()}\n\nThink step by step. End your response with the "
              "complete solution as one JSON object in exactly this form, using the attribute values as they are written "
              f"in the puzzle:\n```json\n{json.dumps(blank, indent=1)}\n```")
    return {"id": packrows.safe_id(r["id"]), "category": level, "prompt": prompt, "grader": {"kind": "zebra", "value": want}}


def livecodebench(src):
    rows = [json.loads(line) for line in open(src / "livecodebench.jsonl", encoding="utf-8")]
    out, assets = [], {}
    for _, r in quota(rows, lambda r: r["difficulty"], QUOTA20):
        q, files = packrows.livecodebench(r, ("easy", "medium", "hard"))
        out.append(q)
        assets.update(files)
    return out, assets


def livecodebench_hard(src):
    rows = [json.loads(line) for line in open(src / "livecodebench.jsonl", encoding="utf-8")]
    taken = {r["question_id"] for _, r in quota(rows, lambda r: r["difficulty"], QUOTA20)}
    out, assets = [], {}
    for _, r in harder(rows, lambda r: r["difficulty"], taken, 7):
        q, files = packrows.livecodebench(r, ("easy", "medium", "hard"))
        out.append(q)
        assets.update(files)
    return out, assets


SPECS = {"zebralogic": (zebralogic, "WildEval/ZebraLogic", "Apache-2.0 (ZeroEval repository)"),
         "livecodebench-mix": (livecodebench, "livecodebench/code_generation_lite", "CC (see the dataset card)"),
         "mmmu-pro": (public150pic.mmmu_pro, "MMMU/MMMU_Pro", "Apache-2.0"), "eee-bench": (public150pic.eee_bench, "afdsafas/EEE-Bench", "MIT"),
         "spreadsheetbench": (public150agent.spreadsheet, "KAKA22/SpreadsheetBench", "CC BY-SA 4.0"),
         "longbench-v2": (public150agent.longbench, "zai-org/LongBench-v2", "Apache-2.0"),
         "kramabench": (public150hard.kramabench, "eugenie-y/KramaBench", "see github.com/mitdbg/KramaBench"),
         "terminalbench": (public150hard.terminalbench, "harborframework/terminal-bench-2.1", "Apache-2.0"),
         "zebralogic-extreme": (public150more.zebra_extreme, "WildEval/ZebraLogic", "Apache-2.0 (ZeroEval repository)"),
         "hmmt": (public150more.hmmt, "MathArena/hmmt_feb_2026", "CC BY-NC-SA 4.0"),
         "livecodebench-hard": (livecodebench_hard, "livecodebench/code_generation_lite", "CC (see the dataset card)"),
         "mmmu-pro-hard": (lambda src: public150pic.mmmu_pro(src, True), "MMMU/MMMU_Pro", "Apache-2.0"),
         "bbeh-logic": (bbeh.pack, "google-deepmind/bbeh", "CC BY 4.0 (questions), Apache-2.0 (code)"),
         "spreadsheetbench-2": (sheet2.pack, "KAKA22/SpreadsheetBench-v2", "MIT"),
         "skillsbench": (skillspack.pack, "benchflow-ai/skillsbench (GitHub, c4fd665a)", "Apache-2.0"),
         "hle-choice": (public150more.hle_choice, "cais/hle", "MIT; gated: do not publish examples")}
WHOLE = ("gpqa-diamond", "ifbench")  # built whole by packbuild; the experiment asks ten of each


def build(name, src, out):
    if name in WHOLE:
        return packbuild.build(name, out)
    make, repo, license_ = SPECS[name]
    rows, assets = make(Path(src))
    folder = packs.write_pack(Path(out) / name / "v1", name, "v1", rows, assets, license=license_, source=repo, seed=42)
    print(f"{name}: {len(rows)}", flush=True)
    return folder


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--src", required=True, help="the folder bench.sources downloaded to")
    cli.add_argument("--out", required=True)
    cli.add_argument("--only", nargs="*", choices=[*SPECS, *WHOLE])
    a = cli.parse_args()
    for name in a.only or [*SPECS, *WHOLE]:
        build(name, a.src, a.out)


if __name__ == "__main__":
    main()
