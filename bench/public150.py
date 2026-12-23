"""Build the small public question set (fixed answers, graded by program) from local copies of the datasets.

python -m bench.public150 --src <downloads> --out <suite root> [--only zebralogic ...]
Difficulty quotas are easy:medium:hard = 2:3:5 where the dataset publishes a difficulty.
"""
import argparse
import hashlib
import io
import json
import random
import re
from pathlib import Path

from . import packrows, packs, public150agent, public150hard, public150more
from .public150agent import quota

MAX_SIDE = 2048  # larger pictures are scaled down, the same way for every model
ZEBRA = {"easy": ("2*2 2*3 2*4 2*5 2*6 3*2 3*3 4*2", 4), "medium": ("3*4 3*5 3*6 4*3 4*4 5*2 6*2", 6),
         "hard": ("4*5 5*3 4*6 5*4 6*3", 5), "extreme": ("5*5 6*4 5*6 6*5 6*6", 5)}
QUOTA20 = {"easy": 4, "medium": 6, "hard": 10}


def rows_of(path, columns=None):
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=columns).to_pylist()


def zebralogic(src):
    size = {s: name for name, (sizes, _) in ZEBRA.items() for s in sizes.split()}
    picked = quota(rows_of(src / "zebra.parquet"), lambda r: size[r["size"]], {k: n for k, (_, n) in ZEBRA.items()})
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
    rows = [json.loads(line) for line in open(src / "src/lcb6.jsonl", encoding="utf-8")]
    out, assets = [], {}
    for _, r in quota(rows, lambda r: r["difficulty"], QUOTA20):
        q, files = packrows.livecodebench(r, ("easy", "medium", "hard"))
        out.append(q)
        assets.update(files)
    return out, assets


def picture(blob, name):
    from PIL import Image
    im = Image.open(io.BytesIO(blob))
    if im.format in {"PNG", "JPEG"} and max(im.size) <= MAX_SIDE and im.mode in {"RGB", "L"}:
        return f"images/{name}.{'png' if im.format == 'PNG' else 'jpg'}", blob
    im = im.convert("RGBA")
    flat = Image.new("RGB", im.size, "white")  # transparent line drawings would turn black otherwise
    flat.paste(im, mask=im.getchannel("A"))
    flat.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    flat.save(buf, "PNG")
    return f"images/{name}.png", buf.getvalue()


def with_images(q, blobs, assets):
    """Renumber the <image N> marks in reading order (a picture used twice is attached twice)."""
    order = [int(n) for n in re.findall(r"<image (\d+)>", q["prompt"])]
    marks = iter(range(1, len(order) + 1))
    q["prompt"] = re.sub(r"<image \d+>", lambda _: f"<image {next(marks)}>", q["prompt"])
    q["images"] = []
    for i, n in enumerate(order, 1):
        rel, blob = picture(blobs[n], f"{q['id']}-{i}")
        assets[rel] = blob
        q["images"].append({"file": rel, "sha256": hashlib.sha256(blob).hexdigest()})
    return q


def mmmu_pro(src):
    files = [src / f"src/mmmu{i}.parquet" for i in (0, 1)]
    rows = [r for f in files for r in rows_of(f, ["id", "question", "options", "answer", "topic_difficulty", "subject"])]
    picked = quota(rows, lambda r: r["topic_difficulty"].lower(), QUOTA20)
    ids = {r["id"] for _, r in picked}
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    full = {r["id"]: r for f in files for t in [pq.read_table(f)] for r in t.filter(pc.is_in(t["id"], value_set=
        __import__("pyarrow").array(sorted(ids)))).to_pylist()}
    out, assets = [], {}
    import ast
    for level, r in picked:
        q = packrows.multiple_choice(r["id"], level, r["question"], ast.literal_eval(r["options"]), r["answer"])
        q["subject"] = r["subject"]
        blobs = {n: full[r["id"]][f"image_{n}"]["bytes"] for n in range(1, 8) if full[r["id"]][f"image_{n}"]}
        out.append(with_images(q, blobs, assets))
    return out, assets


def eee_bench(src):
    rows = [{**r, "id": f"eee-{i:03d}"} for i, r in enumerate(rows_of(src / "pub/eee.parquet"))]
    rows = [r for r in rows if r["solution"].strip() in "ABCD" and "correct option letter" in r["problem"] and "D." in r["problem"]]
    out, assets = [], {}
    for r in random.Random(42).sample(rows, 20):
        text = r["problem"].split("Question:", 1)[1].strip()
        prompt = ("<image 1>\nAnswer the following multiple choice question about the figure. The last line of your response "
                  f"should be of the form 'Answer: LETTER' where LETTER is one of A, B, C, D. Think step by step before answering.\n\n{text}")
        q = {"id": r["id"], "category": "electrical", "prompt": prompt,
             "grader": {"kind": "choice", "letters": "ABCD", "value": r["solution"].strip()}}
        out.append(with_images(q, {1: r["image"]["bytes"]}, assets))
    return out, assets


SPECS = {"zebralogic": (zebralogic, "WildEval/ZebraLogic", "Apache-2.0 (ZeroEval repository)"),
         "livecodebench-mix": (livecodebench, "livecodebench/code_generation_lite", "CC (see the dataset card)"),
         "mmmu-pro": (mmmu_pro, "MMMU/MMMU_Pro", "Apache-2.0"), "eee-bench": (eee_bench, "afdsafas/EEE-Bench", "MIT"),
         "dabench": (public150agent.dabench, "infiagent/DABench", "Apache-2.0"),
         "spreadsheetbench": (public150agent.spreadsheet, "KAKA22/SpreadsheetBench", "CC BY-SA 4.0"),
         "optibench": (public150agent.optibench, "CullenZhao/OptiBench-Separate", "MIT"),
         "longbench-v2": (public150agent.longbench, "zai-org/LongBench-v2", "Apache-2.0"),
         "kramabench": (public150hard.kramabench, "eugenie-y/KramaBench", "see github.com/mitdbg/KramaBench"),
         "terminalbench": (public150hard.terminalbench, "harborframework/terminal-bench-2.1", "Apache-2.0"),
         "zebralogic-extreme": (public150more.zebra_extreme, "WildEval/ZebraLogic", "Apache-2.0 (ZeroEval repository)"),
         "hmmt": (public150more.hmmt, "MathArena/hmmt_feb_2026", "CC BY-NC-SA 4.0")}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--src", required=True)
    cli.add_argument("--out", required=True)
    cli.add_argument("--only", nargs="*", choices=list(SPECS))
    a = cli.parse_args()
    for name in a.only or SPECS:
        build, repo, license_ = SPECS[name]
        rows, assets = build(Path(a.src))
        packs.write_pack(Path(a.out) / name / "v1", name, "v1", rows, assets, license=license_,
                         source=f"https://huggingface.co/datasets/{repo}", seed=42)
        print(f"{name}: {len(rows)}")


if __name__ == "__main__":
    main()
