"""Packs that replace levels which told no models apart, and the short HLE draw (see public150.py).

ZebraLogic: every model solved the easy, medium and hard grids, so those fifteen give way to fifteen more of the largest
grids. HMMT: five contest problems with one integer answer take the place of half of the HLE questions. The whole level is
replaced and the new questions are drawn in a seeded random order, whatever any model answered.
"""
import random

from . import packbuild, packrows, packs
from .public150draw import rows_of

INT_PROMPT = ("Solve this mathematics competition problem. The answer is a single integer.\n\n{}\n\nThink step by step. The last "
              "line of your response should be of the form 'Answer: NUMBER'.")


def zebra_extreme(src):
    from . import public150 as base
    sizes, old = base.ZEBRA["extreme"][0].split(), {q["id"] for q in base.zebralogic(src)[0]}
    rows = [r for r in sorted(rows_of(src / "zebralogic.parquet"), key=lambda r: r["id"])
            if r["size"] in sizes and packrows.safe_id(r["id"]) not in old]
    return [base.zebra_question("extreme", r) for r in random.Random(42).sample(rows, 15)], {}


def hmmt(src):
    rows = [r for r in rows_of(src / "hmmt.parquet")
            if r["answer"].isdigit() and "all possible values" not in r["problem"]]  # one integer, not a list
    rows.sort(key=lambda r: r["problem_idx"])
    random.Random(42).shuffle(rows)
    return [{"id": f"hmmt-feb-2026-{r['problem_idx']}", "category": "contest math", "prompt": INT_PROMPT.format(r["problem"].strip()),
             "grader": {"kind": "int", "value": int(r["answer"])}} for r in rows[:5]], {}


HLE_AREAS = {"Engineering": 4, "Computer Science/AI": 3, "Physics": 2, "Math": 1}


def hle_choice(src):
    """Ten multiple-choice questions out of the seeded hle-text pack; the experiment asks five of them."""
    folder = src / "packs/hle-text/v1"
    if not (folder / "pack.json").exists():
        packbuild.build("hle-text", src / "packs")
    rows, rng, out = packs.load_pack(folder)[1], random.Random(42), []
    for area, n in HLE_AREAS.items():
        pool = sorted((r for r in rows if r["category"] == area and r["grader"]["kind"] == "choice"), key=lambda r: r["id"])
        out += rng.sample(pool, n)
    return out, {}
