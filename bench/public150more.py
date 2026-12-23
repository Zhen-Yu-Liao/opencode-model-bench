"""Two packs that replace levels which told no models apart (see public150.py).

ZebraLogic: every model solved the easy, medium and hard grids, so those fifteen give way to fifteen more of the largest
grids. HMMT: five contest problems with one integer answer take the place of half of the HLE questions. The whole level is
replaced and the new questions are drawn in a seeded random order, whatever any model answered.
"""
import random

from . import packrows

INT_PROMPT = ("Solve this mathematics competition problem. The answer is a single integer.\n\n{}\n\nThink step by step. The last "
              "line of your response should be of the form 'Answer: NUMBER'.")


def zebra_extreme(src):
    from . import public150 as base
    sizes, old = base.ZEBRA["extreme"][0].split(), {q["id"] for q in base.zebralogic(src)[0]}
    rows = [r for r in sorted(base.rows_of(src / "zebra.parquet"), key=lambda r: r["id"])
            if r["size"] in sizes and packrows.safe_id(r["id"]) not in old]
    return [base.zebra_question("extreme", r) for r in random.Random(42).sample(rows, 15)], {}


def hmmt(src):
    from . import public150 as base
    rows = [r for r in base.rows_of(src / "pub/ma/hmmt_feb_2026.parquet")
            if r["answer"].isdigit() and "all possible values" not in r["problem"]]  # one integer, not a list
    rows.sort(key=lambda r: r["problem_idx"])
    random.Random(42).shuffle(rows)
    return [{"id": f"hmmt-feb-2026-{r['problem_idx']}", "category": "contest math", "prompt": INT_PROMPT.format(r["problem"].strip()),
             "grader": {"kind": "int", "value": int(r["answer"])}} for r in rows[:5]], {}
