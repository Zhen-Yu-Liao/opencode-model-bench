"""Seeded draws shared by the builders of the public set (see public150.py)."""
import random

QUOTA20 = {"easy": 4, "medium": 6, "hard": 10}


def rows_of(path, columns=None):
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=columns).to_pylist()


def quota(rows, level, want, seed=42):
    rng, out = random.Random(seed), []
    for name, n in want.items():
        pool = sorted((r for r in rows if level(r) == name),
                      key=lambda r: str(r.get("id") or r.get("question_id") or r.get("_id")))
        out += [(name, r) for r in rng.sample(pool, n)]
    return out


def harder(rows, level, taken, take):
    """More of the questions a bank itself labels as hard: a seeded draw from those not used yet."""
    pool = sorted((r for r in rows if level(r) == "hard" and r.get("question_id", r.get("id")) not in taken),
                  key=lambda r: r.get("question_id", r.get("id")))
    return [("hard", r) for r in random.Random(43).sample(pool, take)]
