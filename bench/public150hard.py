"""Two harder agent packs for the public set (see public150.py): KramaBench and Terminal-Bench 2.1.

Both are drawn in a seeded random order from the officially harder questions, and a question is only skipped for a
reason that does not depend on any model: its official answer cannot be recomputed from the files, or another reading
gives another answer (KramaBench); its official solution does not pass without network (or only writes the answer down, with no tool in the image to find it), or it needs a machine larger than
the test bed (Terminal-Bench). The skipped ids are listed below.
"""
import base64
import json
import random
import tomllib
from pathlib import Path

from . import agentpack
from .public150agent import task
from .sources import selection

KRAMA_DOMAINS = ("archeology", "environment", "legal", "wildfire")  # the other two are 90 to 490 MB per question
KRAMA_GUESS = {"Yes", "No", "True", "False", "Marine", "Republican"}  # two possible answers: a guess passes half the time
KRAMA_SKIP = {"wildfire-hard-11", "archeology-hard-9", "legal-hard-1", "legal-hard-17", "environment-hard-16",
              "wildfire-hard-20", "legal-hard-29"}  # not reproduced, or 0.1 degrees, names, rounding, Puerto Rico left open
KRAMA_CHECK = '''import re
WANT = {want!r}
def plain(s):
    s = re.sub(r"\\(.*?\\)", " ", str(s)).casefold().strip().strip("\\"'[]").strip()
    return re.sub(r"\\s+", " ", re.sub(r"\\s+beach$", "", s)).strip()
def test_answer():
    lines = [x.strip() for x in open("answer.txt", encoding="utf-8").read().splitlines() if x.strip()]
    if isinstance(WANT, (int, float)):
        assert len(lines) == 1
        decimals = len(str(WANT).split(".")[1]) if isinstance(WANT, float) else 0
        assert abs(float(lines[0].strip("%$ ").replace(",", "")) - WANT) <= 0.501 * 10 ** -decimals
    else:
        want = WANT if isinstance(WANT, list) else [WANT]
        assert sorted(map(plain, lines)) == sorted(map(plain, want))
'''


def kramabench(src, take=10):
    base, rows = src / "kramabench", {}
    for domain in KRAMA_DOMAINS:
        for r in json.loads((base / f"workload/{domain}.json").read_text(encoding="utf-8")):
            if "hard" in r["id"] and r["answer_type"] in ("numeric_exact", "string_exact", "list_exact") \
                    and str(r["answer"]) not in KRAMA_GUESS:
                rows[r["id"]] = (domain, r)
    order = sorted(rows)
    random.Random(42).shuffle(order)
    out, assets = [], {}
    for qid in [q for q in order if q not in KRAMA_SKIP][:take]:
        domain, r = rows[qid]
        root = base / f"data/{domain}/input"
        files = {f"data/{p.relative_to(root)}": {"base64": base64.b64encode(p.read_bytes()).decode()}
                 for p in sorted(root.rglob("*")) if p.is_file() and p.suffix != ".py"}
        prompt = (f"Answer this question from the files in `data/`. Only some of them are relevant, and they may need cleaning.\n\n"
                  f"Question: {r['query'].strip()}\n\nWrite only the final answer to `answer.txt`: the bare number or name, or for "
                  "a list one item per line. Use names as they are written in the files.")
        task(f"krama-{qid}", "hard", prompt, files, KRAMA_CHECK.format(want=r["answer"]), out, assets)
    return out, assets


def eligible(root):
    """Medium and hard tasks that fit the test bed, per level, in a seeded random order."""
    found = {"medium": [], "hard": []}
    for path in sorted(root.glob("*/task.toml")):
        t = tomllib.loads(path.read_text(encoding="utf-8"))
        level, machine = t["metadata"]["difficulty"], t["environment"]
        if level in found and t["agent"]["timeout_sec"] <= 1800 and machine["cpus"] <= 1 and machine["memory_mb"] <= 4096:
            found[level].append((path.parent.name, level, machine["docker_image"]))
    rng = random.Random(42)
    for level in ("medium", "hard"):
        rng.shuffle(found[level])
    return found


def terminalbench(src, want=(("medium", 6), ("hard", 4))):
    root, out, assets = Path(src) / "terminalbench/tasks", [], {}
    works = set(selection("terminalbench"))  # official solution passes offline, untouched machine fails
    for level, n in want:
        for name, _, image in [x for x in eligible(root)[level] if x[0] in works][:n]:
            tests = {str(p.relative_to(root / name / "tests")): {"base64": base64.b64encode(p.read_bytes()).decode()}
                     for p in sorted((root / name / "tests").rglob("*")) if p.is_file()}
            q, blob = agentpack.question(f"tb-{name}", level, (root / name / "instruction.md").read_text(encoding="utf-8").strip(),
                                         {}, tests, ["test_outputs.py"])
            q["grader"].update(image=image, check_timeout=900)
            out.append(q)
            assets.update(blob)
    return out, assets
