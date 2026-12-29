"""Speed of one served model at 1, 4 and 8 requests in flight, on the same prompts for every model.

Sixteen prompts of four kinds are mixed (mathematics, hard code, logic, code) and each answer stops at 2,000 tokens, so
the numbers do not depend on how long a model likes to think. Runs while the model is still served (see evalrun.py).
"""
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import median

from . import data, direct

LEVELS = ((1, 6), (4, 12), (8, 16))  # (requests in flight, answers timed)
KINDS = ("hmmt", "livecodebench-hard", "bbeh-logic", "livecodebench-mix")
TOKENS = 2000


def prompts(qs, each=4):
    """The first `each` questions of every kind by uid, one of each kind in turn."""
    picked = [sorted(u for u, q in qs.items() if q["benchmark"] == kind)[:each] for kind in KINDS]
    return [qs[u]["prompt"] for group in zip(*picked) for u in group]


def level(model, asked, parallel):
    start = time.perf_counter()
    with ThreadPoolExecutor(parallel) as pool:
        answers = list(pool.map(lambda p: direct.chat(model, p, 1800), asked))
    wall = time.perf_counter() - start
    good = [a for a in answers if a["status"] in {"ok", "truncated"} and a["output_tok_s"]]
    if not good:
        raise ValueError(f"speed test: no answer at {parallel} in parallel ({answers[0].get('error')})")
    return {"parallel": parallel, "asked": len(asked), "answered": len(good), "wall_s": wall,
            "per_answer_tok_s": median(a["output_tok_s"] for a in good), "ttft_s": median(a["ttft_s"] for a in good),
            "total_tok_s": sum(a["completion_tokens"] for a in good) / wall}


def measure(folder, model, qs):
    """Write speed_test.json once per model version."""
    path, asked = folder / "speed_test.json", prompts(qs)
    if path.exists() or not asked:
        return
    short = {**model, "max_tokens": TOKENS}
    direct.chat({**short, "max_tokens": 300}, asked[-1], 600)  # warm up
    rows = []
    for parallel, n in LEVELS:
        rows.append(level(short, asked[:n], parallel))
        print(f"{model['id']}: 同時 {parallel} 題，每題 {rows[-1]['per_answer_tok_s']:.0f} tok/s，"
              f"總吞吐 {rows[-1]['total_tok_s']:.0f} tok/s", flush=True)
    data.save(path, {"model": model["id"], "tokens": TOKENS, "speculative": model.get("speculative"), "levels": rows})
