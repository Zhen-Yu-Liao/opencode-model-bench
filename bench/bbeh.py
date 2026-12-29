"""BIG-Bench Extra Hard: five logic tasks with answers that are hard to guess, graded by the benchmark's own rules.

The matching below follows evaluate.py of github.com/google-deepmind/bbeh (Apache-2.0); three additions: the answer may stand in
the <...> of the question's own examples, may repeat the question's word ("position 5" for 5), and may be wrapped in \\boxed{...} or bold text anywhere on the answer line.
"""
import json
import random
import re

TASKS = ("zebra_puzzles", "web_of_lies", "spatial_reasoning", "temporal_sequence", "object_properties")
PROMPT = ("{}\n\nThink step by step. The last line of your response must be of the form 'The answer is: ANSWER', where ANSWER "
          "is only the final answer in the form the question asks for.")


def clean(text):
    text = text.strip().replace("**", "").replace("`", "").strip()
    text = text.strip("$").strip()
    for name in ("boxed", "text", "texttt", "mathrm"):
        found = re.fullmatch(r"\\?" + name + r"\{(.*)\}", text)
        text = found[1].strip() if found else text
    return text.rstrip(".").strip().lower().replace(", ", ",")


def same(got, want):
    if got == want or got.replace("'", "") == want.replace("'", "") or got.rstrip("?") == want.rstrip("?"):
        return True
    if re.fullmatch(r"\(.\)", got) and got[1] == want or re.fullmatch(r"\(.\)", want) and want[1] == got:
        return True
    if got == f"<{want}>":  # the web-of-lies questions show their example answers as <unknown, no, yes>
        return True
    if want.isdigit() and got == f"position {want}":  # "What position is the designer at?" -> "position 5"
        return True
    if got == f"[{want}]" or want == f"[{got}]":
        return True
    try:
        return float(got) == float(want)
    except ValueError:
        return False


def check(response, want):
    found = re.findall(r"(?:final )?answer is:?[ \t]*([^\n]+)", response.replace("**", ""), re.I)
    return bool(found) and same(clean(found[-1]), clean(want))


def pack(src, each=4):
    rows = []
    for task in TASKS:
        examples = json.loads((src / f"bbeh/bbeh/benchmark_tasks/bbeh_{task}/task.json").read_text(encoding="utf-8"))["examples"]
        for i in sorted(random.Random(42).sample(range(len(examples)), each)):
            rows.append({"id": f"bbeh-{task.replace('_', '-')}-{i:03d}", "category": task.replace("_", " "),
                         "prompt": PROMPT.format(examples[i]["input"].strip()),
                         "grader": {"kind": "bbeh", "value": str(examples[i]["target"])}})
    return rows, {}
