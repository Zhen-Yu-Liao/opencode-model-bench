"""Turn rows of public benchmark files into pack questions (pure functions, tested offline)."""
import gzip
import hashlib
import json
import random
import re

from . import ifeval_rules, lcb

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MC = ("Answer the following multiple choice question. The last line of your response should be of the "
      "form 'Answer: LETTER' where LETTER is one of {letters}. Think step by step before answering.\n\n"
      "{question}\n\n{options}")
FREE = "{question}\n\nThink step by step, then give your final answer on the last line as 'Answer: <answer>'."
LCB_STARTER = ("You will use the following starter code to write the solution to the problem and enclose "
               "your code within delimiters.\n```python\n{starter}\n```")
LCB_STDIN = ("Read the inputs from stdin, solve the problem and write the answer to stdout (do not directly "
             "test on the sample inputs). Enclose your code within delimiters as follows.\n"
             "```python\n# YOUR CODE HERE\n```")


def safe_id(value):
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", str(value)).strip("-")[:64] or "q"


def multiple_choice(qid, category, question, options, answer):
    letters = LETTERS[:len(options)]
    lines = "\n".join(f"{letter}) {text}" for letter, text in zip(letters, options))
    return {"id": safe_id(qid), "category": category,
            "prompt": MC.format(letters=", ".join(letters), question=question.strip(), options=lines),
            "grader": {"kind": "choice", "letters": letters, "value": answer}}


def mmlu_pro(row):
    options = [str(o) for o in row["options"]]
    return multiple_choice(f"q{row['question_id']}", row["category"], row["question"], options, row["answer"])


def gpqa(row, seed=42):
    options = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
    options = [str(o).strip() for o in options]
    order = list(range(4))
    random.Random(f"{seed}-{row['Record ID']}").shuffle(order)
    shuffled = [options[i] for i in order]
    return multiple_choice(row["Record ID"], row["High-level domain"], row["Question"], shuffled,
                           LETTERS[order.index(0)])


def aime(row):
    prompt = f"{row['problem'].strip()}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    return {"id": safe_id(f"aime-{row['id']}"), "category": "aime", "prompt": prompt,
            "grader": {"kind": "int", "value": int(str(row["answer"]).strip())}}


def hle(row):
    if row.get("image"):
        return None  # text-only pack
    q = {"id": safe_id(row["id"]), "category": row["category"], "prompt": FREE.format(question=row["question"].strip())}
    if row["answer_type"] == "multipleChoice":
        q["grader"] = {"kind": "choice", "letters": LETTERS, "value": row["answer"].strip()}
    else:
        q["grader"] = {"kind": "exact_norm", "value": row["answer"].strip()}
    return q


def ifeval(row):
    ids = list(row["instruction_id_list"])
    if any(i in ifeval_rules.SKIPPED or i not in ifeval_rules.RULES for i in ids):
        return None
    checks = [[i, {k: v for k, v in dict(kw).items() if v is not None}] for i, kw in zip(ids, row["kwargs"])]
    return {"id": safe_id(f"ifeval-{row['key']}"), "category": ids[0].split(":")[0], "prompt": row["prompt"],
            "grader": {"kind": "ifeval", "checks": checks}}


def ifbench(row):
    ids = list(row["instruction_id_list"])
    kwargs = [{k: v for k, v in dict(kw).items() if v is not None} for kw in row["kwargs"]]
    return {"id": safe_id(f"ifbench-{row['key']}"), "category": ids[0].split(":")[0], "prompt": row["prompt"],
            "grader": {"kind": "ifbench", "ids": ids, "kwargs": kwargs, "prompt": row["prompt"]}}


def livecodebench(row, levels=("medium", "hard")):
    """Returns (question, {asset path: gzipped tests}) or None."""
    if row["difficulty"] not in levels:
        return None
    tests = json.loads(row["public_test_cases"]) + lcb.private_tests(row["private_test_cases"])
    meta = json.loads(row.get("metadata") or "{}")
    qid = safe_id(row["question_id"])
    starter = (row.get("starter_code") or "").strip()
    tail = LCB_STARTER.format(starter=starter) if starter else LCB_STDIN
    prompt = ("You will be given a question (problem specification) and will generate a correct Python "
              f"program that matches the specification and passes all tests.\n\nQuestion: "
              f"{row['question_content'].strip()}\n\n{tail}")
    blob = gzip.compress(json.dumps(tests).encode(), mtime=0)
    grader = {"kind": "code", "tests": f"tests/{qid}.json.gz", "tests_sha256": hashlib.sha256(blob).hexdigest()}
    if meta.get("func_name"):
        grader["func_name"] = meta["func_name"]
    question = {"id": qid, "category": row["difficulty"], "prompt": prompt, "grader": grader,
                "contest_date": str(row.get("contest_date", ""))[:10]}
    return question, {grader["tests"]: blob}
