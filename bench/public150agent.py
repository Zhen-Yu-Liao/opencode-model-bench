"""The agent half of the public set (see public150.py): workspace files, a request and a hidden answer check."""
import base64
import json
import random
import re

from . import agentpack, sheetpack

LIBS = "pandas, numpy, scipy, scikit-learn, statsmodels, pulp and openpyxl are installed for Python 3."


def quota(rows, level, want, seed=42):
    rng, out = random.Random(seed), []
    for name, n in want.items():
        pool = sorted((r for r in rows if level(r) == name), key=lambda r: str(r.get("id") or r.get("question_id") or r.get("_id")))
        out += [(name, r) for r in rng.sample(pool, n)]
    return out


def settled(picked, rows, level, skip, key, seed=43):
    """Swap out questions whose official answer is not the only reasonable one, for others of the same level."""
    rng, used = random.Random(seed), {key(r) for _, r in picked} | set(skip)
    out = []
    for name, r in picked:
        if key(r) in skip:
            r = rng.choice(sorted((x for x in rows if level(x) == name and key(x) not in used), key=key))
            used.add(key(r))
        out.append((name, r))
    return out


# 220 grades a free-text description; 116's answer is an empty list whose spelling is not specified
DAB_SKIP = {220, 116}
# Replacements avoid statistics whose variant the question leaves open (n or n-1, equal variances or not)
DAB_OPEN = re.compile(r"deviation|variance|t-test|skew|kurtosis|outlier|preprocess|normal|cluster|model|split", re.I)


def task(qid, level, prompt, files, check, out, assets):
    q, blob = agentpack.question(qid, level, prompt.strip() + "\n\n" + LIBS, files, {"test_hidden.py": check}, ["test_hidden.py"])
    q["grader"]["check_timeout"] = 180
    out.append(q)
    assets.update(blob)


DAB_CHECK = '''import re
WANT = {want!r}
def same(a, b):
    try:
        return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 1e-6
    except ValueError:
        return a.strip().strip("\\"'").casefold() == b.strip().strip("\\"'").casefold()
def test_answer():
    got = dict(re.findall(r"@(\\w+)\\[(.*?)\\]", open("answer.txt", encoding="utf-8").read()))
    for name, value in WANT:
        assert name in got and same(got[name], value), name
'''


def dabench(src):
    base = src / "src/dab"
    labels = {json.loads(x)["id"]: json.loads(x)["common_answers"] for x in open(base / "da-dev-labels.jsonl")}
    rows = [json.loads(x) for x in open(base / "da-dev-questions.jsonl")]
    rows = [r for r in rows if (base / "da-dev-tables" / r["file_name"]).stat().st_size < 3_000_000]
    out, assets = [], {}
    picked = quota(rows, lambda r: r["level"], {"easy": 2, "medium": 3, "hard": 5})
    clear = [r for r in rows if not DAB_OPEN.search(r["question"] + r["constraints"] + r["format"])]
    for level, r in settled(picked, clear, lambda r: r["level"], DAB_SKIP, lambda r: r["id"]):
        raw = (base / "da-dev-tables" / r["file_name"]).read_bytes()
        prompt = (f"Answer this data analysis question about `{r['file_name']}`.\n\nQuestion: {r['question']}\n\n"
                  f"Constraints: {r['constraints']}\n\nWrite the final answer to `answer.txt`, in exactly this format "
                  f"(keep the @ and the square brackets, one item per line, nothing else):\n{r['format']}")
        task(f"dabench-{r['id']}", level, prompt, {r["file_name"]: {"base64": base64.b64encode(raw).decode()}},
             DAB_CHECK.format(want=labels[r["id"]]), out, assets)
    return out, assets


OPTI_CHECK = '''import json
WANT = {want!r}
def test_answer():
    got = json.load(open("answer.json", encoding="utf-8"))
    for name, value in WANT.items():
        assert abs(float(got[name]) - value) <= max(0.01, abs(value) * 1e-3), name
'''


def optibench(src):
    base, out, assets = src / "src/opti/OptiBench-Separate", [], {}
    for i, objective in json.loads((src / "opti_ids.json").read_text()).items():
        r = json.loads((base / i / "original_data.json").read_text())
        want = {k: float(v) for k, v in r["results"].items() if k in objective}
        files = {f"data/{p.name}": p.read_text(encoding="utf-8") for p in sorted((base / i / "data").iterdir())}
        prompt = (f"{(base / i / 'question.txt').read_text(encoding='utf-8').strip()}\n\nSolve the problem to optimality. Write "
                  "`answer.json`: one JSON object with exactly these keys and plain numbers as values (not rounded more "
                  f"than needed):\n{json.dumps(sorted(want), ensure_ascii=False)}")
        task(f"optibench-{i}", r["type"], prompt, files, OPTI_CHECK.format(want=want), out, assets)
    return out, assets


LETTER_CHECK = '''import re
def test_answer():
    found = re.findall(r"\\b([ABCD])\\b", open("answer.txt", encoding="utf-8").read().upper())
    assert found == [{want!r}]
'''


def longbench(src):
    rows = json.loads((src / "pub/lb/data.json").read_text(encoding="utf-8"))
    rows = [r for r in rows if r["domain"] in {"Single-Document QA", "Multi-Document QA"} and len(r["context"]) < 600_000]
    out, assets = [], {}
    for level, r in quota(rows, lambda r: r["difficulty"], {"easy": 3, "hard": 7}):
        options = "\n".join(f"{x}) {r['choice_' + x]}" for x in "ABCD")
        prompt = (f"`document.txt` holds the source text ({len(r['context']):,} characters; it may be several documents). Answer "
                  f"the question from it. The file is too long to read at once, so search and read it in parts.\n\n"
                  f"Question: {r['question']}\n\n{options}\n\nWrite only the letter of the correct option to `answer.txt`.")
        task(f"longbench-{r['_id']}", level, prompt, {"document.txt": r["context"]}, LETTER_CHECK.format(want=r["answer"]), out, assets)
    return out, assets


def spreadsheet(src):
    out, assets = [], {}
    for qid, level, prompt, files, check in sheetpack.tasks(src / "pub/ss/spreadsheetbench_verified_400", 10):
        task(qid, level, prompt, files, check, out, assets)
    return out, assets
