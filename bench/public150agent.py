"""The agent half of the public set (see public150.py): workspace files, a request and a hidden answer check."""
import base64
import json

from . import agentpack, sheetpack
from .public150draw import quota

LIBS = "pandas, numpy, scipy, scikit-learn, statsmodels, pulp and openpyxl are installed for Python 3."


def task(qid, level, prompt, files, check, out, assets):
    q, blob = agentpack.question(qid, level, prompt.strip() + "\n\n" + LIBS, files, {"test_hidden.py": check}, ["test_hidden.py"])
    q["grader"]["check_timeout"] = 180
    out.append(q)
    assets.update(blob)


LETTER_CHECK = '''import re
def test_answer():
    found = re.findall(r"\\b([ABCD])\\b", open("answer.txt", encoding="utf-8").read().upper())
    assert found == [{want!r}]
'''


def longbench(src):
    rows = json.loads((src / "longbench.json").read_text(encoding="utf-8"))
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
    for qid, level, prompt, files, check in sheetpack.tasks(src / "spreadsheetbench/spreadsheetbench_verified_400", 10):
        task(qid, level, prompt, files, check, out, assets)
    return out, assets
