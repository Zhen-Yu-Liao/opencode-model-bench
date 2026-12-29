"""SpreadsheetBench 2 Verified (Template tasks): fill in a business workbook, graded by the benchmark's own evaluation.

The ten tasks in selection.json were drawn without looking at any model: from the half of the category with the fewest
cells to fill, one per subject folder, in a seeded random order (seed 42). `prepare` has the benchmark's own
harbor/make_tasks.py write them; `pack` puts such a task folder into our format. The agent gets input.xlsx only. After it has stopped, the evaluator, the
reference workbook and test.sh are copied in, and the task passes when the benchmark's reward is 1.
"""
import base64
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

from . import agentpack
from .sources import selection

IMAGE = "spreadsheetbench-v2:pinned"
PROMPT = """Fill in a spreadsheet according to this request:

{instruction}

Input file: /mnt/spreadsheet_data/input.xlsx
Save the finished workbook as: /mnt/spreadsheet_output/{id}_output.xlsx

- Do not change cells that already hold a value unless the request says so; change only what the task needs.
- Keep the structure, layout and formatting. Use formulas where the model would be calculated.
- Python 3 with pandas, numpy and openpyxl, and LibreOffice (soffice) are installed. `view_xlsx FILE list` lists the
  sheets and `view_xlsx FILE content "Sheet1" [first row] [last row]` shows values and formulas.
- The result is recalculated in LibreOffice and compared cell by cell, so check it before you stop."""
CHECK = '''import json, os, subprocess
def test_reward():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    r = subprocess.run(["bash", "/tests/test.sh"], capture_output=True, text=True, env=env, timeout=800)
    path = "/logs/verifier/reward.json"
    assert os.path.exists(path), "NOT GRADED " + (r.stdout + r.stderr)[-1500:]
    got = json.load(open(path))
    print("REWARD", json.dumps(got))
    assert got["reward"] == 1, "REWARD " + json.dumps(got)
'''


def encoded(root):
    return {str(p.relative_to(root)): {"base64": base64.b64encode(p.read_bytes()).decode()}
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def undated(path):
    """LibreOffice stamps the save time into a workbook; without it every rebuild gives the same bytes."""
    with zipfile.ZipFile(path) as book:
        parts = [(i.filename, book.read(i)) for i in book.infolist()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as book:
        for name, blob in parts:
            if name == "docProps/core.xml":
                blob = re.sub(rb"(<dcterms:modified[^>]*>)[^<]*", rb"\g<1>2026-01-01T00:00:00Z", blob)
            book.writestr(zipfile.ZipInfo(name), blob, zipfile.ZIP_DEFLATED)


def prepare(src):
    """Needs the image from bench.taskimages: the workbooks are recalculated in its LibreOffice."""
    repo, out = Path(src) / "spreadsheetbench2", Path(src) / "spreadsheetbench2-tasks"
    ids = [x for i in selection("spreadsheetbench-2") for x in ("--id", i)]
    if not out.exists():
        staged = out.with_name(out.name + ".part")
        subprocess.run([sys.executable, str(repo / "harbor/make_tasks.py"), "--category", "Template", *ids, "--image", IMAGE,
                        "--data-root", str(Path(src) / "spreadsheetbench2-data/spreadsheetbench-v2-verified"), "--out", str(staged)],
                       check=True, env={**os.environ, "PYTHONPATH": str(repo / "harbor")})
        for path in sorted(staged.glob("*/environment/*.xlsx")) + sorted(staged.glob("*/tests/recalced/**/*.xlsx")):
            undated(path)
        staged.rename(out)
    return out


def pack(src):
    out, assets = [], {}
    for task in sorted(prepare(src).iterdir()):
        row = json.loads(next((task / "tests/data").glob("*/dataset.json")).read_text(encoding="utf-8"))[0]
        q, blob = agentpack.question(
            f"sb2-{row['id']}", "template", PROMPT.format(instruction=row["instruction"].strip(), id=row["id"]),
            {"input.xlsx": encoded(task / "environment")["input.xlsx"]},
            {**encoded(task / "tests"), "test_outputs.py": CHECK}, ["test_outputs.py"])
        q["grader"].update(image=IMAGE, check_timeout=900, workdir="/mnt/spreadsheet_data")
        out.append(q)
        assets.update(blob)
    return out, assets
