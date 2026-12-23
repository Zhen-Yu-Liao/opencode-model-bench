"""SpreadsheetBench Verified tasks: the model edits a workbook, the hidden check compares the answer cells.

As in the benchmark's own evaluation, the workbook is recalculated with LibreOffice first (a formula written by a
script has no stored value) and only the cells of answer_position count.
"""
import base64
import datetime
import io
import json
import random
from pathlib import Path

PROMPT = """`input.xlsx` is a workbook. Carry out this request from its owner:

{instruction}

Save the finished workbook as `output.xlsx` (keep the sheet names and layout). Your result is checked in {where}.
Formulas are fine if LibreOffice can calculate them; otherwise write the values. VBA macros cannot be delivered: do the work
in the workbook itself."""

SHARED = r'''
import datetime, re
def norm(v):
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, datetime.datetime):
        v = (v - datetime.datetime(1899, 12, 30)).total_seconds() / 86400
    elif isinstance(v, datetime.date):
        v = (v - datetime.date(1899, 12, 30)).days
    elif isinstance(v, datetime.time):
        v = (v.hour * 3600 + v.minute * 60 + v.second) / 86400
    elif isinstance(v, datetime.timedelta):
        v = v.total_seconds() / 86400
    elif isinstance(v, str):
        v = v.strip()
        try:
            v = float(v)
        except ValueError:
            return v or None
    return round(float(v), 2)
def cells(book, position, default):
    out = {}
    for part in re.findall(r"(?:'[^']*'![^,]+|[^,]+)", position):
        sheet, _, area = part.strip().rpartition("!")
        sheet = sheet.strip().strip("'") or default
        ws = book[sheet] if sheet else book.worksheets[0]
        area = ws[area.strip().strip("'").replace("$", "")]
        for row in area if isinstance(area, tuple) else ((area,),):
            for c in row if isinstance(row, tuple) else (row,):
                out[f"{ws.title}!{c.coordinate}"] = norm(c.value)
    return out
'''
CHECK = SHARED + r'''
import json, os, subprocess, tempfile
import openpyxl
POSITION, SHEET, WANT = json.loads({spec!r})
def test_cells():
    work = tempfile.mkdtemp()
    subprocess.run(["soffice", f"-env:UserInstallation=file://{{work}}/profile", "--headless", "--convert-to", "xlsx:Calc MS Excel 2007 XML",
                    "--outdir", work, os.path.abspath("output.xlsx")], check=True, timeout=120, capture_output=True, env={{**os.environ, "HOME": work}})
    got = cells(openpyxl.load_workbook(os.path.join(work, "output.xlsx"), data_only=True), POSITION, SHEET)
    wrong = [k for k in WANT if got.get(k) != WANT[k]]
    assert not wrong, f"{{len(wrong)}} of {{len(WANT)}} cells differ, first: {{wrong[:3]}}"
'''.replace("{{", "{").replace("}}", "}")


# Requests where another result is as reasonable as the stored one: time shown or stored (32438), a hyphen typed or
# displayed (398-14), 0 or blank for months without sales (46121) or for blank rows (32255), filters
# not fully stated (51090)
SKIP = {"32438", "398-14", "46121", "51090", "32255"}


def book(path):
    import openpyxl
    return openpyxl.load_workbook(io.BytesIO(Path(path).read_bytes()), data_only=True)


def tasks(root, take, seed=42, pool=60):
    space = {}
    exec(SHARED, space)  # noqa: S102  (the same comparison code the hidden check uses)
    rows = json.loads((Path(root) / "dataset.json").read_text(encoding="utf-8"))
    random.Random(seed).shuffle(rows)
    counts, made = {"Cell-Level Manipulation": take // 2, "Sheet-Level Manipulation": take - take // 2}, []
    for r in rows:
        kind = r["instruction_type"]
        folder = Path(root) / r["spreadsheet_path"]
        start = next(iter([*folder.glob("*_init.xlsx"), *folder.glob("initial.xlsx")]), None)
        gold = next(iter([*folder.glob("*_golden.xlsx"), *folder.glob("golden.xlsx")]), None)
        if str(r["id"]) in SKIP or not counts.get(kind) or not start or not gold or start.stat().st_size > 1_000_000:
            continue
        try:
            want = space["cells"](book(gold), r["answer_position"], r.get("answer_sheet"))
            before = space["cells"](book(start), r["answer_position"], r.get("answer_sheet"))
        except (KeyError, ValueError, AttributeError, TypeError):
            before = {}
            continue
        filled = [v for v in want.values() if v is not None]
        if len(filled) < 3 or want == before or len(want) > 5000 or any(str(v).startswith("#") for v in filled):
            continue
        counts[kind] -= 1
        spec = json.dumps([r["answer_position"], r.get("answer_sheet"), want])
        where = f"cells {r['answer_position']}" + (f" of sheet '{r['answer_sheet']}'" if r.get("answer_sheet") else "")
        files = {"input.xlsx": {"base64": base64.b64encode(start.read_bytes()).decode()}}
        made.append((f"sheet-{r['id']}", kind.split("-")[0].lower(), PROMPT.format(instruction=r["instruction"].strip(), where=where),
                     files, CHECK.replace("{spec!r}", repr(spec))))
    return made
