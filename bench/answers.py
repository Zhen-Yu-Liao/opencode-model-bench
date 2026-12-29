"""Pull the final answer out of free-form model output, the way common benchmark harnesses do."""
import json
import re
from fractions import Fraction

ANSWER_LINE = re.compile(r"(?:\b(?:final\s+)?answer|答案)\s*(?:is\b\s*[:：]?|[:：])\s*(.+)", re.I)
CODE_BLOCK = re.compile(r"```[ \t]*([\w+-]*)[^\n]*\n(.*?)```", re.S)


def boxed(text):
    """Contents of the last \\boxed{...} (or \\fbox{...}), with nested braces."""
    start = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if start < 0:
        return None
    i = text.index("{", start) + 1
    depth, out = 1, []
    while i < len(text):
        ch = text[i]
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            return "".join(out).strip()
        out.append(ch)
        i += 1
    return None


def last_answer_line(text):
    matches = ANSWER_LINE.findall(text)
    return matches[-1].strip() if matches else None


def stated(text):
    """Where the answer may stand, best first: an "Answer: X" closing line (what the prompts ask for), the last box, any answer line."""
    closing = ANSWER_LINE.search((text.strip().splitlines() or [""])[-1])
    closing = closing and closing.group(1)
    if closing and "\\boxed" in closing:
        closing = None
    bare = lambda s: s and s.strip().strip("*`").strip()  # noqa: E731  markdown around the answer
    return [bare(closing), boxed(text), bare(last_answer_line(text))]


def final(text):
    return next((x for x in stated(text) if x), None) or (text.strip().splitlines() or [""])[-1].strip()


def choice(text, letters):
    """A single option letter: boxed, an "Answer: X" line, or a bare letter answer."""
    pattern = rf"^\(?\*{{0,2}}([{letters}])\*{{0,2}}\)?(?:[.:)\s]|$)"
    bare = rf"\(?\*{{0,2}}([{letters}])\*{{0,2}}\)?\.?"
    for candidate, full in (*((x, False) for x in stated(text)), (text.strip(), True)):
        if candidate:
            candidate = candidate.replace("\\text{", "").replace("}", "").strip()
            m = re.fullmatch(bare, candidate) if full else re.match(pattern, candidate)
            if m and re.match(rf"\s*(?:or|and|/|,|&)\s*\(?[{letters}]\b", candidate[m.end():], re.I):
                return None  # "C or D" names two options
            if m:
                return m.group(1)
    return None


def normalize_math(s):
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(left|right|!|,|;|quad)", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = s.replace("\\%", "").replace("%", "").replace(" ", "").rstrip(".")
    return re.sub(r"^[a-zA-Z]\s*=", "", s)


def number(s):
    s = normalize_math(s).replace(",", "")
    exp = re.search(r"[eE]([+-]?\d+)", s)
    if len(s) > 400 or (exp and len(exp.group(1).lstrip("+-0")) > 3):  # 1e1000000000 would build a huge integer
        return None
    m = re.fullmatch(r"(-?)\\frac\{?(-?\d+)\}?\{?(-?\d+)\}?", s)
    try:
        if m:
            return Fraction(int(m.group(2)), int(m.group(3))) * (-1 if m.group(1) else 1)
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def same_math(given, expected):
    if given is None:
        return False
    a, b = normalize_math(given), normalize_math(expected)
    if a == b:
        return True
    x, y = number(a), number(b)
    if x is None or y is None:
        return False
    return abs(x - y) <= Fraction(1, 10**6) * max(1, abs(y))  # exact arithmetic: no float overflow


def integer(text):
    candidate = next((x for x in stated(text) if x), None)
    if candidate is None and re.fullmatch(r"\s*-?\d+\s*\.?\s*", text):
        candidate = text.strip().rstrip(".")  # a bare number is an answer; a number inside reasoning is not
    value = number(candidate) if candidate else None
    return int(value) if value is not None and value.denominator == 1 else None


def normalize_text(s):
    # punctuation inside a number ("1.2", "3:14") is part of the answer, everywhere else it is noise
    return re.sub(r"(?:\s|[;!?\"'`*]|(?<!\d)[.,:]|[.,:](?!\d))+", " ", s.casefold()).strip()


def code(text, lang="python"):
    """The last fenced code block, preferring the requested language."""
    blocks = CODE_BLOCK.findall(text)
    tagged = [body for tag, body in blocks if tag.lower() in {lang, "py", "python3"}]
    picked = tagged or [body for _, body in blocks]
    return picked[-1] if picked else None


def zebra(text, solution):
    """ZebraLogic grid: the last JSON object with every house and attribute right (case and spaces ignored)."""
    norm = lambda v: re.sub(r"[\s_]+", " ", str(v)).strip().casefold()  # noqa: E731
    want = {norm(house): {norm(k): norm(v) for k, v in row.items()} for house, row in solution.items()}
    decoder = json.JSONDecoder()
    for start in reversed([m.start() for m in re.finditer(r"\{", text)]):
        try:
            got = decoder.raw_decode(text[start:])[0]
            got = got.get("solution", got)
            if len(got) == len(want) and all(isinstance(r, dict) for r in got.values()):
                return {norm(h): {norm(k): norm(v) for k, v in r.items()} for h, r in got.items()} == want
        except (ValueError, AttributeError, RecursionError):
            continue
    return False
