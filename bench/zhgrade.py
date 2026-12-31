"""Grading of the Traditional Chinese questions: a number, a pair of numbers, or rules a text has to keep."""
import re

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff]")
RAISED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
FINALS = {"ian": "an", "uan": "an", "üan": "an", "van": "an", "in": "en", "un": "en", "uen": "en", "ün": "en", "vn": "en",
          "ing": "eng", "ong": "eng", "ueng": "eng", "iong": "eng", "iang": "ang", "uang": "ang", "ia": "a", "ua": "a",
          "uo": "o", "io": "o", "üe": "ie", "ve": "ie", "ue": "ie", "ê": "ie", "iao": "ao", "iu": "ou", "iou": "ou",
          "ui": "ei", "uei": "ei", "uai": "ai", "v": "ü"}


def stated(text):
    """What follows the last 答案："""
    found = re.findall(r"答案\**\s*[：:]\s*\**\s*([^\n]+)", text)
    return found[-1] if found else None


def number(text):
    s = stated(text)
    if s is None:
        return None
    s = re.sub(r"\\(?:text|mathrm|boxed)\s*", "", s)
    f = re.search(r"\\[dt]?frac\s*\{(-?[\d.]+)\}\s*\{([\d.]+)\}", s)
    if f and float(f[2]):
        return float(f[1]) / float(f[2])
    s = s.replace("−", "-").replace("–", "-").replace("\\times", "×")
    s = re.sub(r"[${}\\]", "", s)
    s = re.sub("10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "10^" + m[1].translate(RAISED), s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.split(r"[=≈]", re.sub(r"[（(]\s*單位.*", "", s))[-1]
    m = re.search(r"(-?\d*\.?\d+(?:[eE][+-]?\d+)?)(?:\s*[×x*]\s*10\s*\^?\s*\(?([+-]?\d+)\)?)?", s)
    if not m or len(m[2] or "") > 4:  # 10^999999999 would only build a huge integer
        return None
    return float(m[1]) * 10.0 ** int(m[2] or 0)


def han(s):
    return "".join(HAN.findall(s))


def numbered(text):
    """The items that start with 1. 2. 3. ... in this order"""
    out = []
    for line in text.strip().split("\n"):
        m = re.match(r"\s*(\d+)\s*[.．、]\s*(.*)$", line)
        if m and int(m[1]) == len(out) + 1:
            out.append(m[2])
        elif out:
            out[-1] += "\n" + line
    return [x.strip() for x in out]


def finals(char):
    """Mandarin rhymes of a character, over all its readings, without medial and tone."""
    from pypinyin import Style, pinyin
    out = set()
    for reading in pinyin(char, style=Style.NORMAL, heteronym=True, v_to_u=True)[0]:
        first, rest = re.match(r"^(zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])?(.*)$", reading).groups()
        if first in {"zh", "ch", "sh", "r", "z", "c", "s"} and rest == "i":
            out.add("ï")
            continue
        if first in {"j", "q", "x", "y"} and rest.startswith("u"):
            rest = "ü" + rest[1:]
        out.add("ie" if (first, rest) == ("y", "e") else FINALS.get(rest, rest))
    return out


def distinct(items):
    kept = [han(x) for x in items]
    return bool(kept) and len(set(kept)) == len(kept)


def sized(items, low, high):
    return bool(items) and all(low <= len(han(x)) <= high for x in items)


def comments(r, text):
    m = re.search(r"#\s*長評論\s*#[:：]?(.*?)#\s*短評論\s*#[:：]?(.*)$", text, re.S)
    long, short = (numbered(m[1]), numbered(m[2])) if m else ([], [])
    return (len(long) == r["long"][0] and len(short) == r["short"][0] and sized(long, 1, r["long"][1])
            and sized(short, 1, r["short"][1]) and distinct(long + short))


SPLIT = {"numbered": numbered, "lines": lambda t: [x.strip() for x in t.split("\n") if x.strip()],
         "paragraphs": lambda t: [p for p in re.split(r"\n\s*\n", t) if p.strip()], None: lambda t: []}


def rules(r, text):
    text = text.strip()
    if r.get("split") == "comments":
        return comments(r, text)
    items, chars = SPLIT[r.get("split")](text), han(text)
    ends = [han(x)[-1:] for x in items[1::2]]
    return all((
        "count" not in r or len(items) == r["count"],
        "each" not in r or sized(items, *r["each"]),
        not r.get("distinct") or distinct(items),
        "total" not in r or r["total"][0] <= len(chars) <= r["total"][1],
        not r.get("no_repeat_char") or bool(chars) and len(set(chars)) == len(chars),
        all(text.count(w) <= n for w, n in r.get("max", {}).items()),
        all(text.count(w) == n for w, n in r.get("exact", {}).items()),
        "forbid" not in r or bool(items) and not any(w in x for x in items for w in r["forbid"]),
        "require" not in r or bool(items) and all(w in x for x in items for w in r["require"]),
        not r.get("no_latin") or not re.search("[A-Za-zＡ-Ｚａ-ｚ]", text),
        not r.get("rhyme") or bool(ends) and all(ends) and bool(set.intersection(*map(finals, ends))),
    ))


def check(spec, text):
    if spec["form"] == "number":
        value = number(text)
        return value is not None and spec["lo"] <= value <= spec["hi"]
    if spec["form"] == "pair":
        return re.findall(r"\d+", stated(text) or "") == re.findall(r"\d+", spec["value"])
    return rules(spec["rules"], text)
