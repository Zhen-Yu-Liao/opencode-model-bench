"""Check labeled answers independently of the prose verification paragraph."""
import re


def evaluate(spec, response):
    required = spec["fields"]
    labels = [*required, "CHECK"]
    rows, unknown, checking = {}, False, False
    order = []
    for line in response.strip().splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r"\s*([A-Za-z0-9]+)\s*[:：]\s*(.*?)\s*", line)
        if m and m[1].upper() in labels:
            label = m[1].upper()
            order.append(label)
            rows.setdefault(label, []).append(m[2])
            checking = label == "CHECK"
        elif checking:
            # Allow natural line wraps in the short verification paragraph.
            rows["CHECK"][-1] += " " + line.strip()
        else:
            unknown = True
    passed = {}
    for label, expected in required.items():
        got = rows.get(label, [])
        def normalized(value):
            return ",".join(x.strip().casefold() for x in value.replace("，", ",").split(","))
        passed[label] = len(got) == 1 and normalized(got[0]) == normalized(expected)
    proof = rows.get("CHECK", [""])[0]
    sentences = len([x for x in re.split(r"[。！？!?]+|\.(?:\s+|$)", proof) if x.strip()])
    format_ok = not unknown and order == labels and 0 < sentences <= spec["max_sentences"]
    correct = all(passed.values())
    points = sum(passed.values()) / len(required) if spec.get("partial") else float(correct and format_ok)
    return {"checks": passed, "format_ok": format_ok, "points": points, "max_points": 1.0,
            "pass": correct and (format_ok or bool(spec.get("partial")))}
