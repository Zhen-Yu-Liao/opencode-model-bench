"""The legacy BFCL case's finite, deterministic tools (no shell or network)."""
import math
import re

EPS0 = 8.8541878188e-12
SPECS = {
    "resistance_calculator": ("Calculate resistance using current I (A), voltage V (V).", "I V"),
    "capacitance_calculator": ("Calculate parallel-plate capacitance using plate area A (m²), "
                              "distance d (m) and optional dielectric constant K (default 1).", "A d K"),
    "magnetic_field": ("Calculate magnetic field using current I (A) and distance r (m).", "I r"),
}


def shapes():
    for name, (description, fields) in SPECS.items():
        props = {k: {"type": "integer" if k == "A" else "number"} for k in fields.split()}
        yield name, description, props, [k for k in props if k != "K"]


def number(n):
    return type(n) in (int, float) and abs(n) <= 1e100 and math.isfinite(n)


def dispatch(name, args):
    if name not in SPECS or not isinstance(args, dict):
        raise ValueError("Unknown engineering tool")
    keys = set(SPECS[name][1].split())
    if set(args) - keys or keys - {"K"} - set(args) or not all(map(number, args.values())):
        raise ValueError("Invalid tool arguments")
    if name == "capacitance_calculator":
        a,d,k=args["A"],args["d"],args.get("K",1.0)
        if a <= 0 or int(a) != a or d <= 0 or k <= 0:
            raise ValueError("Expected positive integer area and positive distance/dielectric")
        f = EPS0*k*a/d
        value = {"capacitance_farads": f, "capacitance_nanofarads": f*1e9}
    elif name == "resistance_calculator":
        if not args["I"]:
            raise ValueError("Current cannot be zero")
        value = {"resistance_ohms": args["V"]/args["I"]}
    else:
        if args["r"] <= 0:
            raise ValueError("Radial distance must be positive")
        value = {"magnetic_field_tesla": 2e-7*args["I"]/args["r"]}
    if not all(map(number,value.values())):
        raise ValueError("Non-finite tool result")
    return value


def final_capacitance(answer, farads):
    rewritten = re.sub(r"\\(?:text|mathrm)\{([^{}]+)\}",r"\1",answer)
    rewritten = rewritten.replace(r"\times","×").replace(r"\,"," ").replace(r"\ "," ").replace("$","")
    chosen = re.findall(r"(?im)^\s*(?:final(?: answer)?|answer|答案)\s*[:：]\s*(.+)$",rewritten)
    if len(chosen)>1:
        return False
    if chosen:
        rewritten=chosen[0]
    rewritten = re.sub(r"\s*[×x*]\s*10\s*\^\s*\{?\s*([-+]?\d{1,3})\s*\}?",r"e\1",rewritten)
    hits = [float(n)*(1e-9 if u.lower().startswith("n") else 1.0) for n,u in
            re.findall(r"(?<![\w.])([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(nF|F|nanofarads?|farads?)\b",rewritten,re.I)]
    return bool(hits) and all(math.isclose(x,farads,rel_tol=5e-4,abs_tol=0) for x in hits)
