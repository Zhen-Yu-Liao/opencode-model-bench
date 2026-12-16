"""Bounded rubric primitives. Numerical success does not verify evidence support."""
import math
import re


def decimal_eq(found, expected, tolerance=0):
    try:
        value = float(found)
    except (ValueError, TypeError, OverflowError):
        return False
    return math.isfinite(value) and math.isclose(value, expected, rel_tol=0, abs_tol=tolerance)


def decimal_value(value):
    if re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", value):
        return float(value.replace(",", ""))
    return None


def difference_answer(text, minuend, subtrahend, multiplier, citations, relative_tolerance):
    """Check an explicit subtraction/conversion; citation existence is not semantic entailment."""
    answer = re.findall(
        r"^\s*Answer\s*:\s*([+-]?[\d,.]+)\s+(?:US\$|USD)\s+billions?\s*$",
        text, re.I | re.M,
    )
    math_lines = re.findall(
        r"^\s*Calculation\s*:\s*(?:US\$\s*)?([\d,.]+)\s*(?:trillions?\s*)?"
        r"[-−]\s*(?:US\$\s*)?([\d,.]+)\s*(?:trillions?\s*)?=\s*(?:US\$\s*)?([\d,.]+)"
        r"\s+trillions?\s*=\s*([\d,.]+)\s*(?:US\$\s*)?billions?\s*$",
        text, re.I | re.M,
    )
    expected = (minuend - subtrahend) * multiplier
    fields = tuple(decimal_value(x) for x in math_lines[0]) if len(math_lines) == 1 else ()
    correctly_calculated = len(fields) == 4 and all(
        decimal_eq(x, exp, 1e-9) for x, exp in zip(fields, (minuend, subtrahend,
                                                           minuend - subtrahend, expected))
    )
    citation_present = dict.fromkeys(citations, False)
    for doc,page in citations:
        citation_present[doc,page] = bool(re.search(
            rf"^\s*[-*]\s*{re.escape(doc)}\s*,\s*PDF\s+page\s+{page}\b\s*:\s*\S",
            text, re.I | re.M,
        ))
    return {"answer_numeric_and_unit": len(answer) == 1 and decimal_eq(
                decimal_value(answer[0]), expected, abs(expected)*relative_tolerance),
            "calculation": correctly_calculated,
            "citation_labels_present": all(citation_present.values()),
            "citation_claim_entailment": None}
