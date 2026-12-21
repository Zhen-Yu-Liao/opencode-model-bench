"""Local re-implementation of IFEval's verifiable instructions (strict, prompt level).

shortcut: sentences and capitalised words use regex tokenizers instead of NLTK, and the
English check is ASCII-only, so scores can differ slightly from the official evaluator.
"""
import json
import re

SKIPPED = {"language:response_language"}  # needs a language detector; pack builders drop these prompts


def rel(count, relation, n):
    return count < n if relation == "less than" else count >= n


def sentences(text):
    return len([s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if re.search(r"\w", s)])


def paragraphs_stars(value, n):
    parts = re.split(r"\s?\*\*\*\s?", value)
    count = len(parts)
    for i, part in enumerate(parts):
        if not part.strip():
            if i in (0, len(parts) - 1):
                count -= 1
            else:
                return False
    return count == n


def nth_first_word(value, num_paragraphs, nth_paragraph, first_word):
    parts = re.split(r"\n\n", value)
    count = len([p for p in parts if p.strip()])
    if nth_paragraph > count or not parts[nth_paragraph - 1].strip():
        return False
    word = parts[nth_paragraph - 1].strip().split()[0].strip().lstrip("'").lstrip('"')
    found = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        found += letter.lower()
    return count == num_paragraphs and found == first_word.lower()


def postscript(value, marker):
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + re.escape(marker.lower()) + r".*$"
    return bool(re.findall(pattern, value.lower(), flags=re.MULTILINE))


def highlights(value):
    single = [h for h in re.findall(r"\*[^\n\*]*\*", value) if h.strip("*").strip()]
    double = [h for h in re.findall(r"\*\*[^\n\*]*\*\*", value) if h.removeprefix("**").removesuffix("**").strip()]
    return len(single) + len(double)


def is_json(value):
    value = value.strip()
    for prefix in ("```json", "```Json", "```JSON", "```"):
        value = value.removeprefix(prefix)
    try:
        json.loads(value.removesuffix("```").strip())
        return True
    except (ValueError, RecursionError):
        return False


def two_responses(value):
    parts = value.split("******")
    kept = []
    for i, part in enumerate(parts):
        if not part.strip():
            if i not in (0, len(parts) - 1):
                return False
        else:
            kept.append(part)
    return len(kept) == 2 and kept[0].strip() != kept[1].strip()


RULES = {
    "keywords:existence": lambda v, keywords: all(re.search(k, v, re.I) for k in keywords),
    "keywords:frequency": lambda v, keyword, frequency, relation:
        rel(len(re.findall(re.escape(keyword), v, re.I)), relation, frequency),
    "keywords:forbidden_words": lambda v, forbidden_words:
        not any(re.search(r"\b" + re.escape(w) + r"\b", v, re.I) for w in forbidden_words),
    "keywords:letter_frequency": lambda v, letter, let_frequency, let_relation:
        rel(v.lower().count(letter.lower()), let_relation, let_frequency),
    "length_constraints:number_sentences": lambda v, num_sentences, relation:
        rel(sentences(v), relation, num_sentences),
    "length_constraints:number_paragraphs": lambda v, num_paragraphs: paragraphs_stars(v, num_paragraphs),
    "length_constraints:number_words": lambda v, num_words, relation:
        rel(len(re.findall(r"\w+", v)), relation, num_words),
    "length_constraints:nth_paragraph_first_word": nth_first_word,
    "detectable_content:number_placeholders": lambda v, num_placeholders:
        len(re.findall(r"\[.*?\]", v)) >= num_placeholders,
    "detectable_content:postscript": lambda v, postscript_marker: postscript(v, postscript_marker),
    "detectable_format:number_bullet_lists": lambda v, num_bullets:
        len(re.findall(r"^\s*\*[^\*].*$", v, re.M) + re.findall(r"^\s*-.*$", v, re.M)) == num_bullets,
    "detectable_format:constrained_response": lambda v:
        any(o in v.strip() for o in ("My answer is yes.", "My answer is no.", "My answer is maybe.")),
    "detectable_format:number_highlighted_sections": lambda v, num_highlights: highlights(v) >= num_highlights,
    "detectable_format:multiple_sections": lambda v, section_spliter, num_sections:
        len(re.split(r"\s?" + re.escape(section_spliter) + r"\s?\d+\s?", v)) - 1 >= num_sections,
    "detectable_format:json_format": lambda v: is_json(v),
    "detectable_format:title": lambda v:
        any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", v)),
    "combination:two_responses": lambda v: two_responses(v),
    "combination:repeat_prompt": lambda v, prompt_to_repeat:
        v.strip().lower().startswith(prompt_to_repeat.strip().lower()),
    "startend:end_checker": lambda v, end_phrase: v.strip().strip('"').lower().endswith(end_phrase.strip().lower()),
    "change_case:capital_word_frequency": lambda v, capital_frequency, capital_relation:
        rel(len([w for w in re.findall(r"\b\w+\b", v) if w.isupper()]), capital_relation, capital_frequency),
    "change_case:english_capital": lambda v: v.isupper() and v.isascii(),
    "change_case:english_lowercase": lambda v: v.islower() and v.isascii(),
    "punctuation:no_comma": lambda v: "," not in v,
    "startend:quotation": lambda v: len(v.strip()) > 1 and v.strip()[0] == '"' and v.strip()[-1] == '"',
}


def check(name, opts, value):
    opts = {k: v for k, v in (opts or {}).items() if v is not None}
    return bool(value.strip()) and RULES[name](value, **opts)
