"""IFEval's verifiable instructions: one checker per instruction id.

`score gen-evals` scores the IFEval family with these. Each checker takes the
response (thinking already stripped) and the instruction's kwargs, as
IFEval's `input_data.jsonl` stores them, and returns pass/fail; this is the
STRICT variant (the response as written, no loose re-tries). An id with no
checker here (e.g. `language:response_language`, which needs a language
detector) is reported as unscored, never counted as a pass or a fail.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable

Checker = Callable[[str, dict], bool]

CONSTRAINED_RESPONSES = ("My answer is yes.", "My answer is no.", "My answer is maybe.")


def _compare(value: int, relation: str, target: int) -> bool:
    """IFEval's two relations: "less than" is strict, "at least" is >=."""
    return value < target if relation == "less than" else value >= target


def _words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _paragraphs_by_rule(text: str) -> list[str]:
    """Paragraphs split by the markdown divider `***` (number_paragraphs)."""
    return [p for p in re.split(r"\s*\*\*\*\s*", text.strip()) if p.strip()]


def _paragraphs_by_blank(text: str) -> list[str]:
    """Paragraphs split by blank lines (nth_paragraph_first_word)."""
    return [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def _no_comma(text: str, _kw: dict) -> bool:
    return "," not in text


def _number_words(text: str, kw: dict) -> bool:
    return _compare(len(_words(text)), kw["relation"], int(kw["num_words"]))


def _number_sentences(text: str, kw: dict) -> bool:
    return _compare(len(_sentences(text)), kw["relation"], int(kw["num_sentences"]))


def _number_paragraphs(text: str, kw: dict) -> bool:
    return len(_paragraphs_by_rule(text)) == int(kw["num_paragraphs"])


def _nth_paragraph_first_word(text: str, kw: dict) -> bool:
    paras = _paragraphs_by_blank(text)
    n = int(kw["nth_paragraph"])
    if len(paras) != int(kw["num_paragraphs"]) or not 1 <= n <= len(paras):
        return False
    first = re.sub(r"[^\w]", "", paras[n - 1].split()[0]).lower() if paras[n - 1].split() else ""
    return first == str(kw["first_word"]).lower()


def _number_bullet_lists(text: str, kw: dict) -> bool:
    bullets = re.findall(r"^\s*[*-]\s+\S", text, flags=re.MULTILINE)
    return len(bullets) == int(kw["num_bullets"])


def _title(text: str, _kw: dict) -> bool:
    return any(t.strip() for t in re.findall(r"<<([^\n]+?)>>", text))


def _json_format(text: str, _kw: dict) -> bool:
    body = text.strip()
    body = re.sub(r"^```(?:json|Json|JSON)?\s*", "", body)
    body = re.sub(r"\s*```$", "", body)
    try:
        json.loads(body)
    except ValueError:
        return False
    return True


def _multiple_sections(text: str, kw: dict) -> bool:
    parts = re.split(rf"\s?{re.escape(kw['section_spliter'])}\s?\d+\s?", text)
    return len(parts) - 1 >= int(kw["num_sections"])


def _highlighted_sections(text: str, kw: dict) -> bool:
    marks = [m for m in re.findall(r"\*[^\n*]+\*", text) if m.strip("* ")]
    marks += [m for m in re.findall(r"\*\*[^\n*]+\*\*", text) if m.strip("* ")]
    return len(marks) >= int(kw["num_highlights"])


def _constrained_response(text: str, _kw: dict) -> bool:
    return any(c in text.strip() for c in CONSTRAINED_RESPONSES)


def _lowercase(text: str, _kw: dict) -> bool:
    return text == text.lower()


def _capital(text: str, _kw: dict) -> bool:
    return text == text.upper()


def _capital_word_frequency(text: str, kw: dict) -> bool:
    caps = [w for w in _words(text) if w.isupper()]
    return _compare(len(caps), kw["capital_relation"], int(kw["capital_frequency"]))


def _keywords_exist(text: str, kw: dict) -> bool:
    return all(re.search(re.escape(k), text, flags=re.IGNORECASE) for k in kw["keywords"])


def _forbidden_words(text: str, kw: dict) -> bool:
    return not any(re.search(rf"\b{re.escape(w)}\b", text, flags=re.IGNORECASE)
                   for w in kw["forbidden_words"])


def _keyword_frequency(text: str, kw: dict) -> bool:
    n = len(re.findall(re.escape(kw["keyword"]), text, flags=re.IGNORECASE))
    return _compare(n, kw["relation"], int(kw["frequency"]))


def _letter_frequency(text: str, kw: dict) -> bool:
    n = text.lower().count(str(kw["letter"]).lower())
    return _compare(n, kw["let_relation"], int(kw["let_frequency"]))


def _end_checker(text: str, kw: dict) -> bool:
    return text.strip().lower().endswith(str(kw["end_phrase"]).strip().lower())


def _quotation(text: str, _kw: dict) -> bool:
    body = text.strip()
    return len(body) > 1 and body[0] == '"' and body[-1] == '"'


def _postscript(text: str, kw: dict) -> bool:
    marker = str(kw["postscript_marker"]).strip()
    pattern = r"\s*p\.\s?p\.\s?s.*$" if marker.lower() == "p.p.s" else (
        r"\s*p\.\s?s\..*$" if marker.lower() == "p.s." else rf"\s*{re.escape(marker.lower())}.*$")
    return bool(re.findall(pattern, text.lower(), flags=re.MULTILINE))


def _placeholders(text: str, kw: dict) -> bool:
    return len(re.findall(r"\[.*?\]", text)) >= int(kw["num_placeholders"])


def _repeat_prompt(text: str, kw: dict) -> bool:
    return text.strip().lower().startswith(str(kw["prompt_to_repeat"]).strip().lower())


def _two_responses(text: str, _kw: dict) -> bool:
    parts = [p.strip() for p in text.split("******")]
    return len(parts) == 2 and all(parts) and parts[0] != parts[1]


CHECKERS: dict[str, Checker] = {
    "punctuation:no_comma": _no_comma,
    "length_constraints:number_words": _number_words,
    "length_constraints:number_sentences": _number_sentences,
    "length_constraints:number_paragraphs": _number_paragraphs,
    "length_constraints:nth_paragraph_first_word": _nth_paragraph_first_word,
    "detectable_format:number_bullet_lists": _number_bullet_lists,
    "detectable_format:title": _title,
    "detectable_format:json_format": _json_format,
    "detectable_format:multiple_sections": _multiple_sections,
    "detectable_format:number_highlighted_sections": _highlighted_sections,
    "detectable_format:constrained_response": _constrained_response,
    "change_case:english_lowercase": _lowercase,
    "change_case:english_capital": _capital,
    "change_case:capital_word_frequency": _capital_word_frequency,
    "keywords:existence": _keywords_exist,
    "keywords:forbidden_words": _forbidden_words,
    "keywords:frequency": _keyword_frequency,
    "keywords:letter_frequency": _letter_frequency,
    "startend:end_checker": _end_checker,
    "startend:quotation": _quotation,
    "detectable_content:postscript": _postscript,
    "detectable_content:number_placeholders": _placeholders,
    "combination:repeat_prompt": _repeat_prompt,
    "combination:two_responses": _two_responses,
}


def check(instruction_id: str, response: str, kwargs: dict | None) -> bool | None:
    """One instruction's verdict on `response`; None when no checker exists.
    Null-valued kwargs (the HF copy pads every key) are dropped first."""
    fn = CHECKERS.get(instruction_id)
    if fn is None:
        return None
    return fn(response, {k: v for k, v in (kwargs or {}).items() if v is not None})
