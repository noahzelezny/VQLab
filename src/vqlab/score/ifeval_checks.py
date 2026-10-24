"""IFEval's verifiable instructions: one checker per instruction id.

`score gen-evals` scores the IFEval family with these. Each checker takes the
response (thinking already stripped) and the instruction's kwargs, as
IFEval's `input_data.jsonl` stores them, and returns pass/fail; this is the
STRICT variant (the response as written, no loose re-tries). An id with no
checker here (`language:response_language`, which needs a language
detector) is reported as unscored, never counted as a pass or a fail.

The checkers follow google-research's instruction_following_eval
(instructions.py, instructions_util.py) rule for rule: words are `\\w+` runs
(its nltk RegexpTokenizer(r"\\w+"), so no nltk is needed), sentences come
from its regex splitter (split_into_sentences, ported), paragraphs, bullets,
highlights, two_responses separators, end_checker's quote stripping and the
nth-paragraph indexing keep its edge cases. Where it needs a library the
vqlab env does not carry, the difference is named in NOT_OFFICIAL, and a
result touching one of those ids is labelled not official-equivalent.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable

Checker = Callable[[str, dict], bool]

CONSTRAINED_RESPONSES = ("My answer is yes.", "My answer is no.", "My answer is maybe.")

# Ids whose checker here is not the official one, and why.
NOT_OFFICIAL = {
    "change_case:english_lowercase": "official also requires langdetect to say English",
    "change_case:english_capital": "official also requires langdetect to say English",
    "change_case:capital_word_frequency": "words are \\w+ runs, not nltk.word_tokenize",
    "language:response_language": "unscored: needs langdetect",
}


def official_equivalent(ids: Iterable[str]) -> dict:
    """Whether a run over `ids` scored exactly as the official checkers would,
    and the differences it touched."""
    hit = {i: NOT_OFFICIAL[i] for i in sorted(set(ids)) if i in NOT_OFFICIAL}
    return {"official_equivalent": not hit, "differences": hit}


def _compare(value: int, relation: str, target: int) -> bool:
    """IFEval's two relations: "less than" is strict, "at least" is >=."""
    return value < target if relation == "less than" else value >= target


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text)


# instructions_util.split_into_sentences
_ALPHABETS = "([A-Za-z])"
_PREFIXES = "(Mr|St|Mrs|Ms|Dr)[.]"
_SUFFIXES = "(Inc|Ltd|Jr|Sr|Co)"
_STARTERS = (r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|"
             r"But\s|However\s|That\s|This\s|Wherever)")
_ACRONYMS = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
_WEBSITES = "[.](com|net|org|io|gov|edu|me)"
_DIGITS = "([0-9])"
_MULTIPLE_DOTS = r"\.{2,}"


def split_into_sentences(text: str) -> list[str]:
    """The official sentence splitter: periods inside titles, acronyms,
    decimals, sites and ellipses protected, then split after . ? !"""
    text = " " + text + "  "
    text = text.replace("\n", " ")
    text = re.sub(_PREFIXES, "\\1<prd>", text)
    text = re.sub(_WEBSITES, "<prd>\\1", text)
    text = re.sub(_DIGITS + "[.]" + _DIGITS, "\\1<prd>\\2", text)
    text = re.sub(_MULTIPLE_DOTS, lambda m: "<prd>" * len(m.group(0)) + "<stop>", text)
    text = text.replace("Ph.D.", "Ph<prd>D<prd>")
    text = re.sub(r"\s" + _ALPHABETS + "[.] ", " \\1<prd> ", text)
    text = re.sub(_ACRONYMS + " " + _STARTERS, "\\1<stop> \\2", text)
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]" + _ALPHABETS + "[.]",
                  "\\1<prd>\\2<prd>\\3<prd>", text)
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]", "\\1<prd>\\2<prd>", text)
    text = re.sub(" " + _SUFFIXES + "[.] " + _STARTERS, " \\1<stop> \\2", text)
    text = re.sub(" " + _SUFFIXES + "[.]", " \\1<prd>", text)
    text = re.sub(" " + _ALPHABETS + "[.]", " \\1<prd>", text)
    for a, b in ((".”", "”."), ('."', '".'), ('!"', '"!'), ('?"', '"?')):
        text = text.replace(a, b)
    for mark in ".?!":
        text = text.replace(mark, mark + "<stop>")
    sentences = [s.strip() for s in text.replace("<prd>", ".").split("<stop>")]
    return sentences[:-1] if sentences and not sentences[-1] else sentences


def _no_comma(text: str, _kw: dict) -> bool:
    return "," not in text


def _number_words(text: str, kw: dict) -> bool:
    return _compare(len(_words(text)), kw["relation"], int(kw["num_words"]))


def _number_sentences(text: str, kw: dict) -> bool:
    return _compare(len(split_into_sentences(text)), kw["relation"], int(kw["num_sentences"]))


def _number_paragraphs(text: str, kw: dict) -> bool:
    """Split on `***`; an empty first/last part is dropped, an empty middle
    one fails."""
    parts = re.split(r"\s?\*\*\*\s?", text)
    n = len(parts)
    for i, p in enumerate(parts):
        if not p.strip():
            if i not in (0, len(parts) - 1):
                return False
            n -= 1
    return n == int(kw["num_paragraphs"])


def _nth_paragraph_first_word(text: str, kw: dict) -> bool:
    """Split on blank lines; the count skips empty parts but the nth is
    indexed in the raw split, as the official checker does."""
    parts = re.split(r"\n\n", text)
    n_paras = sum(1 for p in parts if p.strip())
    nth = int(kw["nth_paragraph"])
    if nth > n_paras:
        return False
    para = parts[nth - 1].strip()
    if not para:
        return False
    word = para.split()[0].strip().lstrip("'").lstrip('"')
    first = ""
    for ch in word:
        if ch in {".", ",", "?", "!", "'", '"'}:
            break
        first += ch.lower()
    return n_paras == int(kw["num_paragraphs"]) and first == str(kw["first_word"]).lower()


def _number_bullet_lists(text: str, kw: dict) -> bool:
    stars = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", text, flags=re.MULTILINE)
    return len(stars) + len(dashes) == int(kw["num_bullets"])


def _title(text: str, _kw: dict) -> bool:
    return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", text))


def _json_format(text: str, _kw: dict) -> bool:
    body = text.strip()
    for fence in ("```json", "```Json", "```JSON", "```"):
        body = body.removeprefix(fence)
    body = body.removesuffix("```").strip()
    try:
        json.loads(body)
    except ValueError:
        return False
    return True


def _multiple_sections(text: str, kw: dict) -> bool:
    parts = re.split(rf"\s?{re.escape(kw['section_spliter'])}\s?\d+\s?", text)
    return len(parts) - 1 >= int(kw["num_sections"])


def _highlighted_sections(text: str, kw: dict) -> bool:
    n = sum(1 for h in re.findall(r"\*[^\n\*]*\*", text) if h.strip("*").strip())
    n += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", text)
             if h.removeprefix("**").removesuffix("**").strip())
    return n >= int(kw["num_highlights"])


def _constrained_response(text: str, _kw: dict) -> bool:
    return any(c in text.strip() for c in CONSTRAINED_RESPONSES)


def _lowercase(text: str, _kw: dict) -> bool:
    return text.islower()


def _capital(text: str, _kw: dict) -> bool:
    return text.isupper()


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
    """The response stripped of whitespace, then of surrounding quotes."""
    return text.strip().strip('"').lower().endswith(str(kw["end_phrase"]).strip().lower())


def _quotation(text: str, _kw: dict) -> bool:
    body = text.strip()
    return len(body) > 1 and body[0] == '"' and body[-1] == '"'


def _postscript(text: str, kw: dict) -> bool:
    marker = str(kw["postscript_marker"]).strip()
    pattern = {"P.P.S": r"\s*p\.\s?p\.\s?s.*$", "P.S.": r"\s*p\.\s?s\..*$"}.get(
        marker, rf"\s*{re.escape(marker.lower())}.*$")
    return bool(re.findall(pattern, text.lower(), flags=re.MULTILINE))


def _placeholders(text: str, kw: dict) -> bool:
    return len(re.findall(r"\[.*?\]", text)) >= int(kw["num_placeholders"])


def _repeat_prompt(text: str, kw: dict) -> bool:
    return text.strip().lower().startswith(str(kw["prompt_to_repeat"]).strip().lower())


def _two_responses(text: str, _kw: dict) -> bool:
    """Split on `******`; an empty first/last part (a leading or trailing
    separator) is allowed, an empty middle one fails."""
    parts = text.split("******")
    valid = []
    for i, p in enumerate(parts):
        if p.strip():
            valid.append(p)
        elif i not in (0, len(parts) - 1):
            return False
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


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
