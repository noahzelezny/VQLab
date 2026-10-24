"""score/ifeval_checks.py: each checker on a passing and a failing response."""
import pytest

from vqlab.score import ifeval_checks as C

CASES = [
    ("punctuation:no_comma", {}, "no commas here", "a, b"),
    ("length_constraints:number_words", {"relation": "less than", "num_words": 4},
     "one two", "one two three four"),
    ("length_constraints:number_sentences", {"relation": "at least", "num_sentences": 2},
     "It rained. We left.", "Just one."),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "p1\n***\np2", "p1"),
    ("length_constraints:nth_paragraph_first_word",
     {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"}, "a\n\nThen b", "a\n\nNow b"),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* a\n* b", "* a"),
    ("detectable_format:title", {}, "<<Title>> text", "Title text"),
    ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', "{a: 1}"),
    ("detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2},
     "Section 1\nx\nSection 2\ny", "Section 1\nx"),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*a* and *b*", "*a*"),
    ("detectable_format:constrained_response", {}, "My answer is yes.", "Yes"),
    ("change_case:english_lowercase", {}, "all lower", "Not lower"),
    ("change_case:english_capital", {}, "ALL CAPS", "Not caps"),
    ("change_case:capital_word_frequency", {"capital_relation": "at least", "capital_frequency": 2},
     "THE BIG dog", "The BIG dog"),
    ("keywords:existence", {"keywords": ["cat", "dog"]}, "a Cat and a dog", "a cat"),
    ("keywords:forbidden_words", {"forbidden_words": ["bad"]}, "good badge", "so bad"),
    ("keywords:frequency", {"keyword": "x", "frequency": 2, "relation": "at least"}, "x x", "x"),
    ("keywords:letter_frequency", {"letter": "z", "let_frequency": 2, "let_relation": "less than"},
     "z", "zzz"),
    ("startend:end_checker", {"end_phrase": "The end."}, "Story. The end.", "The end. Story."),
    ("startend:quotation", {}, '"quoted"', "not quoted"),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Hi\nP.S. bye", "Hi"),
    ("detectable_content:number_placeholders", {"num_placeholders": 2}, "[a] [b]", "[a]"),
    ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}, "Say hi. Hi!", "Hi!"),
    ("combination:two_responses", {}, "one ****** two", "one ****** one"),
]


def test_every_checker_has_a_case():
    assert {c[0] for c in CASES} == set(C.CHECKERS)


@pytest.mark.parametrize("iid,kw,good,bad", CASES)
def test_checker(iid, kw, good, bad):
    assert C.check(iid, good, kw) is True
    assert C.check(iid, bad, kw) is False


def test_unknown_id_and_null_kwargs():
    assert C.check("language:response_language", "hola", {"language": "es"}) is None
    assert C.check("punctuation:no_comma", "fine", {"num_words": None}) is True


@pytest.mark.parametrize("iid,kw,text,want", [
    # empty middle paragraph fails; empty edges are dropped
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "p1\n***\n\n***\np2", False),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "***\np1\n***\np2\n***", True),
    # the nth paragraph is indexed in the raw blank-line split
    ("length_constraints:nth_paragraph_first_word",
     {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"}, "a\n\n\n\nThen b", False),
    ("length_constraints:nth_paragraph_first_word",
     {"num_paragraphs": 1, "nth_paragraph": 1, "first_word": "it's"}, "\"It's, fine", False),
    ("length_constraints:nth_paragraph_first_word",
     {"num_paragraphs": 1, "nth_paragraph": 1, "first_word": "it"}, "\"It's, fine", True),
    # bullets: `*` not followed by `*`, and any `-` line
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "*a\n- b\n**bold**", True),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 1}, "** **", False),
    ("combination:two_responses", {}, "****** one ****** two", True),
    ("combination:two_responses", {}, "one ****** two ******", True),
    ("combination:two_responses", {}, "one ************ two", False),
    ("startend:end_checker", {"end_phrase": "The end."}, '"Story. The end."', True),
    ("change_case:english_lowercase", {}, "123 !", False),
    ("length_constraints:number_sentences", {"relation": "less than", "num_sentences": 2},
     "Dr. Smith paid $3.50 at example.com today.", True),
])
def test_official_edge_cases(iid, kw, text, want):
    assert C.check(iid, text, kw) is want


def test_sentence_splitter():
    assert C.split_into_sentences("Mr. Lee left. He said hi! Then? ok") == [
        "Mr. Lee left.", "He said hi!", "Then?", "ok"]


def test_official_equivalence_label():
    assert C.official_equivalent(["punctuation:no_comma"]) == {
        "official_equivalent": True, "differences": {}}
    lab = C.official_equivalent(["change_case:english_capital", "punctuation:no_comma"])
    assert not lab["official_equivalent"] and list(lab["differences"]) == [
        "change_case:english_capital"]
