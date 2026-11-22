"""score agreement: span classifier, trace mapping, run lengths, the
speculative simulation and the cache checks, all on synthetic data."""
from __future__ import annotations

import numpy as np
import pytest

from vqlab.score import agreement as ag
from vqlab.score.agreement import Span

CONV = ("<|im_start|>system\nbe brief<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nhmm\n</think>\n\nok\n1. read it\n"
        "<tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nout\n</tool_response><|im_end|>\n")


def _at(text: str, needle: str) -> int:
    return text.index(needle)


def test_classify_marks_each_span():
    c = ag.classify(CONV)
    assert c[_at(CONV, "be brief")] == Span.PROMPT
    assert c[_at(CONV, "hmm")] == Span.THINKING
    assert c[_at(CONV, "ok")] == Span.TEXT
    assert c[_at(CONV, "1. read")] == Span.PLAN
    assert c[_at(CONV, "<function=f>")] == Span.TOOL_ARGS
    assert c[_at(CONV, "out\n")] == Span.TOOL_RESULT
    assert c[_at(CONV, "<|im_start|>user")] == Span.PROMPT


def test_classify_unclosed_think_runs_to_turn_end():
    t = "<|im_start|>assistant\n<think>\nstill going"
    assert ag.classify(t)[_at(t, "going")] == Span.THINKING


def test_trace_messages_maps_chuck_records():
    recs = [{"kind": "session_start",
             "messages": [{"role": "system", "content": "s"},
                          {"role": "user", "content": "u"}],
             "tools": [{"name": "f", "description": "d",
                        "input_schema": {"type": "object"}}]},
            {"kind": "model"},
            {"kind": "message", "role": "assistant",
             "content": [{"type": "thinking", "thinking": "t"},
                         {"type": "text", "text": "x"},
                         {"type": "tool_use", "id": "1", "name": "f",
                          "input": {"a": 1}}]},
            {"kind": "message", "role": "user",
             "content": [{"type": "tool_result", "tool_use_id": "1",
                          "content": "r"}]}]
    msgs, tools = ag.trace_messages(recs)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool"]
    assert msgs[2] == {"role": "assistant", "content": "x",
                       "reasoning_content": "t",
                       "tool_calls": [{"type": "function",
                                       "function": {"name": "f",
                                                    "arguments": {"a": 1}}}]}
    assert msgs[3]["content"] == "r"
    assert tools[0]["function"]["parameters"] == {"type": "object"}


def test_token_spans_take_first_character():
    chars = np.array([Span.PROMPT, Span.THINKING, Span.THINKING, Span.TEXT],
                     dtype=np.int8)
    got = ag.token_spans(chars, [(0, 1), (1, 3), (3, 4), (4, 4)])
    assert got.tolist() == [Span.PROMPT, Span.THINKING, Span.TEXT, Span.PROMPT]


class _Tok:
    """A fake tokenizer: one id per character, optional BOS."""
    def __init__(self, bos=None, lie=False):
        self.bos_token_id, self.lie = bos, lie

    def encode(self, text):
        return [ord(ch) for ch in text]

    def __call__(self, text, return_offsets_mapping=True):
        ids = self.encode(text)
        return {"input_ids": ids[1:] if self.lie else ids,
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_corpus_spans_bos_led_like_corpus_ids():
    ids, spans = ag.corpus_spans(_Tok(bos=1), CONV)
    assert ids[0] == 1 and len(ids) == len(CONV) + 1
    assert spans[0] == Span.PROMPT and len(spans) == len(ids)


def test_corpus_spans_refuses_mismatched_offsets():
    with pytest.raises(SystemExit):
        ag.corpus_spans(_Tok(lie=True), CONV)


def test_top1_reads_unsorted_topk():
    idx = np.array([[5, 7, 9], [1, 2, 3]])
    lp = np.array([[-3.0, -0.1, -2.0], [-0.5, -1.0, -9.0]])
    assert ag.top1(idx, lp).tolist() == [7, 1]


def test_runs_and_segments():
    m = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1], bool)
    assert ag.runs(m).tolist() == [2, 3, 1]
    assert [(s.start, s.stop) for s in ag.segments(m)] == [(0, 2), (3, 6), (8, 9)]


def test_simulate_counts_accepted_and_bonus():
    m = np.array([1, 1, 0, 1, 1, 1, 1, 1], bool)
    r = ag.simulate(m, 4)
    # block 1: 2 accepted + 1 from the verifier (pos 0-2); block 2: 4 + 1 would
    # pass the end, so it emits the 5 positions left
    assert (r.blocks, r.accepted, r.emitted) == (2, 6, 8)


def test_speedup_formula():
    r = ag.Blocks(blocks=2, accepted=6, emitted=8)
    assert ag.speedup(r, 4, 0.25, 1.0) == pytest.approx(4 / 2.0)


def test_agreement_excludes_tool_results_from_headline():
    a = np.array([1, 2, 3, 4, 5, 6])
    b = np.array([1, 2, 0, 0, 5, 6])
    spans = np.array([Span.TEXT, Span.TEXT, Span.TOOL_RESULT, Span.TOOL_RESULT,
                      Span.THINKING, Span.THINKING], dtype=np.int8)
    rep = ag.agreement(a, b, spans, 0.1, 1.0)
    assert rep["headline"]["agreement"] == 1.0
    assert rep["headline"]["runs"] == 2       # split at the excluded gap
    assert rep["by_span"]["TOOL_RESULT"]["agreement"] == 0.0
    assert rep["all_positions"]["agreement"] == pytest.approx(4 / 6)
    assert set(rep["speculative"]) == {"4", "8", "16"}


def test_check_same_tokens_refuses():
    with pytest.raises(SystemExit):
        ag.check_same_tokens(np.array([1, 2]), np.array([1, 3]))
    ag.check_same_tokens(np.array([1, 2]), np.array([1, 2]))


def test_position_spans_shift_and_check(tmp_path):
    side = tmp_path / "c.txt.spans.npz"
    np.savez(side, ids=np.array([9, 8, 7, 6]), spans=np.array([0, 1, 2, 3], np.int8))
    assert ag.position_spans(side, np.array([9, 8, 7])).tolist() == [1, 2]
    with pytest.raises(SystemExit):
        ag.position_spans(side, np.array([9, 9, 7]))
