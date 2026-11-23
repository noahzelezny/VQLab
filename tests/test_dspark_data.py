"""fit/dspark_data: `chuck export calls` rows -> token rows: the completion
span is exactly the completion's tokens, span kinds come from the template
markers, and the split is a deterministic function of the run id."""
from __future__ import annotations

import json

import numpy as np

from vqlab.fit import dspark_data as data
from vqlab.score.agreement import Span


class CharTok:
    """A Qwen-marker chat template over characters (id = code point)."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False,
                            tokenize=False):
        out = []
        for m in messages:
            body = m["content"]
            if m["role"] == "assistant":
                think = m.get("reasoning_content")
                calls = "".join(f"<tool_call>{json.dumps(c['function'])}</tool_call>"
                                for c in m.get("tool_calls", []))
                body = (f"<think>\n{think}\n</think>\n\n" if think else "") + body + calls
            out.append(f"<|im_start|>{m['role']}\n{body}<|im_end|>\n")
        return "".join(out) + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        enc = {"input_ids": [ord(c) for c in text]}
        if return_offsets_mapping:
            enc["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return enc


def _call(run: str, model: str = "lab--Ornith-1.5-35B-A3B-q8") -> dict:
    return {"messages": [{"role": "system", "content": "be brief"},
                         {"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "completion": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "ok"},
                {"type": "tool_use", "name": "ls", "input": {"p": "."}}]},
            "meta": {"run_id": run, "model": model}}


def test_completion_span_is_the_completion(tmp_path):
    tok = CharTok()
    done = data.write(tok, [_call("a")], tmp_path)
    assert done.rows == 1
    ds = data.Dataset(tmp_path)
    r = ds.rows[0]
    ids = ds.ids(r)
    c0, c1 = r.completion
    text = "".join(map(chr, ids[c0:c1]))
    assert text.startswith("<think>\nhmm") and text.endswith("<|im_end|>")
    assert "".join(map(chr, ids[:c0])).endswith("<|im_start|>assistant\n")
    kinds = ds.kinds(r)
    assert set(kinds[:c0]) == {Span.PROMPT}
    assert Span.THINKING in kinds[c0:] and Span.TOOL_ARGS in kinds[c0:]
    assert r.kinds["THINKING"] > 0


def test_split_is_by_run_id_and_deterministic(tmp_path):
    runs = [f"run-{i}" for i in range(200)]
    splits = [data.split_of(r) for r in runs]
    assert splits == [data.split_of(r) for r in runs]
    assert 0 < splits.count(data.VALID) < 40               # ~5%
    assert data.split_of("x", frozenset({"x"})) == data.VALID
    calls = [_call(r) for r in runs[:20] for _ in range(2)]
    data.write(CharTok(), calls, tmp_path)
    by_run: dict[str, set] = {}
    for r in data.Dataset(tmp_path).rows:
        by_run.setdefault(r.run_id, set()).add(r.split)
    assert all(len(s) == 1 for s in by_run.values())


def test_model_filter_and_template_mismatch(tmp_path):
    class Shuffled(CharTok):
        def apply_chat_template(self, messages, tools=None, add_generation_prompt=False,
                                tokenize=False):
            text = super().apply_chat_template(messages, tools, add_generation_prompt)
            return text if add_generation_prompt else "X" + text
    done = data.write(Shuffled(), [_call("a"), _call("b", "other")], tmp_path,
                      models=("Ornith",))
    assert done.rows == 0
    assert dict(done.skipped or {}) == {"template_mismatch": 1, "model": 1}
    assert np.load(tmp_path / data.TOKENS).size == 0


def test_call_with_no_completion_is_skipped_and_counted(tmp_path):
    empty = {**_call("a"), "completion": None}
    done = data.write(CharTok(), [empty, _call("b")], tmp_path)
    assert done.rows == 1
    assert dict(done.skipped or {}) == {"no_completion": 1}
