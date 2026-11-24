"""fit/dspark_data: `chuck export calls` rows and `fit distill generate`
answers -> token rows: the completion span is exactly the completion's
tokens, span kinds come from the template markers, and the split is a
deterministic function of the run id (a holdout prompt always valid)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from vqlab.core.source.chat_spans import Span
from vqlab.fit import dspark_data as data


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

    def decode(self, ids):
        return "".join(map(chr, ids))


def _call(run: str, model: str = "lab--Ornith-1.5-35B-A3B-q8") -> dict:
    return {"messages": [{"role": "system", "content": "be brief"},
                         {"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "completion": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "ok"},
                {"type": "tool_use", "name": "ls", "input": {"p": "."}}]},
            "meta": {"run_id": run, "model": model}}


def test_completion_span_is_the_completion(tmp_path):
    tok = CharTok()
    done = data.write(data.call_examples(tok, [_call("a")]), tmp_path)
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
    data.write(data.call_examples(CharTok(), calls), tmp_path)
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
    done = data.write(data.call_examples(Shuffled(), [_call("a"), _call("b", "other")],
                                         ("Ornith",)), tmp_path, models=("Ornith",))
    assert done.rows == 0
    assert dict(done.skipped or {}) == {"template_mismatch": 1, "model": 1}
    assert np.load(tmp_path / data.TOKENS).size == 0


def test_call_with_no_completion_is_skipped_and_counted(tmp_path):
    empty = {**_call("a"), "completion": None}
    done = data.write(data.call_examples(CharTok(), [empty, _call("b")]), tmp_path)
    assert done.rows == 1
    assert dict(done.skipped or {}) == {"no_completion": 1}


def _answers(tmp_path, holdout_id: str = "p1"):
    """A generate answer file (selfgen.answer_row records, CharTok ids) and
    its prompt file and record: p0 trains, `holdout_id` is marked holdout."""
    from vqlab.fit import selfgen
    tok = CharTok()
    prompts = [{"id": f"p{i}", "messages": [{"role": "user", "content": f"q{i}"}],
                "holdout": f"p{i}" == holdout_id} for i in range(2)]
    pf = tmp_path / "prompts.jsonl"
    pf.write_text("".join(json.dumps(r) + "\n" for r in prompts))
    recs = []
    for r in prompts:
        prompt = tok(tok.apply_chat_template(r["messages"], add_generation_prompt=True))
        answer = tok("<think>\nhmm\n</think>\n\nok")["input_ids"]
        recs.append(selfgen.answer_row(tok, r, prompt["input_ids"], answer, selfgen.STOP_EOS))
    af = tmp_path / "answers.jsonl"
    af.write_text("".join(json.dumps(r) + "\n" for r in recs))
    selfgen.answer_record_path(af).write_text(json.dumps({"model": "/m/Ornith-35B",
                                                          "served_name": None}))
    return af, pf, recs


def test_generate_answers_rows_match_a_hand_built_example(tmp_path):
    af, pf, recs = _answers(tmp_path)
    out = tmp_path / "out"
    done = data.write(data.answer_examples(CharTok(), af, pf), out,
                      data.held_out_prompts(pf))
    assert done.rows == 2 and not done.skipped
    ds = data.Dataset(out)
    r = ds.rows[0]
    prompt = "<|im_start|>user\nq0<|im_end|>\n<|im_start|>assistant\n"
    answer = "<think>\nhmm\n</think>\n\nok"
    assert (r.run_id, r.model) == ("p0", "Ornith-35B")
    assert ds.ids(r).tolist() == [ord(c) for c in prompt + answer] == recs[0]["tokens"]
    assert r.completion == (len(prompt), len(prompt) + len(answer))
    kinds = ds.kinds(r)
    assert set(kinds[:len(prompt)]) == {Span.PROMPT}
    assert kinds[len(prompt) + len("<think>\nh")] == Span.THINKING     # thinking kept
    assert kinds[-1] == Span.TEXT
    # the holdout prompt is valid whatever its hash says
    assert {x.run_id: x.split for x in ds.rows}["p1"] == data.VALID
    assert data.split_of("p0") == r.split


def test_generate_answers_holdout_and_refusals(tmp_path):
    af, pf, _ = _answers(tmp_path, holdout_id="p0")
    assert data.held_out_prompts(pf) == {"p0"}
    out = tmp_path / "out"
    data.write(data.answer_examples(CharTok(), af, pf, ("Other",)), out)
    assert json.loads((out / data.DATA).read_text())["skipped"] == {"model": 2}

    class Lossy(CharTok):            # decode does not round-trip: counted, never guessed
        def decode(self, ids):
            return super().decode(ids).replace("hmm", "hm")
    done = data.write(data.answer_examples(Lossy(), af, pf), tmp_path / "lossy")
    assert dict(done.skipped or {}) == {"retokenize_mismatch": 2}
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps({"id": "zz", "messages": []}) + "\n")
    with pytest.raises(SystemExit, match="answers no prompt"):
        list(data.answer_examples(CharTok(), af, other))


def test_data_cli_takes_calls_or_answers(tmp_path):
    from vqlab.fit import dspark
    a = dspark.parser().parse_args(["data", "--tokenizer", "t", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="--calls, or --answers"):
        dspark.cmd_data(a)
