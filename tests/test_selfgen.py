"""fit/selfgen.py: the shared self-generation pool (reselect + distill)."""
import json

import pytest

from vqlab.fit import selfgen
from vqlab.fit.vq_train import DistillError


def test_pool_cycles_prompts_and_truncates():
    calls = []

    def gen(p):
        calls.append(p)
        return [len(calls)] * 3

    pool, used = selfgen.generate_pool(gen, ["a", [7]], 7)
    assert pool == [1, 1, 1, 2, 2, 2, 3] and used == ["a", [7], "a"]


def test_pool_refusals():
    with pytest.raises(ValueError):
        selfgen.generate_pool(lambda p: [1], [], 4)
    with pytest.raises(RuntimeError):
        selfgen.generate_pool(lambda p: [], ["a"], 4)


def test_the_recipe_of_record_is_unchanged():
    # reselect's bank manifest records these; moving them moves its sha
    assert selfgen.SEEDS[:3] == ["The", "In", "A"] and len(selfgen.SEEDS) == 20
    assert (selfgen.TEMP, selfgen.MAX_PER_SEED) == (1.0, 512)


class _Tok:
    bos_token_id = 1

    def __init__(self, chat):
        self.chat = chat

    def apply_chat_template(self, msgs, add_generation_prompt, tokenize):
        if not self.chat:
            raise ValueError("no chat template")
        return [1, 5, 6]


def test_bare_prompts():
    assert selfgen.bare_prompts(_Tok(True)) == {"bos": [1], "chat": [1, 5, 6]}
    assert selfgen.bare_prompts(_Tok(False)) == {"bos": [1]}


def _answers(tmp_path, rows):
    f = tmp_path / "text.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return f


def test_text_rows_pack_by_holdout_and_drop_the_tail(tmp_path):
    f = _answers(tmp_path, [{"id": "a", "tokens": [1, 2, 3]},
                            {"id": "h", "holdout": True, "tokens": [9, 9, 9, 9]},
                            {"id": "b", "tokens": [4, 5, 6, 7, 8]}])
    rows, available = selfgen.text_rows(f, 4, False)
    assert rows.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]] and available == 2
    assert selfgen.text_rows(f, 4, True)[0].tolist() == [[9, 9, 9, 9]]
    assert selfgen.text_rows(f, 4, False, 1)[0].tolist() == [[1, 2, 3, 4]]


def test_text_rows_without_a_full_row_are_empty(tmp_path):
    f = _answers(tmp_path, [{"id": "a", "tokens": [1, 2]}])
    rows, available = selfgen.text_rows(f, 4, True)
    assert rows.shape == (0, 4) and available == 0


def test_shards_partition_the_prompts_stably():
    ids = [f"p{i}" for i in range(200)]
    halves = [{p for p in ids if selfgen.shard_of(p, 2) == s} for s in (0, 1)]
    assert halves[0] | halves[1] == set(ids) and not halves[0] & halves[1]
    assert 60 < len(halves[0]) < 140


def test_request_seed_is_a_31_bit_non_negative_int():
    seeds = {selfgen.request_seed(2**31 - 1, f"p{i}") for i in range(50)}
    assert all(0 <= s <= selfgen.SEED_MASK for s in seeds) and len(seeds) > 40
    assert selfgen.request_seed(7, "x") == selfgen.request_seed(7, "x")


class _ChatTok:
    def apply_chat_template(self, messages, add_generation_prompt, tokenize,
                            enable_thinking):
        return [100, 101] if enable_thinking else [100]


def test_served_answer_is_rendered_prompt_plus_completion_ids(monkeypatch):
    from vqlab.core.box import knurlogic_client as kc
    sent = {}

    def fake_post(url, doc, timeout, headers):
        sent.update(doc=doc, headers=headers)
        return {"choices": [{"finish_reason": "stop",
                             "logprobs": {"content": [{"id": 7}, {"id": 8}]}}],
                "usage": {"knurlogic": {"thinking": {"applied": "on",
                                                     "auto": {"stopped": True}}}}}
    monkeypatch.setattr(kc, "post", fake_post)
    how = selfgen.Sampling(max_tokens=16, temp=0.7, seed=1234)
    rec = selfgen.served_answer("http://x", "m", _ChatTok(), {"id": "q", "messages": []},
                                how)
    assert rec["tokens"] == [100, 101, 7, 8] and rec["finish"] == "stop"
    assert sent["doc"]["reasoning_effort"] == "auto" and sent["doc"]["logprobs"] is True
    assert sent["doc"]["seed"] == selfgen.request_seed(1234, "q")
    assert sent["headers"] == selfgen.NO_CACHE_KEEP


def test_generate_local_appends_one_line_per_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(selfgen, "batch_answers",
                        lambda model, tok, convs, *_a: [[1, 2]] * len(convs))
    out = tmp_path / "out.jsonl"
    todo = [{"id": "a", "messages": []}, {"id": "b", "messages": [], "holdout": True}]
    selfgen.generate_local(None, None, todo, out, selfgen.Sampling(4, 0.7, -1), 1,
                           lambda *_: None)
    recs = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert [r["id"] for r in recs] == ["a", "b"] and recs[1]["holdout"] is True
    assert recs[0]["tokens"] == [1, 2]


def _record(tmp_path, **over):
    prompts = tmp_path / "p.jsonl"
    if not prompts.exists():
        prompts.write_text("".join(json.dumps({"id": f"q{i}", "messages": []}) + "\n"
                                   for i in range(4)))
    how = selfgen.Sampling(**{"max_tokens": 8, "temp": 0.7, "seed": 1, **over})
    return selfgen.answer_record(how, tmp_path, None, "m", prompts, 0, 1)


def test_answer_record_is_written_then_must_match(tmp_path):
    out = tmp_path / "a.jsonl"
    selfgen.check_answer_record(out, _record(tmp_path))
    assert selfgen.answer_record_path(out).exists()
    out.write_text("")
    selfgen.check_answer_record(out, _record(tmp_path))
    with pytest.raises(DistillError, match="different sampling"):
        selfgen.check_answer_record(out, _record(tmp_path, temp=1.0))


def test_a_torn_tail_is_cut_and_targets_refuses_it_clearly(tmp_path):
    out = tmp_path / "a.jsonl"
    whole = json.dumps({"id": "q0", "tokens": [1, 2]}) + "\n"
    out.write_text(whole + '{"id": "q1", "tok')
    with pytest.raises(DistillError, match="torn line"):
        selfgen.text_rows(out, 2, False)
    selfgen.drop_torn_tail(out)
    assert out.read_text() == whole


def test_warn_unanswered_names_the_missing_prompts(tmp_path):
    out = tmp_path / "a.jsonl"
    selfgen.check_answer_record(out, _record(tmp_path))
    out.write_text(json.dumps({"id": "q0", "tokens": [1]}) + "\n")
    said = []
    selfgen.warn_unanswered(out, said.append)
    assert len(said) == 1 and "3 of 4 prompts are unanswered" in said[0]


def test_warn_unanswered_skips_a_selfgen_file(tmp_path):
    out = tmp_path / "selfgen.jsonl"
    out.write_text(json.dumps({"id": "selfgen-0", "tokens": [1]}) + "\n")
    selfgen.answer_record_path(out).write_text(json.dumps({"source": "teacher_selfgen"}))
    said = []
    selfgen.warn_unanswered(out, said.append)
    assert said == []


class _SeedTok:
    def encode(self, s):
        return [len(s)]


def _fake_continue(calls):
    """batch_continue stand-in: each prompt plus 3 ids drawn from mlx's RNG,
    so a batch's text depends on its seed exactly as sampling does."""
    import mlx.core as mx

    def go(model, tok, prompts, sampler, max_tokens, batch_size):
        calls.append(len(prompts))
        draw = mx.random.randint(0, 1000, (len(prompts), 3)).tolist()
        return [p + d for p, d in zip(prompts, draw, strict=True)]
    return go


def _selfgen(out, n_tokens, said=None):
    selfgen.selfgen_text(None, _SeedTok(), ["ab", [7, 8]], out, n_tokens, 1234, 1.0, 3, 2,
                         (said if said is not None else []).append)


def test_selfgen_text_batches_logs_and_writes_text_format(tmp_path, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(selfgen, "batch_continue", _fake_continue(calls))
    out, said = tmp_path / "selfgen.jsonl", []
    _selfgen(out, 20, said)
    recs = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert calls == [2, 2, 2] and len(recs) == 6
    assert [r["tokens"][:1] for r in recs[:2]] == [[2], [7]]     # seeds cycle
    assert sum(len(r["tokens"]) for r in recs) >= 20
    assert any(ln.startswith("  generated 6/") and "tok/s" in ln for ln in said)
    assert selfgen.text_rows(out, 4, False)[0].shape[1] == 4


def test_selfgen_text_resumes_a_killed_run_without_regenerating(tmp_path, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(selfgen, "batch_continue", _fake_continue(calls))
    whole, part = tmp_path / "whole.jsonl", tmp_path / "part.jsonl"
    _selfgen(whole, 20)
    lines = whole.read_text().splitlines(keepends=True)
    part.write_text("".join(lines[:3]) + lines[3][:5])      # killed mid-batch, torn
    calls.clear()
    _selfgen(part, 20)
    assert part.read_text() == whole.read_text() and calls == [2, 2]
    calls.clear()
    _selfgen(part, 20)                                      # finished: nothing to do
    assert calls == []


class _FramingTok:
    bos_token_id = 1

    def apply_chat_template(self, msgs, add_generation_prompt, tokenize):
        return [7, len(msgs[0]["content"]), 8]


def test_seeds_file_expands_weights_and_skips_comments(tmp_path):
    f = tmp_path / "topics.tsv"
    f.write_text("# header\n\nSQL window functions\nwriting a cover letter\t3\n  # code\nx\n")
    assert selfgen.read_seeds_file(f) == ["SQL window functions", *["writing a cover letter"] * 3,
                                          "x"]
    prompts, names = selfgen.prompts_for(_FramingTok(), "builtin", f)
    assert prompts == names and len(names) == 5      # no bare prompts beside a file


@pytest.mark.parametrize("body", ["", "# only a comment\n\n", "a\t0\n", "a\tmany\n"])
def test_a_seeds_file_without_seeds_or_with_a_bad_weight_is_refused(tmp_path, body):
    f = tmp_path / "topics.tsv"
    f.write_text(body)
    with pytest.raises(DistillError):
        selfgen.read_seeds_file(f)


def test_chat_framing_sends_each_seed_as_a_user_turn(tmp_path):
    f = tmp_path / "topics.tsv"
    f.write_text("abc\nde\t2\n")
    prompts, names = selfgen.prompts_for(_FramingTok(), "builtin", f, "chat")
    assert names == ["abc", "de", "de"]
    assert prompts == [[7, 3, 8], [7, 2, 8], [7, 2, 8]]
    prompts, names = selfgen.prompts_for(_FramingTok(), "text", None, "chat")
    assert names == selfgen.SEEDS and prompts[0] == [7, 3, 8]
