"""fit/distill.py: the CLI surface, targets-cache resume rules and the
export refusals (the training round trip is test_distill_train.py)."""
import json

import pytest

from vqlab.commands import resolve, selftest_route
from vqlab.fit import distill


def test_namespaced_and_routed():
    assert resolve(["fit", "distill", "train"]) == ("distill", ["train"])
    assert selftest_route("distill", ["selftest"]) == "vqlab.selftest.distill_checks"


def test_parser_defaults():
    a = distill.parser().parse_args(["train", "--artifact", "a", "--targets", "t", "--out", "o"])
    assert (a.train, a.seed, a.temp, a.parity_tokens) == ("codebooks,scales", 1234, 2.0, 16)
    a = distill.parser().parse_args(["targets", "--teacher", "t", "--out", "o"])
    assert (a.seeds, a.top_k, a.seed) == ("builtin", 1024, 1234)


def test_targets_dry_run_loads_nothing(capsys):
    assert distill.main(["targets", "--teacher", "/nowhere", "--out", "/nowhere/c",
                         "--dry-run"]) == 0
    assert "DRY RUN" in capsys.readouterr().out


def test_distinct_ngrams():
    assert distill.distinct_ngrams([1, 2, 1, 2, 1, 2], 2) == pytest.approx(2 / 5)
    assert distill.distinct_ngrams([1, 2, 3, 4], 3) == 1.0


def test_split_done(tmp_path):
    d = tmp_path / "c"
    assert distill._split_done(d, 4, 16, 8, 1234) is False
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"source": "teacher_selfgen", "num_samples": 4,
                                             "seq_len": 16, "top_k": 8, "gen_seed": 1234}))
    assert distill._split_done(d, 4, 16, 8, 1234) is True
    with pytest.raises(SystemExit, match="different"):
        distill._split_done(d, 4, 16, 8, 99)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "junk").write_text("")
    with pytest.raises(SystemExit, match="no cache meta"):
        distill._split_done(tmp_path / "x", 4, 16, 8, 1234)


def test_export_refuses_an_unfinished_run(tmp_path):
    (tmp_path / distill.RUN_JSON).write_text("{}")
    (tmp_path / "state.json").write_text(json.dumps({"step": 3, "done": False}))
    with pytest.raises(SystemExit, match="not finished"):
        distill.main(["export", "--run", str(tmp_path), "--out", str(tmp_path / "o")])


def _answers(tmp_path, rows):
    f = tmp_path / "text.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return f


def test_text_rows_pack_by_holdout_and_drop_the_tail(tmp_path):
    f = _answers(tmp_path, [{"id": "a", "tokens": [1, 2, 3]},
                            {"id": "h", "holdout": True, "tokens": [9, 9, 9, 9]},
                            {"id": "b", "tokens": [4, 5, 6, 7, 8]}])
    assert distill.text_rows(f, 4, False, 10).tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert distill.text_rows(f, 4, True, 10).tolist() == [[9, 9, 9, 9]]
    assert distill.text_rows(f, 4, False, 1).tolist() == [[1, 2, 3, 4]]


def test_text_rows_refuse_a_split_without_a_row(tmp_path):
    f = _answers(tmp_path, [{"id": "a", "tokens": [1, 2]}])
    with pytest.raises(SystemExit, match="under one"):
        distill.text_rows(f, 4, True, 10)


def test_generate_parser_defaults():
    a = distill.parser().parse_args(["generate", "--model", "m", "--prompts", "p", "--out", "o"])
    assert (a.batch_size, a.max_tokens, a.seed) == (32, 1024, 1234)


def test_shards_partition_the_prompts_stably():
    ids = [f"p{i}" for i in range(200)]
    halves = [{p for p in ids if distill.shard_of(p, 2) == s} for s in (0, 1)]
    assert halves[0] | halves[1] == set(ids) and not halves[0] & halves[1]
    assert all(distill.shard_of(p, 2) == distill.shard_of(p, 2) for p in ids)
    assert 60 < len(halves[0]) < 140


class _Tok:
    def apply_chat_template(self, messages, add_generation_prompt, tokenize, enable_thinking):
        return [100, 101] if enable_thinking else [100]


def test_served_answer_is_rendered_prompt_plus_completion_ids(monkeypatch):
    from vqlab.core.box import knurlogic_client as kc
    sent = {}

    def fake_post(url, doc, timeout, headers):
        sent.update(doc=doc, headers=headers)
        return {"choices": [{"finish_reason": "stop",
                             "logprobs": {"content": [{"id": 7}, {"id": 8}]}}],
                "usage": {"knurlogic": {"thinking": {"applied": "on", "auto": {"stopped": True}}}}}
    monkeypatch.setattr(kc, "post", fake_post)
    a = distill.parser().parse_args(["generate", "--model", "m", "--prompts", "p", "--out", "o",
                                     "--endpoint", "http://x"])
    rec = distill.served_answer("http://x", "m", _Tok(), {"id": "q", "messages": []}, a)
    assert rec["tokens"] == [100, 101, 7, 8] and rec["finish"] == "stop"
    assert sent["doc"]["reasoning_effort"] == "auto" and sent["doc"]["logprobs"] is True
    assert sent["headers"] == distill.NO_CACHE_KEEP
