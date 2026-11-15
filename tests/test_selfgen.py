"""fit/selfgen.py: the shared self-generation pool (reselect + distill)."""
import json

import pytest

from vqlab.core.source import mem_estimate
from vqlab.fit import selfgen
from vqlab.fit.vq_train import DistillError
from vqlab.util.fs import GIB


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

    def decode(self, ids):
        return " ".join(map(str, ids))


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
    assert rec["stop"] == selfgen.STOP_EOS
    assert rec["prompt_tokens"] == 2 and rec["answer"] == "7 8"
    assert rec["messages"] == []
    assert sent["doc"]["reasoning_effort"] == "auto" and sent["doc"]["logprobs"] is True
    assert sent["doc"]["reasoning_loop"] is True
    assert sent["doc"]["seed"] == selfgen.request_seed(1234, "q")
    assert sent["headers"] == selfgen.NO_CACHE_KEEP


def test_generate_local_appends_one_line_per_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(selfgen, "continuous_answers",
                        lambda model, tok, prompts, *_a: ((i, [1, 2]) for i in (1, 0)))
    out = tmp_path / "out.jsonl"
    todo = [{"id": "a", "messages": []}, {"id": "b", "messages": [], "holdout": True}]
    selfgen.generate_local(None, _Tiny, selfgen.fresh_jobs(_Tiny, todo), out,
                           selfgen.Sampling(2, 0.7, -1), 1, lambda *_: None)
    recs = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert [r["id"] for r in recs] == ["b", "a"] and recs[0]["holdout"] is True
    assert recs[1]["tokens"] == [1, 2]
    assert recs[1]["stop"] == selfgen.STOP_LENGTH   # two answer ids at a cap of two


def test_stop_of_reads_stop_then_finish_then_the_cap():
    rec = {"tokens": [1, 2, 3, 4], "prompt_tokens": 1}
    assert selfgen.stop_of({**rec, "stop": "eos"}, 3) == selfgen.STOP_EOS
    assert selfgen.stop_of({**rec, "finish": "length"}, None) == selfgen.STOP_LENGTH
    assert selfgen.stop_of({**rec, "finish": "stop"}, 3) == selfgen.STOP_EOS
    assert selfgen.stop_of(rec, 3) == selfgen.STOP_LENGTH      # three answer ids, cap 3
    assert selfgen.stop_of(rec, 4) == selfgen.STOP_EOS
    assert selfgen.stop_of(rec, None) is None


# qwen3.8-27B's text config, the shape that swapped a 96 GB box at batch 32
QWEN_27B = {"num_hidden_layers": 64, "full_attention_interval": 4,
            "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
            "hidden_size": 5120, "vocab_size": 248320, "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48}


def test_kv_bytes_count_only_full_attention_layers():
    assert mem_estimate.full_attention_layers(QWEN_27B) == 16
    assert mem_estimate.kv_bytes_per_token(QWEN_27B) == 2 * 16 * 4 * 256 * 2     # 64 KiB
    typed = {**QWEN_27B, "layer_types": ["linear_attention"] * 60 + ["full_attention"] * 4}
    assert mem_estimate.full_attention_layers(typed) == 4
    dense = {"num_hidden_layers": 2, "num_attention_heads": 4, "hidden_size": 32,
             "vocab_size": 40}
    assert mem_estimate.kv_bytes_per_token(dense) == 2 * 2 * 4 * 8 * 2
    assert mem_estimate.recurrent_bytes_per_sequence(dense) == 0


def test_memory_estimate_adds_weights_kv_state_and_logits():
    state = 48 * (3 * (2 * 16 * 128 + 48 * 128) * 2 + 48 * 128 * 128 * 4)
    assert mem_estimate.recurrent_bytes_per_sequence(QWEN_27B) == state
    got = selfgen.memory_estimate(10, {"text_config": QWEN_27B}, 32, 192, 8000)
    # every row padded to 8192 (a whole number of 256-token steps), twice for a recycle
    assert got == 10 + 2 * (32 * 8192 * 65536 + 32 * state) + 32 * 248320 * 8


# the 27B bf16 writer: what the old estimate (66.5 GiB at batch 12, 16384
# tokens, a ~400-token longest prompt) charged for weights
WEIGHTS_27B = int(52.4 * GIB)


@pytest.mark.parametrize(("batch", "max_tokens", "fits"),
                         [(12, 16384, False), (16, 4096, True), (6, 16384, True)])
def test_the_27b_estimate_pauses_what_died_and_passes_what_ran(monkeypatch, batch,
                                                               max_tokens, fits):
    """Batch 12 at 16384 died twice under an MLX limit of 79.2 GiB (83.2
    available less the guard's 4 GiB headroom); batch 16 at 4096 and batch 6
    at 16384 ran. Priced from the arch config alone."""
    from vqlab.core.box import memory
    monkeypatch.setattr(memory, "available_bytes", lambda: int(83.2 * GIB))
    need = selfgen.memory_estimate(WEIGHTS_27B, {"text_config": QWEN_27B}, batch, 400,
                                   max_tokens)
    assert memory.check_bytes(need)[0] is fits


class _Tiny:
    """A tokenizer for the tiny model: six end tokens, so answers end at
    different lengths and the batch refills."""
    eos_token_ids = frozenset(range(6))

    @staticmethod
    def decode(_ids):
        return ""

    @staticmethod
    def apply_chat_template(messages, add_generation_prompt, tokenize):
        return [int(m["content"]) for m in messages]


PROMPTS = [[7 + i, 9, 11 + 2 * i][: 1 + i % 3] for i in range(9)]


@pytest.fixture(scope="module")
def tiny():
    """A 2-layer llama on the CPU, seeded so its greedy answers end early
    for some prompts (indices 5 and 6) and run to the cap for the rest."""
    import mlx.core as mx
    from mlx_lm.models import llama
    with mx.stream(mx.cpu):
        mx.random.seed(2)
        m = llama.Model(llama.ModelArgs(
            model_type="llama", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
            num_attention_heads=4, rms_norm_eps=1e-5, vocab_size=40, num_key_value_heads=2))
        mx.eval(m.parameters())
    return m


def test_continuous_batching_is_greedy_equal_to_fixed_batches(tiny, cpu):
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler
    greedy = make_sampler(temp=0.0)
    fixed = []
    for i in range(0, len(PROMPTS), 3):        # the old path: one call per batch
        part = PROMPTS[i:i + 3]
        o = batch_generate(tiny, _Tiny, part, max_tokens=12, return_token_ids=True,
                           sampler=greedy, completion_batch_size=3)
        fixed += [p + a for p, a in zip(part, o.token_ids, strict=True)]
    assert len({len(f) for f in fixed}) > 2     # answers of different lengths
    assert selfgen.batch_continue(tiny, _Tiny, PROMPTS, greedy, 12, 3) == fixed


def test_a_finished_sequence_admits_the_next_prompt(tiny, cpu):
    from mlx_lm.sample_utils import make_sampler
    order = [i for i, _ in selfgen.continuous_answers(tiny, _Tiny, PROMPTS,
                                                      make_sampler(temp=0.0), 12, 3)]
    # prompt 6 enters when the short answer 5 leaves, and ends before 3 and 4
    assert sorted(order) == list(range(9))
    assert order.index(6) < order.index(4)


def test_a_memory_pause_keeps_finished_answers_and_the_rerun_resumes(
        tiny, cpu, tmp_path, monkeypatch):
    from vqlab.core.box import memory
    todo = [{"id": f"p{i}", "messages": [{"content": str(t)} for t in p]}
            for i, p in enumerate(PROMPTS)]
    how = selfgen.Sampling(12, 0.0, 1234)
    whole = tmp_path / "whole.jsonl"
    jobs = selfgen.fresh_jobs(_Tiny, todo)
    selfgen.generate_local(tiny, _Tiny, jobs, whole, how, 3, lambda *_: None)
    levels = iter(["normal"] * 3 + ["critical"])
    monkeypatch.setattr(memory, "pressure", lambda: next(levels, "normal"))
    monkeypatch.setattr(memory, "top_holders", lambda n=5: [])
    monkeypatch.setattr(selfgen, "CHECK_EVERY_STEPS", 4)
    out = tmp_path / "out.jsonl"
    with pytest.raises(memory.MemoryPressure):
        selfgen.generate_local(tiny, _Tiny, jobs, out, how, 3, lambda *_: None,
                               lambda: memory.watchdog("generation"))
    kept = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert 0 < len(kept) < len(todo)        # paused mid-run, finished answers whole
    done = {r["id"] for r in kept}
    selfgen.generate_local(tiny, _Tiny, [j for j in jobs if j.row["id"] not in done], out,
                           how, 3, lambda *_: None)
    want = {r["id"]: r["tokens"] for r in map(json.loads, whole.read_text().splitlines())}
    got = {r["id"]: r["tokens"] for r in map(json.loads, out.read_text().splitlines())}
    assert got == want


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


def test_generators_are_recycled_without_changing_greedy_answers(tiny, cpu, monkeypatch):
    """F217: a generator's Metal buffer count grows with its lifetime, so one
    admits for RECYCLE_AFTER_STEPS steps, drains and is replaced; greedy
    answers are the same whatever the recycling."""
    import importlib

    from mlx_lm.sample_utils import make_sampler
    G = importlib.import_module("mlx_lm.generate")    # the package attr is the function
    greedy = make_sampler(temp=0.0)
    want = dict(selfgen.continuous_answers(tiny, _Tiny, PROMPTS, greedy, 12, 3))
    made = []
    real = G.BatchGenerator

    def counted(*a, **k):
        made.append(1)
        return real(*a, **k)
    monkeypatch.setattr(G, "BatchGenerator", counted)
    monkeypatch.setattr(selfgen, "RECYCLE_AFTER_STEPS", 2)
    got = dict(selfgen.continuous_answers(tiny, _Tiny, PROMPTS, greedy, 12, 3))
    assert got == want and len(got) == len(PROMPTS) and len(made) >= 3


def _tiny_hybrid():
    """A qwen3_5-shaped hybrid (linear-attention ArraysCache layers between
    KVCache ones), the cache mix the 27B moves between generators."""
    import mlx.core as mx
    from mlx_lm.models import qwen3_5
    tc = {"model_type": "qwen3_5", "hidden_size": 64, "intermediate_size": 128,
          "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
          "head_dim": 16, "rms_norm_eps": 1e-6, "vocab_size": 96,
          "linear_num_value_heads": 4, "linear_num_key_heads": 2, "linear_key_head_dim": 16,
          "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
          "full_attention_interval": 2, "tie_word_embeddings": False,
          "max_position_embeddings": 512,
          "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                              "rope_type": "default"}}
    mx.random.seed(3)
    m = qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5",
                                                   "text_config": tc}))
    mx.eval(m.parameters())
    return m


def test_moving_hybrid_sequences_between_generators_keeps_greedy_answers(cpu, monkeypatch):
    from mlx_lm.sample_utils import make_sampler
    model, greedy = _tiny_hybrid(), make_sampler(temp=0.0)
    want = dict(selfgen.continuous_answers(model, _Tiny, PROMPTS, greedy, 12, 3))
    monkeypatch.setattr(selfgen, "RECYCLE_AFTER_STEPS", 3)
    moved, real = [], selfgen._moved

    def counted(*a):
        done, live = real(*a)
        moved.append(len(live))
        return done, live
    monkeypatch.setattr(selfgen, "_moved", counted)
    assert dict(selfgen.continuous_answers(model, _Tiny, PROMPTS, greedy, 12, 3)) == want
    assert sum(moved) >= 3                  # sequences really changed generators


TINY_LLAMA = {"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
              "hidden_size": 32, "vocab_size": 40}


def _budgeted(slots: int) -> selfgen.Admission:
    """A staggered Admission whose budget holds `slots` sequences of the
    longest PROMPT at 12 answer tokens."""
    longest = max(map(len, PROMPTS)) + 12
    return selfgen.Admission(TINY_LLAMA, selfgen.cache_peak_bytes(TINY_LLAMA,
                                                                  [longest] * slots), 2)


@pytest.mark.parametrize("hybrid", [False, True])
def test_a_kv_budget_and_staggered_starts_keep_greedy_answers(tiny, cpu, monkeypatch, hybrid):
    """Admission changes only the schedule: under a budget of two of three
    slots, one start every two steps and recycling, greedy answers equal
    the unbudgeted run's, on the llama and on the qwen3_5-shaped hybrid."""
    from mlx_lm.sample_utils import make_sampler
    model, greedy = (_tiny_hybrid() if hybrid else tiny), make_sampler(temp=0.0)
    want = dict(selfgen.continuous_answers(model, _Tiny, PROMPTS, greedy, 12, 3))
    monkeypatch.setattr(selfgen, "RECYCLE_AFTER_STEPS", 3)
    moved, real = [], selfgen._moved

    def counted(*a):
        done, live = real(*a)
        moved.append(len(live))
        return done, live
    monkeypatch.setattr(selfgen, "_moved", counted)
    admission = _budgeted(2)
    assert dict(selfgen.continuous_answers(model, _Tiny, PROMPTS, greedy, 12, 3,
                                           admission=admission)) == want
    assert sum(moved) >= 2                  # sequences changed generators under the budget
    assert admission.peak_live_sequences == 2       # the budget, not --batch-size, bound it
    assert 0 < admission.peak_live_tokens <= 2 * (max(map(len, PROMPTS)) + 12)
    assert admission.record()["admit_gap_steps"] == 2


def test_starts_are_staggered_by_the_gap(tiny, cpu, monkeypatch):
    """With a gap, prompts enter one at a time: never two in one step."""
    import importlib

    from mlx_lm.sample_utils import make_sampler
    G = importlib.import_module("mlx_lm.generate")
    inserted = []
    real = G.BatchGenerator.insert

    def insert(self, prompts, *a, **k):
        if not k.get("caches"):
            inserted.append(len(prompts))
        return real(self, prompts, *a, **k)
    monkeypatch.setattr(G.BatchGenerator, "insert", insert)
    admission = selfgen.Admission(gap_steps=3)
    got = dict(selfgen.continuous_answers(tiny, _Tiny, PROMPTS, make_sampler(temp=0.0), 12,
                                          3, admission=admission))
    assert len(got) == len(PROMPTS) and set(inserted) == {1}


@pytest.mark.parametrize(("batch", "budget_gib", "fits", "near_gib"),
                         [(12, None, False, None), (10, 25, True, 77), (8, 20, True, 72)])
def test_realistic_27b_prompts_under_a_budget(monkeypatch, batch, budget_gib, fits, near_gib):
    """~1400-token prompts at 16384 on the 96 GiB box (83.2 GiB available):
    12 unbudgeted is refused; 10 under --kv-budget 25 and 8 under 20 fit."""
    from vqlab.core.box import memory
    monkeypatch.setattr(memory, "available_bytes", lambda: int(83.2 * GIB))
    budget = None if budget_gib is None else budget_gib * GIB
    if budget is not None:
        assert selfgen.budget_slots(budget, QWEN_27B, 12, 1400, 16384) == batch
    need = selfgen.memory_estimate(WEIGHTS_27B, QWEN_27B, batch, 1400, 16384, budget)
    assert memory.check_bytes(need)[0] is fits
    if near_gib is not None:
        assert need / GIB == pytest.approx(near_gib, abs=0.5)


def test_the_default_kv_budget_is_the_room_beside_the_weights():
    one = selfgen.cache_peak_bytes(QWEN_27B, [400 + 16384])
    whole = selfgen.cache_peak_bytes(QWEN_27B, [400 + 16384] * 12)
    logits = mem_estimate.logits_bytes(12, 248320, copies=2)
    room = WEIGHTS_27B + logits + 6 * one + selfgen.UNPRICED_BYTES + 1
    assert selfgen.default_kv_budget(room, WEIGHTS_27B, QWEN_27B, 12, 400, 16384) == 5 * one + 1
    assert selfgen.budget_slots(5 * one + 1, QWEN_27B, 12, 400, 16384) == 5
    # never more than the batch needs, never less than one sequence
    assert selfgen.default_kv_budget(10 ** 15, WEIGHTS_27B, QWEN_27B, 12, 400, 16384) == whole
    assert selfgen.default_kv_budget(0, WEIGHTS_27B, QWEN_27B, 12, 400, 16384) == one
    assert selfgen.budget_slots(one - 1, QWEN_27B, 12, 400, 16384) == 0
    # the estimate holds the caches to a budget smaller than the batch's
    assert (selfgen.memory_estimate(WEIGHTS_27B, QWEN_27B, 12, 400, 16384, 5 * one)
            == WEIGHTS_27B + 5 * one + logits)


def test_moved_caches_are_dead_after_the_next_generators_first_step(cpu, monkeypatch):
    """A moved sequence's cache arrays must not outlive their merge into the
    next generator's batch: once it has taken a step, nothing holds them."""
    import importlib
    import weakref

    from mlx_lm.sample_utils import make_sampler
    G = importlib.import_module("mlx_lm.generate")
    model = _tiny_hybrid()
    monkeypatch.setattr(selfgen, "RECYCLE_AFTER_STEPS", 3)
    refs, checked, real_moved = [], [], selfgen._moved

    def moved(gen, *a):
        done, live = real_moved(gen, *a)
        gen.moved_out = True        # its successor checks these refs
        refs.extend(weakref.ref(x) for m in live for c in m.cache
                    for x in selfgen.state_arrays(c.state))
        return done, live
    real_next = G.BatchGenerator.next_generated

    def next_generated(self):
        out = real_next(self)
        if refs and not getattr(self, "moved_out", False):
            checked.append(all(r() is None for r in refs))
            refs.clear()
        return out
    monkeypatch.setattr(selfgen, "_moved", moved)
    monkeypatch.setattr(G.BatchGenerator, "next_generated", next_generated)
    list(selfgen.continuous_answers(model, _Tiny, PROMPTS, make_sampler(temp=0.0), 12, 3))
    assert checked and all(checked)


def test_an_owned_cache_shares_no_buffer_with_the_batch(cpu):
    """An extracted row of a batch's recurrent state is a view; _owned
    copies it, so freeing the batch frees its buffer."""
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache
    batch = ArraysCache(2)
    batch.cache = [mx.ones((8, 4096)), mx.ones((8, 4096))]
    mx.eval(batch.cache)
    row = batch.extract(3)
    selfgen._owned(row)
    held = mx.get_active_memory()
    del batch
    mx.clear_cache()
    assert held - mx.get_active_memory() == 2 * 8 * 4096 * 4     # both batch buffers freed
    assert row.cache[0].shape == (1, 4096) and row.cache[1].sum().item() == 4096


def test_chat_prompt_unwraps_a_batch_encoding_and_can_omit_the_generation_prompt():
    class Tok:
        def __init__(self, wrap):
            self.wrap = wrap

        def apply_chat_template(self, messages, add_generation_prompt, tokenize):
            ids = [1, 2] + ([9] if add_generation_prompt else [])
            return {"input_ids": ids} if self.wrap else ids
    msgs = [{"role": "user", "content": "hi"}]
    for wrap in (False, True):
        assert selfgen.chat_prompt(Tok(wrap), msgs) == [1, 2, 9]
        assert selfgen.chat_prompt(Tok(wrap), msgs, generation_prompt=False) == [1, 2]


def test_continuous_answers_refuses_an_untested_mlx_lm(monkeypatch):
    """The BatchGenerator internals are pinned to tested mlx-lm releases: any
    other (or none) is refused before a generator is built."""
    from vqlab.family import version_stamp
    for v in ("0.33.0", "0.31.9", None):
        with pytest.raises(DistillError, match="untested"):
            selfgen.check_batch_internals(v)
    selfgen.check_batch_internals("0.32.4")
    monkeypatch.setattr(version_stamp, "versions", lambda: {"mlx_lm": "9.0.0"})
    with pytest.raises(DistillError, match=r"mlx-lm 9\.0\.0"):
        next(selfgen.continuous_answers(None, None, [[1]], None, 4, 1))


def test_the_installed_mlx_lm_is_a_tested_one():
    from vqlab.family import version_stamp
    selfgen.check_batch_internals(version_stamp.versions()["mlx_lm"])


def test_the_declared_mlx_lm_range_is_inside_the_tested_internals():
    """Every mlx-lm pyproject admits starts with a BATCH_INTERNALS_MLX_LM
    prefix: the range's floor is one, and its cap is that minor's next."""
    from pathlib import Path

    import tomllib
    from packaging.requirements import Requirement
    from packaging.version import Version
    deps = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    req = next(Requirement(d) for d in deps["project"]["dependencies"]
               if Requirement(d).name == "mlx-lm")
    floor = next(Version(s.version) for s in req.specifier if s.operator == ">=")
    cap = next(Version(s.version) for s in req.specifier if s.operator == "<")
    prefix = next(p for p in selfgen.BATCH_INTERNALS_MLX_LM if str(floor).startswith(p))
    major, minor = (int(x) for x in prefix.rstrip(".").split("."))
    assert cap <= Version(f"{major}.{minor + 1}")


def _write(model, jobs, out, cap, batch=3):
    selfgen.generate_local(model, _Tiny, jobs, out, selfgen.Sampling(cap, 0.0, 1234), batch,
                           lambda *_: None)
    selfgen.answer_record_path(out).write_text(json.dumps(
        {"sampling": {"max_tokens": cap}}))
    return {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}


@pytest.mark.parametrize("hybrid", [False, True])
def test_continuing_capped_greedy_answers_equals_answering_uncapped(tiny, cpu, tmp_path,
                                                                    monkeypatch, hybrid):
    """A greedy answer capped at 5 and continued to 12 is the answer an
    uncapped run of 12 writes, id for id, on the llama and the qwen3_5-shaped
    hybrid, recycling included; finished answers are carried, not redone."""
    model = _tiny_hybrid() if hybrid else tiny
    rows = [{"id": f"p{i}", "messages": [{"content": str(t)} for t in p]}
            for i, p in enumerate(PROMPTS)]
    whole = _write(model, selfgen.fresh_jobs(_Tiny, rows), tmp_path / "whole.jsonl", 12)
    capped_f = tmp_path / "capped.jsonl"
    capped = _write(model, selfgen.fresh_jobs(_Tiny, rows), capped_f, 5)
    finished, jobs = selfgen.continuation(capped_f, 12)
    assert {r["id"] for r in finished} == {i for i, r in capped.items()
                                           if r["stop"] == selfgen.STOP_EOS}
    assert jobs and all(j.extra["tokens_before"] == 5 for j in jobs)
    monkeypatch.setattr(selfgen, "RECYCLE_AFTER_STEPS", 3)
    out = tmp_path / "out.jsonl"
    selfgen.append_answers(out, finished)
    got = _write(model, jobs, out, 12)
    assert {i: r["tokens"] for i, r in got.items()} == {i: r["tokens"]
                                                        for i, r in whole.items()}
    assert {i: r["stop"] for i, r in got.items()} == {i: r["stop"] for i, r in whole.items()}
    cont = [r for r in got.values() if "continued_from" in r]
    assert cont and all(r["continued_from"]["sha256"] for r in cont)


def test_a_continuation_still_capped_is_marked_and_an_unknown_stop_refused(tmp_path,
                                                                           monkeypatch):
    src = tmp_path / "a.jsonl"
    rec = {"id": "x", "messages": [], "tokens": [1, 2, 3], "prompt_tokens": 1}
    src.write_text(json.dumps(rec) + "\n")
    with pytest.raises(DistillError, match="cannot tell"):
        selfgen.continuation(src, 8)
    selfgen.answer_record_path(src).write_text(json.dumps({"sampling": {"max_tokens": 2}}))
    with pytest.raises(DistillError, match="must exceed"):
        selfgen.continuation(src, 2)
    (_, (job,)) = selfgen.continuation(src, 4)

    def two_more(_m, _t, prefixes, _s, caps, *_a):
        assert caps == [2]
        yield 0, [*prefixes[0], 9, 9]
    monkeypatch.setattr(selfgen, "continuous_answers", two_more)
    out = tmp_path / "o.jsonl"
    selfgen.generate_local(None, _Tiny, [job], out, selfgen.Sampling(4, 0.7, 1), 1,
                           lambda *_: None)
    (got,) = map(json.loads, out.read_text().splitlines())
    assert got["tokens"] == [1, 2, 3, 9, 9] and got["stop"] == selfgen.STOP_LENGTH
    assert got["tokens_before"] == 2 and got["continued_from"]["row"] == 0


def test_a_reserve_prices_current_length_plus_headroom_and_held_caches_count():
    """At a 32k cap the 27B's budget for four whole answers holds eight
    answers priced at 2k now + an 8k reserve; a held runaway's cache is
    priced on top; a step over budget is counted."""
    cap, prompt = 32768, 1000
    budget = selfgen.cache_peak_bytes(QWEN_27B, [prompt + cap] * 4)
    whole = selfgen.Admission(QWEN_27B, budget)
    reserved = selfgen.Admission(QWEN_27B, budget, reserve_tokens=8192)
    eight = [reserved.project(prompt + 2000, prompt + cap)] * 8
    assert eight[0] == prompt + 2000 + 8192
    assert whole.project(prompt + 2000, prompt + cap) == prompt + cap
    assert reserved.fits(eight) and not whole.fits([prompt + cap] * 8)
    assert reserved.project(prompt + 30000, prompt + cap) == prompt + cap   # never past it
    reserved.held = [30000] * 6
    assert reserved.priced(eight) == (selfgen.cache_peak_bytes(QWEN_27B, eight)
                                      + mem_estimate.held_cache_bytes(QWEN_27B, [30000] * 6))
    assert not reserved.fits(eight)
    reserved.note(1, 1, [prompt + cap] * 8)
    assert reserved.record()["over_budget_steps"] == 1


@pytest.mark.parametrize("hybrid", [False, True])
def test_a_reserve_and_isolated_runaways_keep_greedy_answers(tiny, cpu, monkeypatch, hybrid):
    """Pricing at current length + a reserve and setting long answers apart
    at a recycle (they run as their own batch at the end) change only the
    schedule: greedy answers equal the plain run's, on the llama and on the
    qwen3_5-shaped hybrid."""
    from mlx_lm.sample_utils import make_sampler
    model, greedy = (_tiny_hybrid() if hybrid else tiny), make_sampler(temp=0.0)
    want = dict(selfgen.continuous_answers(model, _Tiny, PROMPTS, greedy, 12, 3))
    monkeypatch.setattr(selfgen, "RECYCLE_AFTER_STEPS", 3)
    admission = _budgeted(2)
    admission.reserve_tokens, admission.isolate_tokens = 2, 6
    got = dict(selfgen.continuous_answers(model, _Tiny, PROMPTS, greedy, 12, 3,
                                          admission=admission))
    assert got == want
    rec = admission.record()
    assert rec["isolations"] > 0 and rec["admissions"] == len(PROMPTS)
    assert (rec["kv_reserve_tokens"], rec["isolate_tokens"]) == (2, 6)
    assert admission.held == []             # every one set apart ran


@pytest.mark.parametrize("hybrid", [False, True])
def test_live_caches_past_the_budget_force_a_recycle_and_keep_greedy_answers(
        tiny, cpu, monkeypatch, hybrid):
    """The budget is a hard cap: priced token by token (KV_STEP 1), a reserve
    of 2 admits rows that then outgrow a budget of two 10-token rows; each
    over-budget step forces a recycle that sets the longest apart, the held
    ones run in budgeted batches, and greedy answers equal the plain run's,
    recycling on, on both tiny models."""
    from mlx_lm.sample_utils import make_sampler
    model, greedy = (_tiny_hybrid() if hybrid else tiny), make_sampler(temp=0.0)
    want = dict(selfgen.continuous_answers(model, _Tiny, PROMPTS, greedy, 12, 3))
    monkeypatch.setattr(mem_estimate, "KV_STEP", 1)
    monkeypatch.setattr(selfgen, "RECYCLE_AFTER_STEPS", 100)    # every recycle forced
    admission = selfgen.Admission(TINY_LLAMA, selfgen.cache_peak_bytes(TINY_LLAMA, [10] * 2),
                                  0, reserve_tokens=2)
    got = dict(selfgen.continuous_answers(model, _Tiny, PROMPTS, greedy, 12, 3,
                                          admission=admission))
    assert got == want
    rec = admission.record()
    assert rec["forced_recycles"] > 0 and rec["isolations"] > 0
    assert rec["over_budget_steps"] >= rec["forced_recycles"]


def test_a_held_batch_takes_what_fits_at_the_whole_cap_at_the_27b_shape():
    """Ten held 32k runaways under a budget of four whole answers: the held
    batch takes four (each at prompt + cap, the insert's copy priced), not
    --batch-size; one that fits nowhere still runs alone."""
    final = 1000 + 32768
    budget = selfgen.cache_peak_bytes(QWEN_27B, [final] * 4)
    admission = selfgen.Admission(QWEN_27B, budget, reserve_tokens=8192)
    assert admission.held_batch([final] * 4, 16) == 4
    # the six left held are priced too, so ten at once take fewer than four
    assert admission.held_batch([final] * 10, 16) < 4
    assert selfgen.Admission(QWEN_27B, 1).held_batch([final] * 3, 16) == 1


def test_the_longest_live_rows_are_set_apart_until_the_rest_fits_at_the_27b_shape():
    """Sixteen live rows that grew past the budget: the longest leave the
    batch (held unpadded) until the rest, at its current lengths, fits."""
    budget = selfgen.cache_peak_bytes(QWEN_27B, [12000] * 8)
    admission = selfgen.Admission(QWEN_27B, budget, reserve_tokens=8192)
    lengths = [3000] * 12 + [30000, 28000, 26000, 24000]
    moving = [selfgen._Live(k, [0] * (n - 1), []) for k, n in enumerate(lengths)]
    stay, apart = selfgen._set_apart(moving, lambda m: len(m.answer) + 1, admission, True)
    assert max(len(m.answer) + 1 for m in apart) == 30000
    assert all(len(m.answer) + 1 == 3000 for m in stay)
    admission.held = [len(m.answer) + 1 for m in apart]
    assert admission.fits([3000] * len(stay))
    assert [m.index for m in stay] == sorted(m.index for m in stay)   # order kept


def test_the_sampler_receives_every_filter(monkeypatch):
    import mlx_lm.sample_utils as su
    got = {}
    monkeypatch.setattr(su, "make_sampler", lambda **kw: got.update(kw) or "s")
    how = selfgen.Sampling(8, 0.6, 1, top_p=0.95, top_k=20, min_p=0.05)
    assert how.sampler() == "s"
    assert got == {"temp": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.05}


def test_a_served_request_carries_only_the_filters_that_are_on():
    assert selfgen.Sampling(8, 0.7, 1).request_fields() == {"temperature": 0.7}
    assert selfgen.Sampling(8, 0.6, 1, top_p=0.95, top_k=20).request_fields() == {
        "temperature": 0.6, "top_p": 0.95, "top_k": 20}


def _sampling_args(*argv):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--max-tokens", type=int, default=8)
    p.add_argument("--effort", default="auto")
    selfgen.add_sampling_args(p, 0.7)
    return selfgen.sampling_of(p.parse_args(list(argv)), 0.7)


def test_the_qwen_thinking_preset_expands_and_flags_override_it():
    assert _sampling_args() == selfgen.Sampling(8, 0.7, 1234)
    assert _sampling_args("--sampling", "qwen-thinking") == selfgen.Sampling(
        8, 0.6, 1234, top_p=0.95, top_k=20, min_p=0.0, preset="qwen-thinking")
    assert _sampling_args("--sampling", "qwen-thinking", "--top-k", "40").top_k == 40


def test_a_resume_with_other_filters_is_refused(tmp_path):
    out = tmp_path / "a.jsonl"
    selfgen.check_answer_record(out, _record(tmp_path, top_p=0.95))
    assert json.loads(selfgen.answer_record_path(out).read_text())["sampling"]["top_p"] == 0.95
    out.write_text("")
    selfgen.check_answer_record(out, _record(tmp_path, top_p=0.95))
    with pytest.raises(DistillError, match="different sampling"):
        selfgen.check_answer_record(out, _record(tmp_path, top_p=0.9))


def test_a_record_from_before_the_filters_resumes_unfiltered(tmp_path):
    out = tmp_path / "a.jsonl"
    old = _record(tmp_path)
    old["sampling"] = {k: old["sampling"][k] for k in ("max_tokens", "temp", "seed", "effort")}
    selfgen.answer_record_path(out).write_text(json.dumps(old))
    out.write_text("")
    selfgen.check_answer_record(out, _record(tmp_path))
    with pytest.raises(DistillError, match="different sampling"):
        selfgen.check_answer_record(out, _record(tmp_path, top_k=20))


def test_a_greedy_source_continues_greedy_whatever_the_filters(tmp_path):
    src = tmp_path / "a.jsonl"
    selfgen.answer_record_path(src).write_text(json.dumps({"sampling": {"temp": 0.0}}))
    selfgen.check_continuable(src, selfgen.Sampling(8, 0.0, 1, top_k=20))
    with pytest.raises(DistillError, match="same sampling"):
        selfgen.check_continuable(src, selfgen.Sampling(8, 0.7, 1))


def test_a_continuation_is_refused_under_another_writer(tmp_path):
    """The source's model and --tuned identity must be this run's; a source
    without `tuned` was untuned, one without `model` predates the key."""
    src = tmp_path / "a.jsonl"
    snap = {"run": "/runs/r", "step": 4, "run_identity": "abc"}
    selfgen.answer_record_path(src).write_text(json.dumps(
        {"sampling": {"temp": 0.0}, "model": "/m", "tuned": snap}))
    how = selfgen.Sampling(8, 0.0, 1)
    selfgen.check_continuable(src, how, {"model": "/m", "tuned": snap})
    for other in ({"model": "/m2", "tuned": snap}, {"model": "/m", "tuned": None},
                  {"model": "/m", "tuned": {**snap, "step": 8}}):
        with pytest.raises(DistillError, match="same writer"):
            selfgen.check_continuable(src, how, other)
    selfgen.answer_record_path(src).write_text(json.dumps({"sampling": {"temp": 0.0}}))
    selfgen.check_continuable(src, how, {"model": "/m", "tuned": None})
    with pytest.raises(DistillError, match="same writer"):
        selfgen.check_continuable(src, how, {"model": "/m", "tuned": snap})


def test_the_preset_name_is_recorded_but_not_compared(tmp_path):
    out = tmp_path / "a.jsonl"
    selfgen.check_answer_record(out, _record(tmp_path, preset="qwen-thinking"))
    assert json.loads(selfgen.answer_record_path(out).read_text())["sampling"]["preset"]
    out.write_text("")
    selfgen.check_answer_record(out, _record(tmp_path))
