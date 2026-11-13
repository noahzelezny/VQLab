"""score/stream_score.py: the per-cell memory preflight (priced from the
artifact's headers, refused before any load), the per-layer watchdog in
the streamed walk, and route-probe passing --force-memory through. CPU,
tiny fake artifacts; nothing is scored."""
import json
import sys

import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import save_file

from vqlab.core.box import memory
from vqlab.score import route_probe, stream_score
from vqlab.util.fs import GIB

CFG = {"model_type": "qwen3_5_moe", "num_hidden_layers": 2, "num_attention_heads": 2,
       "num_key_value_heads": 1, "hidden_size": 8}
KV_PER_TOKEN = 2 * 2 * 1 * 4 * 2          # K and V x 2 layers x 1 head x dim 4, bf16


def _artifact(d, vocab=10):
    d.mkdir()
    (d / "config.json").write_text(json.dumps({**CFG, "vocab_size": vocab}))
    save_file({"model.embed_tokens.weight": np.zeros(25, np.float32),
               "model.layers.0.w": np.zeros(4, np.float32),
               "model.layers.1.w": np.zeros(8, np.float32)},
              str(d / "model.safetensors"))
    return d


def test_memory_need_is_top_level_plus_the_largest_layer_the_kv_and_the_logits(tmp_path):
    d = _artifact(tmp_path / "m")
    logits = stream_score.STREAM_LOGIT_COPIES * 6 * 10 * 4
    held = 100 + 32 + 6 * KV_PER_TOKEN + logits   # the layer whole: lazy is not free
    assert stream_score.memory_need(d, 6) == held
    assert stream_score.memory_need(d, 6, save_full=True) == held + 6 * 10 * 4
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / stream_score.FULL_CACHE).write_bytes(b"\0" * 7)
    assert stream_score.memory_need(d, 6, cache) == held + 7


def test_memory_need_prices_a_tuned_snapshot(tmp_path):
    d = _artifact(tmp_path / "m")
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"dtypes": {"model.layers.1.w": "float32",
                                                         "not.in.base": "bfloat16"}}))
    base = stream_score.memory_need(d, 6)
    assert stream_score.memory_need(d, 6, tuned=f"{run}:4") == base + 32 + 32
    # a param the artifact does not hold is priced from the run's init shape:
    # 4 elements as a bf16 cast and an fp32 master
    save_file({"not.in.base": np.zeros(4, np.float32)}, str(run / "init.safetensors"))
    assert stream_score.memory_need(d, 6, tuned=f"{run}:4") == base + 64 + 4 * 2 + 4 * 4


def _header_only(d, cfg, tensors):
    """A fake artifact whose safetensors header declares `tensors`
    ({name: bytes}) without writing their data: memory_need prices from
    headers alone, so 100 GiB layers cost nothing to fake."""
    d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    head, off = {}, 0
    for k, n in tensors.items():
        head[k] = {"dtype": "BF16", "shape": [n // 2], "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(head).encode()
    (d / "model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw)
    return d


def test_streamed_ple_tables_leave_the_layer_term(tmp_path):
    shards = {f"model.layers.1.ngram_embedding.shard_{s}.weight": 25 * GIB // 32
              for s in range(128)}                       # ~100 GiB layer 1 (F115)
    d = _header_only(tmp_path / "flash", {**CFG, "vocab_size": 10},
                     {"model.embed_tokens.weight": 2 * GIB, "model.layers.0.w": 3 * GIB,
                      "model.layers.1.w": GIB, **shards})
    eager = stream_score.memory_need(d, 6)
    streamed = stream_score.memory_need(d, 6, stream_ple=True)
    assert eager - streamed == 101 * GIB - 3 * GIB    # layer 1 whole -> layer 0
    assert streamed < 96 * GIB < eager


def test_stream_ple_leaves_a_teacher_without_ple_tables_unchanged(tmp_path):
    # the 35B/27B/397B teachers (24-40 GiB layers) keep their price
    d = _header_only(tmp_path / "moe", {**CFG, "vocab_size": 10},
                     {"model.embed_tokens.weight": 2 * GIB,
                      "model.layers.0.mlp.experts.w": 40 * GIB,
                      "model.layers.1.mlp.experts.w": 24 * GIB})
    need = stream_score.memory_need(d, 6)
    assert need == stream_score.memory_need(d, 6, stream_ple=True)
    assert 42 * GIB <= need < 43 * GIB


def test_a_busy_machine_pauses_the_cell_before_it_loads(tmp_path, monkeypatch, capsys):
    d = _artifact(tmp_path / "m")
    monkeypatch.setattr(stream_score, "memory_need", lambda *a: 50 * GIB)
    monkeypatch.setattr(memory, "ram_bytes", lambda: 96 * GIB)
    monkeypatch.setattr(memory, "available_bytes", lambda: 10 * GIB)
    monkeypatch.setattr(memory, "top_holders", lambda n=5: [memory.Holder(3, GIB, "hog")])
    monkeypatch.setattr(stream_score.runtime_load, "load_for_family",
                        lambda *a, **k: pytest.fail("loaded"))
    monkeypatch.setattr(sys, "argv", ["stream_score", "--model", str(d), "--corpus", "x"])
    with pytest.raises(SystemExit) as e:
        stream_score.main()
    assert e.value.code == memory.PAUSED_EXIT
    assert "hog (pid 3)" in capsys.readouterr().err


def test_too_large_for_the_machine_is_refused(tmp_path, monkeypatch):
    d = _artifact(tmp_path / "m")
    monkeypatch.setattr(stream_score, "memory_need", lambda *a: 500 * GIB)
    monkeypatch.setattr(memory, "ram_bytes", lambda: 96 * GIB)
    monkeypatch.setattr(sys, "argv", ["stream_score", "--model", str(d), "--corpus", "x"])
    with pytest.raises(SystemExit, match=r"REFUSED: .*larger machine"):
        stream_score.main()


def test_route_probe_passes_force_memory_to_every_arm(tmp_path, monkeypatch):
    seen = []
    (tmp_path / "per-pos").mkdir()
    monkeypatch.setattr(route_probe.kl_ladder, "score_one",
                        lambda *a, extra=(), **k: seen.append(extra) or {})
    a = type("A", (), {"out": str(tmp_path), "python": "py", "teacher": "t",
                       "student": "s", "lazy_over_gb": 8.0, "force_memory": True})()
    route_probe.score_arm(a, route_probe.ARMS[0], "prose",
                          {"dir": "c", "corpus": "x", "tokens": 4, "chunk": 4})
    assert seen[0][-1] == "--force-memory"


# ----------------------------------------------------- several rows per pass
# A tiny random qwen3_5 / qwen3_5_moe (the 397B's family): one linear-
# attention layer (GatedDeltaNet, recurrent state) and one full-attention
# layer, chunk 4, so rows longer than a chunk carry state across chunks.
TINY = {
    "hidden_size": 32, "num_hidden_layers": 2, "full_attention_interval": 2,
    "layer_types": ["linear_attention", "full_attention"],
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4,
    "intermediate_size": 24, "vocab_size": 96, "rms_norm_eps": 1e-6, "hidden_act": "silu",
    "max_position_embeddings": 4096, "attn_output_gate": True,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                        "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1],
                        "mrope_interleaved": True},
}
MOE = {"model_type": "qwen3_5_moe_text", "num_experts": 6, "num_experts_per_tok": 2,
       "moe_intermediate_size": 12, "shared_expert_intermediate_size": 10,
       "tie_word_embeddings": False}
DENSE = {"model_type": "qwen3_5_text", "tie_word_embeddings": True}


def _tiny_factory(moe: bool):
    """(config, a builder of fresh copies of ONE random model): a streamed
    pass drops every layer it walks, so each pass gets its own copy."""
    import importlib

    import mlx.utils
    mod = importlib.import_module("mlx_lm.models.qwen3_5_moe" if moe else "mlx_lm.models.qwen3_5")
    cfg = {"model_type": "qwen3_5_moe" if moe else "qwen3_5",
           "text_config": {**TINY, **(MOE if moe else DENSE)}}
    mx.random.seed(1234)
    first = mod.Model(mod.ModelArgs.from_dict(cfg))
    weights = mlx.utils.tree_flatten(first.parameters())
    mx.eval([w for _, w in weights])

    def build():
        m = mod.Model(mod.ModelArgs.from_dict(cfg))
        m.load_weights(weights)
        m.eval()
        return m
    return cfg, build, weights


def _args(chunk: int = 4):
    return type("A", (), {"chunk": chunk, "lazy_over_gb": 8.0, "memory_check": None})()


ROWS = [[1, 7, 3, 9, 4, 22, 5], list(range(10, 23)), [5, 6, 7], list(range(30, 50))]


@pytest.mark.parametrize("moe", [True, False], ids=["qwen3_5_moe", "qwen3_5"])
def test_rows_in_one_pass_equal_each_row_alone_bit_for_bit(moe):
    mx.set_default_device(mx.cpu)
    _, build, _ = _tiny_factory(moe)
    together = list(stream_score.score_qwen3_5_moe(build(), ROWS, _args()))
    assert [t.shape for t in together] == [(len(r) - 1, 96) for r in ROWS]
    for r, t in zip(ROWS, together, strict=True):
        (alone,) = stream_score.score_qwen3_5_moe(build(), [r], _args())
        assert np.array_equal(np.array(alone), np.array(t))


class _Tok:
    """A toy chat template over the tiny vocabulary (one template for
    teacher and student: the teacher dir is its own student template)."""
    eos_token_id = 0

    def get_vocab(self):
        return {f"t{i}": i for i in range(96)}

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        ids = [1, 2] + [5 + len(m["content"]) for m in messages]
        return ids + ([3, 4] if add_generation_prompt else [])


def _answers(path, answers, first=0):
    """A `generate` file: one finished conversation per (answer ids, holdout
    [, question length]), the i-th asking a question of length first + i + 1
    unless one is given."""
    tok = _Tok()
    lines = []
    for i, (ans, hold, *q) in enumerate(answers, first):
        msgs = [{"role": "user", "content": "x" * (q[0] if q else i + 1)}]
        prompt = tok.apply_chat_template(msgs, True, True)
        lines.append(json.dumps({"id": f"q{i}", "holdout": hold, "messages": msgs,
                                 "stop": "eos", "prompt_tokens": len(prompt),
                                 "tokens": [*prompt, *ans]}))
    path.write_text("".join(x + "\n" for x in lines))
    return path


def _tiny_artifact(d, cfg, weights):
    """The tiny model as a dir memory_need prices from (config + weights)."""
    d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(d / "model.safetensors"), dict(weights))
    return d


def _rows_from(monkeypatch, model_dir, build, jsonl, out, *extra):
    import mlx_lm.utils
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda _p: _Tok())
    monkeypatch.setattr(stream_score.runtime_load, "load_for_family",
                        lambda *a, **k: (build(), {}))
    monkeypatch.setattr(sys, "argv", ["stream_score", "--model", str(model_dir),
                                      "--rows-from", str(jsonl), "--save-topk", "5",
                                      "--chunk", "4", "--out", str(out), *extra])
    stream_score.main()


ANSWERS = [([20, 21, 22], False), (list(range(30, 41)), False), ([50], False),
           ([60, 61, 62, 63, 64], True)]


def test_rows_from_writes_one_targets_cache_equal_to_each_row_scored_alone(
        tmp_path, monkeypatch):
    """`--rows-from`: every conversation in one pass, one cache of all the
    training rows (num_samples = rows, ragged answers padded with weight
    0), valid/ from the held-out one; each row's top-k is the one a pass
    over that conversation alone writes."""
    from vqlab.core.source import topk_cache
    from vqlab.fit import targets
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    out = tmp_path / "cache"
    _rows_from(monkeypatch, d, build, _answers(tmp_path / "a.jsonl", ANSWERS), out,
               "--seq-len", "24")
    t = targets.Targets.load(out)
    meta = json.loads((out / topk_cache.META).read_text())
    assert len(t) == meta["num_samples"] == 3 and t.seq_len == 24
    assert meta["batch_size"] == 1 and meta["streamed"] and meta["answer_end"] == "eos"
    # the answer and its end-of-turn id are the only weighted positions
    assert [int(w.sum()) for w in t.weights] == [4, 12, 2]
    assert len(targets.Targets.load(out / targets.VALID)) == 1
    for i, ans in enumerate(ANSWERS[:3]):
        one = tmp_path / f"one{i}"
        _rows_from(monkeypatch, d, build, _answers(tmp_path / f"a{i}.jsonl", [ans], i),
                   one, "--seq-len", "24")
        alone = targets.Targets.load(one)
        w = t.weights[i] > 0
        _, idx, lp, _ = t.batch([i])
        _, idx1, lp1, _ = alone.batch([0])
        assert np.array_equal(alone.tokens[0], t.tokens[i])
        assert np.array_equal(np.array(idx)[0][w], np.array(idx1)[0][w])
        assert np.array_equal(np.array(lp)[0][w], np.array(lp1)[0][w])


def test_rows_from_buckets_score_every_bucket_in_the_same_pass(tmp_path, monkeypatch):
    from vqlab.fit import targets
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    passes = []
    monkeypatch.setattr(stream_score, "SCORERS", {**stream_score.SCORERS, "qwen3_5_moe": {
        **stream_score.SCORERS["qwen3_5_moe"],
        "fn": lambda m, rows, a: passes.append(len(rows)) or
        stream_score.score_qwen3_5_moe(m, rows, a)}})
    out = tmp_path / "cache"
    _rows_from(monkeypatch, d, build, _answers(tmp_path / "a.jsonl", ANSWERS[:3]), out,
               "--buckets", "8,16")
    tb = targets.open_targets(out)
    assert tb.sizes == [8, 16] and len(tb) == 3
    assert passes == [3]                               # one read of the weights


def test_rows_from_is_priced_for_every_row_and_refused_before_loading(tmp_path, monkeypatch):
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    monkeypatch.setattr(memory, "ram_bytes", lambda: 1)
    monkeypatch.setattr(stream_score.runtime_load, "load_for_family",
                        lambda *a, **k: pytest.fail("loaded"))
    with pytest.raises(SystemExit, match=r"REFUSED: "):
        _rows_from(monkeypatch, d, build, _answers(tmp_path / "a.jsonl", ANSWERS),
                   tmp_path / "o")


def test_memory_need_adds_the_other_rows_activations_and_every_rows_topk(tmp_path):
    d = _artifact(tmp_path / "m")
    one = stream_score.memory_need(d, 6)
    hidden = 8 * 2                                   # hidden 8, bf16, one stream
    assert stream_score.memory_need(d, [6]) == one
    assert stream_score.memory_need(d, [6, 2, 3]) == one + 5 * hidden
    assert stream_score.memory_need(d, [2, 6, 3], top_k=4) == (
        one + 5 * hidden + 11 * 4 * stream_score.TOPK_ROW_BYTES)


def test_rows_from_refuses_the_one_row_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["stream_score", "--model", str(tmp_path),
                                      "--rows-from", "x.jsonl", "--save-topk", "4",
                                      "--out", "o", "--kl-cache", "c"])
    with pytest.raises(SystemExit, match="--kl-cache"):
        stream_score.main()


def test_stream_score_has_no_score_chunk(capsys):
    """targets' --score-chunk (a resident prefill in pieces) is not a
    stream-score flag: --chunk is its chunk, and the cache records it as
    score_chunk."""
    with pytest.raises(SystemExit):
        stream_score._parser().parse_args(["--model", "m", "--rows-from", "r",
                                           "--score-chunk", "4"])
    assert "unrecognized arguments: --score-chunk" in capsys.readouterr().err


FIVE = [([20, 21, 22], False), (list(range(30, 41)), False), ([50], False),
        ([70, 71], False), ([60, 61, 62, 63, 64], True)]


def _counting(monkeypatch, fail_on=None):
    """The qwen3_5_moe scorer, recording each pass's row count; pass
    number `fail_on` (1-based) dies before it scores (a killed run)."""
    passes = []
    real = stream_score.SCORERS["qwen3_5_moe"]

    def fn(m, rows, a):
        passes.append(len(rows))
        if len(passes) == fail_on:
            raise RuntimeError("killed")
        return real["fn"](m, rows, a)
    monkeypatch.setattr(stream_score, "SCORERS",
                        {**stream_score.SCORERS, "qwen3_5_moe": {**real, "fn": fn}})
    return passes


def _cache_arrays(out):
    from vqlab.core.source import topk_cache
    from vqlab.fit import targets
    got = []
    for d in (out, out / targets.VALID):
        toks, idx, lp, meta = topk_cache.read(d)
        got.append((toks, np.array(idx), np.array(lp), meta["captured_mass"]))
    return got


def _same(x, y):
    for (t, i, p, m), (t2, i2, p2, m2) in zip(x, y, strict=True):
        assert np.array_equal(t, t2) and np.array_equal(i, i2) and np.array_equal(p, p2)
        assert m == m2


def test_passes_of_two_rows_equal_one_pass_bit_for_bit(tmp_path, monkeypatch):
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    jsonl = _answers(tmp_path / "a.jsonl", FIVE)
    passes = _counting(monkeypatch)
    _rows_from(monkeypatch, d, build, jsonl, tmp_path / "one", "--seq-len", "24")
    assert passes == [5]
    _rows_from(monkeypatch, d, build, jsonl, tmp_path / "two", "--seq-len", "24",
               "--rows-per-pass", "2")
    assert passes == [5, 2, 2, 1]
    _same(_cache_arrays(tmp_path / "one"), _cache_arrays(tmp_path / "two"))
    assert not (tmp_path / ("two" + stream_score.PASSES_SUFFIX)).exists()


def _killed_after_one_pass(monkeypatch, d, build, jsonl, out):
    _counting(monkeypatch, fail_on=2)
    with pytest.raises(RuntimeError, match="killed"):
        _rows_from(monkeypatch, d, build, jsonl, out, "--seq-len", "24",
                   "--rows-per-pass", "2")
    work = out.with_name(out.name + stream_score.PASSES_SUFFIX)
    (f,) = work.glob(stream_score.PASS_GLOB)        # pass 1 only, and no partial
    meta = stream_score.read_header(f, metadata=True)["__metadata__"]
    assert len(json.loads(meta["rows"])) == 2 and meta["rows_per_pass"] == "2"


def test_a_killed_run_resumes_from_the_passes_it_wrote(tmp_path, monkeypatch):
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    jsonl = _answers(tmp_path / "a.jsonl", FIVE)
    out = tmp_path / "cache"
    _killed_after_one_pass(monkeypatch, d, build, jsonl, out)
    passes = _counting(monkeypatch)
    _rows_from(monkeypatch, d, build, jsonl, out, "--seq-len", "24", "--rows-per-pass", "2")
    assert passes == [2, 1]                        # pass 1's rows kept, only the rest scored
    _rows_from(monkeypatch, d, build, jsonl, tmp_path / "whole", "--seq-len", "24")
    _same(_cache_arrays(out), _cache_arrays(tmp_path / "whole"))


def test_rows_already_scored_are_kept_at_another_rows_per_pass_and_order(tmp_path,
                                                                        monkeypatch):
    """Rows are kept by their own key: a rerun at another N, with the file's
    conversations reordered and one appended, scores only the rows no pass
    file holds."""
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    out = tmp_path / "cache"
    first = [(ans, hold, i + 1) for i, (ans, hold) in enumerate(FIVE)]
    _killed_after_one_pass(monkeypatch, d, build, _answers(tmp_path / "a.jsonl", first), out)
    moved = [first[1], first[3], first[0], ([80, 81], False, 9), first[2], first[4]]
    passes = _counting(monkeypatch)
    _rows_from(monkeypatch, d, build, _answers(tmp_path / "b.jsonl", moved), out,
               "--seq-len", "24", "--rows-per-pass", "3")
    assert passes == [3, 1]                        # 6 rows, the 2 pass 1 held kept


def test_a_rerun_of_a_finished_job_scores_nothing(tmp_path, monkeypatch):
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    jsonl = _answers(tmp_path / "a.jsonl", FIVE)
    out = tmp_path / "cache"
    _rows_from(monkeypatch, d, build, jsonl, out, "--seq-len", "24")
    before = _cache_arrays(out)
    passes = _counting(monkeypatch)
    _rows_from(monkeypatch, d, build, jsonl, out, "--seq-len", "24")
    assert passes == []
    _same(before, _cache_arrays(out))


def test_the_default_rows_per_pass_is_the_most_memory_need_admits(tmp_path, monkeypatch):
    d = _artifact(tmp_path / "m")
    a = type("A", (), {"rows_per_pass": 0, "tuned": None, "stream_ple": False,
                       "save_topk": 4})()
    multi = {"multi_row": True}
    fixed, cfg = stream_score.fixed_need(d)
    two = fixed + stream_score.rows_need(cfg, [9, 7], top_k=4)    # the 2 longest
    monkeypatch.setattr(memory, "gpu_working_set_bytes", lambda: 1 << 50)
    monkeypatch.setattr(memory, "ram_bytes", lambda: two + memory.HEADROOM_BYTES)
    assert stream_score.rows_per_pass(a, multi, [3, 9, 1, 7, 2], fixed, cfg) == 2
    monkeypatch.setattr(memory, "ram_bytes", lambda: 1 << 50)
    assert stream_score.rows_per_pass(a, multi, [3, 9, 1, 7, 2], fixed, cfg) == 5
    assert stream_score.rows_per_pass(a, {}, [3, 9, 1, 7, 2], fixed, cfg) == 1   # one-row
    a.rows_per_pass = 2
    with pytest.raises(SystemExit, match="multi-row passes are validated on"):
        stream_score.rows_per_pass(a, {}, [3, 9], fixed, cfg)


def test_memory_need_is_its_fixed_part_plus_the_rows_part(tmp_path):
    d = _artifact(tmp_path / "m")
    fixed, cfg = stream_score.fixed_need(d)
    assert stream_score.memory_need(d, [6, 2], top_k=3) == (
        fixed + stream_score.rows_need(cfg, [6, 2], top_k=3))


def test_the_streamed_cache_matches_what_resident_targets_writes(tmp_path, monkeypatch):
    """The same `generate` file through `fit distill targets`' resident
    _score_cross and through stream-score: the same rows, weights and
    identity except the harness keys, and the same top-k on every weighted
    position, exactly, on this model (the resident pass runs each padded
    row whole, the streamed one pad-free in 4-token chunks through the
    recurrent cache; a real teacher may round differently, which is why
    the two never merge)."""
    import argparse

    from vqlab.core.source import topk_cache
    from vqlab.fit import distill, targets
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    jsonl = _answers(tmp_path / "a.jsonl", FIVE)
    _rows_from(monkeypatch, d, build, jsonl, tmp_path / "streamed", "--seq-len", "24")
    a = argparse.Namespace(seq_len=24, top_k=5, batch_size=1, seed=None,
                           student_template=str(d), force_memory=True, drop_ids=None,
                           include_capped=False)
    distill._score_cross(a, build(), _Tok(), jsonl, tmp_path / "resident", None,
                         {"teacher": str(d), "seed": None, "chat_wrapped": True,
                          "numerics": "resident"}, {"forced": True})
    harness = {"numerics", "streamed", "score_chunk", "scorer_variant", "memory",
               "captured_mass", "batch_sums"}
    for sub in ("", targets.VALID):
        s, r = tmp_path / "streamed" / sub, tmp_path / "resident" / sub
        ms, mr = (json.loads((x / topk_cache.META).read_text()) for x in (s, r))
        assert {k: v for k, v in ms.items() if k not in harness} == {
            k: v for k, v in mr.items() if k not in harness}
        assert ms["batch_sums"]["answer_positions"] == mr["batch_sums"]["answer_positions"]
        ts, tr = targets.Targets.load(s), targets.Targets.load(r)
        assert np.array_equal(ts.tokens, tr.tokens) and np.array_equal(ts.weights, tr.weights)
        w = ts.weights > 0
        _, i_s, l_s, _ = ts.batch(range(len(ts)))
        _, i_r, l_r, _ = tr.batch(range(len(tr)))
        # exact on the tiny model: every index and logprob equal (max |d| 0.0)
        assert np.array_equal(np.array(i_s)[w], np.array(i_r)[w])
        assert np.array_equal(np.array(l_s)[w], np.array(l_r)[w])


def test_one_row_scorers_refuse_more_rows_per_pass():
    calls = []
    entry = {"fn": lambda m, ids, a: calls.append(ids) or "logits"}
    assert list(stream_score.row_logits_of(entry, None, [[1, 2]], None)) == ["logits"]
    assert calls == [[1, 2]]                        # the one-row call, as on master
    with pytest.raises(SystemExit, match="multi-row passes are validated on"):
        list(stream_score.row_logits_of(entry, None, [[1, 2], [3, 4]], None))
    for mt in ("qwen3_5", "qwen3_5_moe", "qwen4_exp", "glm5_next", "deepseek_v4"):
        assert stream_score.SCORERS[mt].get("multi_row")
        assert mt in stream_score.MULTI_ROW_ONLY        # the refusal names who may


def test_rows_need_refuses_no_rows(tmp_path):
    _, cfg = stream_score.fixed_need(_artifact(tmp_path / "m"))
    with pytest.raises(ValueError, match="no rows to price"):
        stream_score.rows_need(cfg, [])


def test_duplicate_conversations_are_scored_once(tmp_path, monkeypatch):
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    same = [([20, 21, 22], False, 1)] * 3 + [([30, 31], False, 2)]
    passes = _counting(monkeypatch)
    _rows_from(monkeypatch, d, build, _answers(tmp_path / "a.jsonl", same),
               tmp_path / "c", "--seq-len", "24")
    assert passes == [2]
    from vqlab.fit import targets
    t = targets.Targets.load(tmp_path / "c")
    assert len(t) == 4 and np.array_equal(t.tokens[0], t.tokens[2])


def test_a_targets_refusal_is_a_fail_line(tmp_path, monkeypatch):
    """A DistillError from the shared targets code (here: no conversation
    in the file aligns: all refused) ends stream-score with a FAIL line, not a traceback."""
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    bad = tmp_path / "a.jsonl"
    bad.write_text(json.dumps({"id": "q0", "stop": "eos", "tokens": [1, 2, 3]}) + "\n")
    with pytest.raises(SystemExit, match=r"^FAIL: .*conversations refused"):
        _rows_from(monkeypatch, d, build, bad, tmp_path / "c", "--seq-len", "24")


# ------------------------------------------------- qwen4_exp, several rows
# A tiny random qwen4_exp (Qwen3.8-Flash-Next's family): two gated-delta
# layers that are also PLE layers (n-gram lookup, the PLE conv window) and
# two QSA attention layers whose indexer budget (4) is below the row
# lengths, hyper-connections tiled x2, chunk 4.
QWEN4 = {
    "hidden_size": 32, "num_hidden_layers": 4,
    "layer_types": ["linear_attention", "full_attention"] * 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 96,
    "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 12,
    "shared_expert_intermediate_size": 10,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "linear_key_head_dim": 8, "linear_value_head_dim": 8,
    "hc_count": 2, "hc_lowrank": 8,
    "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 8,
    "indexer_budget": 4, "indexer_compress_ratio": 2,
    "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 500,
    "make_ngram_vocab_size_divisible_by": 8, "split_ngram_parts": 2,
    "ple_embed_dim": 16, "ple_layer_ids": [1, 3], "eos_token_id": 0,
    "rope_parameters": {"rope_theta": 10000, "partial_rotary_factor": 0.5,
                        "mrope_section": [2, 1, 1]},
}


def _tiny_qwen4_factory():
    """_tiny_factory for qwen4_exp, through the vendored architecture
    (the one stream-score loads it with)."""
    import mlx.utils

    from vqlab.family import model_loader
    if not model_loader.install_vendored_arch():
        pytest.skip("knurlogic (the qwen4_exp architecture) is not installed")
    from mlx_lm.models import qwen4_exp
    cfg = {"model_type": "qwen4_exp", "text_config": QWEN4}
    mx.random.seed(1234)
    first = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(cfg))
    weights = mlx.utils.tree_flatten(first.parameters())
    mx.eval([w for _, w in weights])

    def build():
        m = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(cfg))
        m.load_weights(weights)
        m.eval()
        return m
    return cfg, build, weights


def test_qwen4_exp_rows_in_one_pass_equal_each_row_alone_bit_for_bit():
    mx.set_default_device(mx.cpu)
    _, build, _ = _tiny_qwen4_factory()
    together = list(stream_score.score_qwen4_exp(build(), ROWS, _args()))
    assert [t.shape for t in together] == [(len(r) - 1, 96) for r in ROWS]
    for r, t in zip(ROWS, together, strict=True):
        (alone,) = stream_score.score_qwen4_exp(build(), [r], _args())
        assert np.array_equal(np.array(alone), np.array(t))


def test_qwen4_exp_one_row_is_the_resident_chunked_forward():
    """The streamed walk of one row against the model's own __call__ over
    the same 4-token chunks with one cache list (rule 5 on the tiny model):
    the PLE history, masks and indexer reach every layer as they do there."""
    mx.set_default_device(mx.cpu)
    _, build, _ = _tiny_qwen4_factory()
    row = ROWS[3]
    (streamed,) = stream_score.score_qwen4_exp(build(), [row], _args())
    m = build()
    cache = m.make_cache()
    ids = mx.array([row[:-1]])
    direct = mx.concatenate([m(ids[:, s:s + 4], cache)[0].astype(mx.float32)
                             for s in range(0, ids.shape[1], 4)], axis=0)
    assert np.array_equal(np.array(streamed), np.array(direct))


def test_qwen4_exp_rows_from_with_check_rows_equals_one_row_passes(tmp_path, monkeypatch):
    """--check-rows on qwen4_exp: the check passes, stamps the identity,
    keeps its one-pass rows (only the rest are scored after it), and the
    cache equals one written a row per pass."""
    from vqlab.core.source import topk_cache
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_qwen4_factory()
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    jsonl = _answers(tmp_path / "a.jsonl", FIVE)
    passes = []
    real = stream_score.SCORERS["qwen4_exp"]
    monkeypatch.setattr(stream_score, "SCORERS", {**stream_score.SCORERS, "qwen4_exp": {
        **real, "fn": lambda m, rows, a: passes.append(len(rows)) or real["fn"](m, rows, a)}})
    _rows_from(monkeypatch, d, build, jsonl, tmp_path / "checked", "--seq-len", "24",
               "--check-rows", "3")
    assert passes == [3, 1, 1, 1, 2]             # the check's pass, its 3 alone, the rest
    meta = json.loads((tmp_path / "checked" / topk_cache.META).read_text())
    assert meta["rows_check"] == stream_score.ROWS_CHECKED
    _rows_from(monkeypatch, d, build, jsonl, tmp_path / "single", "--seq-len", "24",
               "--rows-per-pass", "1")
    _same(_cache_arrays(tmp_path / "checked"), _cache_arrays(tmp_path / "single"))
    passes.clear()
    _rows_from(monkeypatch, d, build, jsonl, tmp_path / "checked", "--seq-len", "24",
               "--check-rows", "3")
    assert passes == []                          # a checked, finished cache resumes whole


def test_a_failed_check_rows_refuses_the_run_and_keeps_no_pass(tmp_path, monkeypatch):
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    real = stream_score.SCORERS["qwen3_5_moe"]

    def drifts(m, rows, a):
        """Rows in a shared pass come out shifted: not their one-row walk."""
        for lg in real["fn"](m, rows, a):
            yield lg + (0.5 * mx.arange(lg.shape[-1]) if len(rows) > 1 else 0)
    monkeypatch.setattr(stream_score, "SCORERS", {**stream_score.SCORERS, "qwen3_5_moe": {
        **real, "fn": drifts}})
    out = tmp_path / "c"
    with pytest.raises(SystemExit, match=r"row 0 .* differs from its own pass"):
        _rows_from(monkeypatch, d, build, _answers(tmp_path / "a.jsonl", FIVE), out,
                   "--seq-len", "24", "--check-rows", "2")
    work = out.with_name(out.name + stream_score.PASSES_SUFFIX)
    assert not list(work.glob(stream_score.PASS_GLOB)) and not out.exists()


def test_check_rows_refuses_one_row(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="at least 2 rows"):
        _rows_from(monkeypatch, tmp_path, None, tmp_path / "a.jsonl", tmp_path / "c",
                   "--check-rows", "1")


def test_check_rows_checks_at_most_a_pass(tmp_path, monkeypatch):
    """K above the pass size checks a pass's worth, not a refusal."""
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    passes = _counting(monkeypatch)
    _rows_from(monkeypatch, d, build, _answers(tmp_path / "a.jsonl", FIVE), tmp_path / "c",
               "--seq-len", "24", "--check-rows", "3", "--rows-per-pass", "2")
    assert passes == [2, 1, 1, 2, 1]
    meta = json.loads((tmp_path / "c" / "meta.json").read_text())
    assert meta["rows_check"] == stream_score.ROWS_CHECKED


def _meta(out):
    return json.loads((out / "meta.json").read_text())


def test_a_check_killed_before_it_passed_stamps_nothing(tmp_path, monkeypatch):
    """Killed during the one-row verification: the shared pass stays
    pending, so a rerun neither reads it nor stamps the cache from it."""
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    jsonl = _answers(tmp_path / "a.jsonl", FIVE)
    out = tmp_path / "c"
    _counting(monkeypatch, fail_on=2)                # the first one-row read dies
    with pytest.raises(RuntimeError, match="killed"):
        _rows_from(monkeypatch, d, build, jsonl, out, "--seq-len", "24", "--check-rows", "2")
    work = out.with_name(out.name + stream_score.PASSES_SUFFIX)
    assert stream_score.scored_rows(work) == {} and not stream_score.checked_passes(work)
    passes = _counting(monkeypatch)
    _rows_from(monkeypatch, d, build, jsonl, out, "--seq-len", "24")
    assert passes == [5] and "rows_check" not in _meta(out)


def test_a_resume_with_no_rows_to_check_does_not_claim_the_check(tmp_path, monkeypatch):
    """Passes from a run without --check-rows and one row left: no check
    can run and none is on disk, so the cache carries no rows_check."""
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_factory(True)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    jsonl = _answers(tmp_path / "a.jsonl", FIVE)
    out = tmp_path / "c"
    _counting(monkeypatch, fail_on=3)                # passes 1 and 2 (4 rows) written
    with pytest.raises(RuntimeError, match="killed"):
        _rows_from(monkeypatch, d, build, jsonl, out, "--seq-len", "24",
                   "--rows-per-pass", "2")
    passes = _counting(monkeypatch)
    _rows_from(monkeypatch, d, build, jsonl, out, "--seq-len", "24", "--rows-per-pass", "2",
               "--check-rows", "2")
    assert passes == [1] and "rows_check" not in _meta(out)


def test_rows_need_prices_a_ple_familys_ids_for_every_row():
    from vqlab.core.source import mem_estimate
    cfg = {"model_type": "qwen4_exp", "text_config": QWEN4}
    plain = {"model_type": "qwen4_exp",
             "text_config": {k: v for k, v in QWEN4.items() if k != "ple_layer_ids"}}
    per = mem_estimate.row_ids_bytes_per_token(cfg)
    assert (stream_score.rows_need(cfg, [6, 2, 3]) - stream_score.rows_need(plain, [6, 2, 3])
            == 11 * per)
    # the other rows' activations carry the hc_count streams (hidden 32, bf16)
    assert (stream_score.rows_need(plain, [6, 2, 3]) - stream_score.rows_need(plain, [6])
            == 5 * 32 * 2 * 2)


def test_streamed_tables_is_the_one_ple_matcher_or_none():
    """memory_need's pricing and the layer walk's eager eval share it."""
    from vqlab.core.source.ple_stream import is_streamed_table
    assert stream_score.streamed_tables(True) is is_streamed_table
    assert stream_score.streamed_tables(False) is None


@pytest.mark.parametrize("stream_ple", [False, True], ids=["resident-ple", "stream-ple"])
def test_qwen4_exp_budgeted_walk_is_the_resident_forward(tmp_path, stream_ple):
    """The tiny qwen4_exp from disk (lazy reads, bf16 PLE shards, an index
    as install_ple_stream needs), walked with a budget small enough to bite
    on every layer, with and without --stream-ple's host gather and its
    streamed_tables exclusion: bit-equal to the resident chunked forward."""
    import mlx.utils

    from vqlab.core.source import ple_stream
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_qwen4_factory()
    weights = [(n, w.astype(mx.bfloat16) if ple_stream.is_streamed_table(n) else w)
               for n, w in weights]
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    (d / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {n: "model.safetensors" for n, _ in weights}}))

    def from_disk():
        m = build()
        m.load_weights(str(d / "model.safetensors"))
        return m
    row = ROWS[3]
    m = from_disk()
    cache = m.make_cache()
    ids = mx.array([row[:-1]])
    direct = mx.concatenate([m(ids[:, s:s + 4], cache)[0].astype(mx.float32)
                             for s in range(0, ids.shape[1], 4)], axis=0)
    m = from_disk()
    if stream_ple:
        assert ple_stream.install_ple_stream(m, str(d), verbose=False) == 2
    largest = max(w.nbytes for _, w in mlx.utils.tree_flatten(m.parameters()))
    args = _args()
    args.lazy_over_gb, args.stream_ple = (largest - 1) / GIB, stream_ple
    (walked,) = stream_score.score_qwen4_exp(m, [row], args)
    assert np.array_equal(np.array(walked), np.array(direct))


def _load_binding_nothing(monkeypatch, d):
    from vqlab.core.source import ple_stream
    monkeypatch.setattr(stream_score.runtime_load, "load_for_family",
                        lambda *a, **k: (object(), {}))
    monkeypatch.setattr(stream_score.runtime_load, "resolved_runtime_note", lambda _m: "")
    monkeypatch.setattr(stream_score.distill_export, "apply_tuned_spec", lambda *a: None)
    monkeypatch.setattr(ple_stream, "install_ple_stream", lambda *a, **k: 0)
    a = type("A", (), {"tuned": None, "stream_ple": True})()
    stream_score._load(a, d, {"family": "qwen4_exp"})
    return a


def test_stream_ple_binding_nothing_scores_as_without_it(tmp_path, monkeypatch):
    """A rung whose PLE is not .weight shards (quantized): nothing is
    gathered on the host, so the walk evals the tables like any tensor."""
    d = _header_only(tmp_path / "q", {**CFG, "vocab_size": 10},
                     {"model.layers.1.ngram_embedding.shard_0.codes": GIB})
    assert _load_binding_nothing(monkeypatch, d).stream_ple is False


def test_stream_ple_binding_nothing_refuses_a_price_that_left_shards_out(tmp_path, monkeypatch):
    d = _header_only(tmp_path / "b", {**CFG, "vocab_size": 10},
                     {"model.layers.1.ngram_embedding.shard_0.weight": GIB})
    with pytest.raises(SystemExit, match="bound no table"):
        _load_binding_nothing(monkeypatch, d)


# ------------------------------------- glm5_next and deepseek_v4, several rows
# A tiny random glm5_next: two KDA layers (conv window, recurrent state) and
# two DSA layers whose indexer budget (8) is below the longest row, so it
# selects pooled keys from its own cache; hc 4.
GLM5 = {
    "vocab_size": 96, "hidden_size": 32, "intermediate_size": 16, "moe_intermediate_size": 8,
    "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 2,
    "n_shared_experts": 1, "n_routed_experts": 8, "routed_scaling_factor": 2.5,
    "kv_lora_rank": 8, "q_lora_rank": 16, "qk_rope_head_dim": 0, "v_head_dim": 8,
    "qk_nope_head_dim": 8, "qk_head_dim": 8, "num_experts_per_tok": 2,
    "first_k_dense_replace": 1, "max_position_embeddings": 4096, "rms_norm_eps": 1e-5,
    "index_topk": 8, "index_head_dim": 8, "index_n_heads": 4, "index_kpool": 4,
    "layer_types": ["linear_attention", "deepseek_sparse_attention"] * 2,
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"], "indexer_types": ["full"] * 4,
    "linear_attn_config": {"num_heads": 2, "head_dim": 8, "short_conv_kernel_size": 4,
                           "gate_lower_bound": -5.0},
    "hc_mult": 4,
}
# A tiny random deepseek_v4: layer 0 hash-routed (its tid2eid drawn at
# random, so each row's ids pick its experts), layers 1-2 score-routed with
# compressor and indexer attention past a sliding window of 4; hc 2.
DS4 = {
    "vocab_size": 96, "hidden_size": 32, "num_hidden_layers": 3, "num_attention_heads": 2,
    "q_lora_rank": 16, "o_lora_rank": 16, "o_groups": 2, "head_dim": 16,
    "qk_rope_head_dim": 8, "sliding_window": 4, "compress_ratios": [0, 4, 4],
    "index_n_heads": 2, "index_head_dim": 8, "index_topk": 2, "moe_intermediate_size": 32,
    "n_routed_experts": 8, "num_experts_per_tok": 2, "num_hash_layers": 1, "hc_mult": 2,
    "max_position_embeddings": 4096,
}


def _tiny_vendored_factory(model_type: str):
    """_tiny_factory for a family whose architecture is knurlogic's (the
    copy stream-score loads): glm5_next's text model, or deepseek_v4."""
    import importlib

    import mlx.utils

    from vqlab.family import model_loader
    if not model_loader.install_vendored_arch():
        pytest.skip(f"knurlogic (the {model_type} architecture) is not installed")
    if model_type == "glm5_next":
        lang = importlib.import_module("mlx_lm.models.glm5_next.language")
        args = lang.TextConfig.from_dict({"model_type": "glm5_next_text", **GLM5})
        cls, cfg = lang.LanguageModel, {"model_type": "glm5_next", "text_config": GLM5}
    else:
        mod = importlib.import_module("mlx_lm.models.deepseek_v4")
        args = mod.ModelArgs.from_dict(DS4)
        cls, cfg = mod.Model, {"model_type": "deepseek_v4", **DS4}
    mx.random.seed(1234)
    weights = mlx.utils.tree_flatten(cls(args).parameters())
    weights = [(k, mx.random.randint(0, 8, w.shape).astype(w.dtype) if k.endswith("tid2eid")
                else w) for k, w in weights]
    mx.eval([w for _, w in weights])

    def build():
        m = cls(args)
        m.load_weights(weights)
        m.eval()
        return m
    return cfg, build, weights


VENDORED = ["glm5_next", "deepseek_v4"]
# knurlogic's glm5_next takes a chunk of at most SMALL_L = 4 positions
# through the decode-style branch (absorbed MLA, incremental indexer pool)
# and a wider one through the prefill branch real scoring at chunk 512
# takes (gathered attention, the indexer's full pool, which sets _no_pad).
# 4: every chunk small; 5: wide chunks, every row's last chunk ragged and
# small; 8: a row in one wide chunk, a wide chunk then a small one, and a
# ragged wide-then-small tail.
CHUNKS = [4, 5, 8]


@pytest.mark.parametrize("chunk", CHUNKS)
@pytest.mark.parametrize("mt", VENDORED)
def test_vendored_rows_in_one_pass_equal_each_row_alone_bit_for_bit(mt, chunk):
    mx.set_default_device(mx.cpu)
    _, build, _ = _tiny_vendored_factory(mt)
    fn = stream_score.SCORERS[mt]["fn"]
    together = list(fn(build(), ROWS, _args(chunk)))
    assert [t.shape for t in together] == [(len(r) - 1, 96) for r in ROWS]
    for r, t in zip(ROWS, together, strict=True):
        (alone,) = fn(build(), [r], _args(chunk))
        assert np.array_equal(np.array(alone), np.array(t))


@pytest.mark.parametrize("chunk", CHUNKS)
@pytest.mark.parametrize("mt", VENDORED)
def test_vendored_one_row_is_the_resident_chunked_forward(mt, chunk):
    """One row's streamed walk against the model's own __call__ over the
    same chunks with one cache list (rule 5 on the tiny model):
    glm5_next's attention mask comes from the latent cache, as there."""
    mx.set_default_device(mx.cpu)
    _, build, _ = _tiny_vendored_factory(mt)
    row = ROWS[3]
    (streamed,) = stream_score.SCORERS[mt]["fn"](build(), [row], _args(chunk))
    m = build()
    if mt == "deepseek_v4":
        from vqlab.family.deepseek_v4 import apply_variant
        apply_variant(m.model)                    # the scorer's numerics variant

    def logits(out):
        return getattr(out, "logits", out)[0].astype(mx.float32)
    cache = m.make_cache()
    ids = mx.array([row[:-1]])
    direct = mx.concatenate([logits(m(ids[:, s:s + chunk], cache=cache))
                             for s in range(0, ids.shape[1], chunk)], axis=0)
    assert np.array_equal(np.array(streamed), np.array(direct))


@pytest.mark.parametrize("chunk", CHUNKS)
def test_deepseek_v4_bf16_one_row_is_the_resident_chunked_forward(chunk):
    """In bf16 the scorer's head is the model's own float32 head_logits,
    not a bf16 lm_head cast up: exactly Model.__call__ over the same
    chunks (a cast head differed by up to 0.0055 with the trunk equal)."""
    from vqlab.family.deepseek_v4 import apply_variant
    mx.set_default_device(mx.cpu)
    _, build, _ = _tiny_vendored_factory("deepseek_v4")

    def bf16():
        m = build()
        m.set_dtype(mx.bfloat16)
        return m
    row = ROWS[3]
    (streamed,) = stream_score.SCORERS["deepseek_v4"]["fn"](bf16(), [row], _args(chunk))
    m = bf16()
    apply_variant(m.model)
    cache = m.make_cache()
    ids = mx.array([row[:-1]])
    direct = mx.concatenate([m(ids[:, s:s + chunk], cache=cache)[0].astype(mx.float32)
                             for s in range(0, ids.shape[1], chunk)], axis=0)
    assert np.array_equal(np.array(streamed), np.array(direct))


@pytest.mark.parametrize("mt", VENDORED)
def test_vendored_rows_from_with_check_rows_equals_one_row_passes(tmp_path, monkeypatch, mt):
    """--check-rows on glm5_next / deepseek_v4: the check passes and stamps
    the identity, and the cache equals one written a row per pass."""
    from vqlab.core.source import topk_cache
    mx.set_default_device(mx.cpu)
    cfg, build, weights = _tiny_vendored_factory(mt)
    d = _tiny_artifact(tmp_path / "m", cfg, weights)
    jsonl = _answers(tmp_path / "a.jsonl", FIVE)
    passes = []
    real = stream_score.SCORERS[mt]
    monkeypatch.setattr(stream_score, "SCORERS", {**stream_score.SCORERS, mt: {
        **real, "validated": True,
        "fn": lambda m, rows, a: passes.append(len(rows)) or real["fn"](m, rows, a)}})
    _rows_from(monkeypatch, d, build, jsonl, tmp_path / "checked", "--seq-len", "24",
               "--check-rows", "3")
    assert passes == [3, 1, 1, 1, 2]
    meta = json.loads((tmp_path / "checked" / topk_cache.META).read_text())
    assert meta["rows_check"] == stream_score.ROWS_CHECKED
    _rows_from(monkeypatch, d, build, jsonl, tmp_path / "single", "--seq-len", "24",
               "--rows-per-pass", "1")
    _same(_cache_arrays(tmp_path / "checked"), _cache_arrays(tmp_path / "single"))


def test_rows_need_prices_deepseek_v4s_ids_for_every_row():
    """The hash-routed layers read each row's ids through the whole walk."""
    from vqlab.core.source import mem_estimate
    cfg = {"model_type": "deepseek_v4", **DS4}
    assert mem_estimate.row_ids_bytes_per_token(cfg) == mem_estimate.TOKEN_ID_BYTES
    assert mem_estimate.row_ids_bytes_per_token({**cfg, "num_hash_layers": 0}) == 0
