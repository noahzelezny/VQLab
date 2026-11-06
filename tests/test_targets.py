"""fit/targets.py: a targets cache opened for training (memory-mapped top-k,
per-batch reads, the prefix), the split identity a retry must match, and
the partial-then-rename write_split does."""
import json
import shutil

import mlx.core as mx
import numpy as np
import pytest

from vqlab.core.source import topk_cache
from vqlab.fit import targets as T
from vqlab.fit.vq_train import DistillError
from vqlab.selftest import synthetic_model as sm

pytestmark = pytest.mark.usefixtures("cpu")


def test_targets_prefix_keeps_each_rows_first_positions(tmp_path):
    rows = np.arange(2 * 16, dtype=np.int32).reshape(2, 16) % sm.DISTILL_VOCAB
    cache = sm.tiny_targets(sm.tiny_lm(), rows, tmp_path / "t")
    whole, head = T.Targets.load(cache), T.Targets.load(cache, prefix=4)
    assert head.tokens.tolist() == whole.tokens[:, :4].tolist()
    _, _, lp, _ = head.batch(range(2))
    assert mx.array_equal(lp, whole.batch(range(2))[2][:, :4]).item()
    assert T.Targets.load(cache, prefix=99).seq_len == 16
    assert len(T.Targets.load(cache, rows=1)) == 1


def test_batch_reads_the_mapped_rows_in_the_order_asked(tmp_path):
    rows = np.random.default_rng(0).integers(0, sm.DISTILL_VOCAB, (4, 8))
    rows = rows.astype(np.int32)
    cache = sm.tiny_targets(sm.tiny_lm(), rows, tmp_path / "t", top_k=5)
    t = T.Targets.load(cache)
    toks, idx, lp, _ = t.batch(np.array([3, 1]))
    assert toks.tolist() == rows[[3, 1]].tolist() and idx.shape == (2, 8, 5)
    _, idx_all, _, _ = t.batch(range(4))
    assert mx.array_equal(idx, idx_all[mx.array([3, 1])]).item()
    assert lp.dtype == mx.float16 and idx.dtype == mx.int32
    assert t.max_index() < sm.DISTILL_VOCAB


def test_valid_split(tmp_path):
    assert T.valid_split(tmp_path) == []
    rows = np.zeros((1, 4), np.int32)
    sm.tiny_targets(sm.tiny_lm(), rows, tmp_path / T.VALID)
    assert T.valid_split(tmp_path) == [tmp_path / T.VALID]


def test_distinct_ngrams():
    assert T.distinct_ngrams([1, 2, 1, 2, 1, 2], 2) == pytest.approx(2 / 5)
    assert T.distinct_ngrams([1, 2, 3, 4], 3) == 1.0


def _identity(**over):
    src = {"teacher": "t", "source": T.SELFGEN, "gen_seed": 1234, "seeds": ["The"],
           "temp": 1.0, "max_tokens_per_seed": 64, "numerics": {"mlx": "x"}, **over}
    return T.split_identity(src, "train", 16, 8, 1)


def test_split_done_compares_every_identity_key(tmp_path):
    d = tmp_path / "c"
    ident = _identity()
    assert T.split_done(d, ident, 4) is False
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({**ident, "num_samples": 4, "shape": [4, 16, 8]}))
    assert T.split_done(d, ident, 4) is True
    for k, v in (("temp", 0.5), ("max_tokens_per_seed", 9), ("numerics", {}), ("teacher", "u"),
                 ("seeds", ["A"]), ("gen_seed", 1)):
        with pytest.raises(DistillError, match=f"{k} differ"):
            T.split_done(d, _identity(**{k: v}), 4)
    with pytest.raises(DistillError, match="batch_size"):
        T.split_done(d, T.split_identity(ident, "train", 16, 8, 2), 4)
    with pytest.raises(DistillError, match="num_samples"):
        T.split_done(d, ident, 5)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "junk").write_text("")
    with pytest.raises(DistillError, match="no cache meta"):
        T.split_done(tmp_path / "x", ident, 4)


def test_split_done_refuses_an_unseeded_split(tmp_path):
    ident = _identity(gen_seed="unseeded")
    (tmp_path / "meta.json").write_text(json.dumps({**ident, "num_samples": 4}))
    with pytest.raises(DistillError, match="unseeded"):
        T.split_done(tmp_path, ident, 4)


class _Killed(Exception):
    pass


def test_write_split_writes_identity_shape_and_diversity(tmp_path):
    rows = np.random.default_rng(1).integers(0, sm.DISTILL_VOCAB, (2, 8)).astype(np.int32)
    ident = T.split_identity({"source": T.SELFGEN, "gen_seed": 0}, "train", 8, 5, 1)
    meta = T.write_split(sm.tiny_lm(), tmp_path / "c", ident, 2, lambda: rows)
    assert meta["shape"] == [2, 8, 5] and (meta["num_samples"], meta["seq_len"]) == (2, 8)
    assert meta["source"] == T.SELFGEN and 0 < meta["diversity"]["distinct_3"] <= 1
    assert sorted(f.name for f in (tmp_path / "c").iterdir()) == \
        ["meta.json", "teacher_topk.safetensors", "tokens.safetensors"]
    assert T.write_split(sm.tiny_lm(), tmp_path / "c", ident, 2, lambda: rows) is None


def test_write_split_killed_midway_resumes_its_batches(tmp_path):
    """A kill after two of four teacher batches leaves only <split>.partial;
    the rerun keeps the rows and the finished batches and equals a whole run."""
    model = sm.tiny_lm()
    rows = np.random.default_rng(2).integers(0, sm.DISTILL_VOCAB, (4, 8)).astype(np.int32)
    ident = T.split_identity({"source": T.SELFGEN, "gen_seed": 0}, "train", 8, 5, 1)
    T.write_split(model, tmp_path / "whole", ident, 4, lambda: rows)
    calls = {"rows": 0, "batches": 0}

    def make():
        calls["rows"] += 1
        return rows

    def kill_at_third():
        calls["batches"] += 1
        if calls["batches"] == 3:
            raise _Killed

    d = tmp_path / "c"
    with pytest.raises(_Killed):
        T.write_split(model, d, ident, 4, make, check=kill_at_third)
    assert not d.exists() and (tmp_path / "c.partial").exists()
    calls["batches"] = 10
    T.write_split(model, d, ident, 4, make, check=kill_at_third)
    assert calls == {"rows": 1, "batches": 12}       # 2 batches redone, rows kept
    assert not (tmp_path / "c.partial").exists()
    for f in ("teacher_topk.safetensors", "tokens.safetensors"):
        assert (d / f).read_bytes() == (tmp_path / "whole" / f).read_bytes()
    assert json.loads((d / "meta.json").read_text()) == \
        json.loads((tmp_path / "whole" / "meta.json").read_text())


def test_write_split_discards_a_partial_of_another_identity(tmp_path):
    model = sm.tiny_lm()
    rows = np.random.default_rng(3).integers(0, sm.DISTILL_VOCAB, (2, 8)).astype(np.int32)
    old = T.split_identity({"source": T.SELFGEN, "gen_seed": 0}, "train", 8, 5, 1)

    def kill():
        raise _Killed
    with pytest.raises(_Killed):
        T.write_split(model, tmp_path / "c", old, 2, lambda: rows, check=kill)
    new = T.split_identity({"source": T.SELFGEN, "gen_seed": 0}, "train", 8, 6, 1)
    other = rows[::-1].copy()
    meta = T.write_split(model, tmp_path / "c", new, 2, lambda: other)
    assert meta["top_k"] == 6
    toks = np.array(mx.load(str(tmp_path / "c" / "tokens.safetensors"))["tokens"])
    assert (toks == other).all()


def test_write_split_lands_beside_the_selfgen_text_it_scored(tmp_path):
    """The self-generated text (and its record) lives in the split dir before
    the cache lands; the split is still written there and the text kept."""
    d = tmp_path / "c"
    d.mkdir()
    for name in T.KEPT - {T.VALID}:
        (d / name).write_text("{}\n")
    rows = np.random.default_rng(1).integers(0, sm.DISTILL_VOCAB, (2, 8)).astype(np.int32)
    ident = T.split_identity({"source": T.SELFGEN, "gen_seed": 0}, "train", 8, 5, 1)
    assert T.write_split(sm.tiny_lm(), d, ident, 2, lambda: rows) is not None
    assert T.KEPT - {T.VALID} <= {f.name for f in d.iterdir()}
    assert not d.with_name("c" + T.PARTIAL).exists()
    (d / "meta.json").unlink()
    (d / "stray").write_text("")
    with pytest.raises(DistillError, match="no cache meta"):
        T.split_done(d, ident, 2)


def test_loss_weights_ride_along_each_batch(tmp_path):
    rows = np.random.default_rng(5).integers(0, sm.DISTILL_VOCAB, (3, 8)).astype(np.int32)
    cache = sm.tiny_targets(sm.tiny_lm(), rows, tmp_path / "t")
    assert T.Targets.load(cache).batch(range(2))[3] is None
    w = np.tile(np.arange(8, dtype=np.float32), (3, 1))
    topk_cache.write_weights(cache, w)
    t = T.Targets.load(cache, prefix=4)
    assert np.array_equal(np.array(t.batch(np.array([2, 0]))[3]), w[[2, 0], :4])


def test_write_split_with_a_student_keeps_its_rows_weights_and_refuses_before_rename(tmp_path):
    rows = np.random.default_rng(6).integers(0, sm.DISTILL_VOCAB, (2, 8)).astype(np.int32)
    ident = T.split_identity({"source": T.SCORED_TEXT, "gen_seed": 0}, "train", 8, 5, 1)
    student = T.StudentRows(rows[::-1].copy(), np.ones((2, 8), np.float32),
                            lambda s, i, lp: (i, lp, {"n": 1.0}), lambda m: None)
    meta = T.write_split(sm.tiny_lm(), tmp_path / "c", ident, 2, lambda: rows,
                         student=student)
    assert meta["batch_sums"] == {"n": 2.0}
    t = T.Targets.load(tmp_path / "c")
    assert np.array_equal(t.tokens, rows[::-1]) and t.weights.sum() == 16

    def refuse(_m):
        raise DistillError("too much extra-id mass")
    with pytest.raises(DistillError):
        T.write_split(sm.tiny_lm(), tmp_path / "d", ident, 2, lambda: rows,
                      student=T.StudentRows(rows, np.ones((2, 8), np.float32),
                                            student.transform, refuse))
    assert not (tmp_path / "d").exists()


def test_a_student_split_killed_after_its_rows_rewrite_resumes_from_the_teachers_rows(tmp_path):
    """The kill lands between the student rows rewrite (TOKENS) and the
    rename (here: accept refuses once). The resume scores the TEACHER's rows
    again, so the cache equals an unkilled run's, never the student's rows
    scored with the teacher-offset remap."""
    model = sm.tiny_lm()
    rows = np.random.default_rng(7).integers(0, sm.DISTILL_VOCAB, (2, 8)).astype(np.int32)
    ident = T.split_identity({"source": T.SCORED_TEXT, "gen_seed": 0}, "train", 8, 5, 1)

    def transform(_start, i, lp):
        return i, lp, {"n": 1.0}
    calls = {"accept": 0}

    def kill_once(_m):
        calls["accept"] += 1
        if calls["accept"] == 1:
            raise _Killed
    student = T.StudentRows(rows[::-1].copy(), np.ones((2, 8), np.float32), transform,
                            kill_once)
    whole = T.write_split(model, tmp_path / "whole", ident, 2, lambda: rows,
                          student=T.StudentRows(student.tokens, student.weights,
                                                student.transform, lambda m: None))
    with pytest.raises(_Killed):
        T.write_split(model, tmp_path / "c", ident, 2, lambda: rows, student=student)
    part = tmp_path / "c.partial"
    assert np.array_equal(np.array(mx.load(str(part / "tokens.safetensors"))["tokens"]),
                          rows[::-1])                      # TOKENS was rewritten
    meta = T.write_split(model, tmp_path / "c", ident, 2, lambda: pytest.fail("rows redone"),
                         student=student)
    assert meta == whole and not part.exists()
    for f in ("teacher_topk.safetensors", "tokens.safetensors"):
        assert (tmp_path / "c" / f).read_bytes() == (tmp_path / "whole" / f).read_bytes()


def test_a_partial_without_its_teacher_rows_is_discarded(tmp_path):
    """An older-layout partial (identity, but its rows only in TOKENS) is
    rescored from rows(), not resumed from rows it cannot vouch for."""
    model = sm.tiny_lm()
    rows = np.random.default_rng(8).integers(0, sm.DISTILL_VOCAB, (2, 8)).astype(np.int32)
    ident = T.split_identity({"source": T.SELFGEN, "gen_seed": 0}, "train", 8, 5, 1)
    part = tmp_path / "c.partial"
    part.mkdir()
    mx.save_safetensors(str(part / "tokens.safetensors"), {"tokens": mx.array(rows[::-1].copy())})
    (part / T.PARTIAL_IDENTITY).write_text(json.dumps({**ident, "num_samples": 2}))
    T.write_split(model, tmp_path / "c", ident, 2, lambda: rows)
    toks = np.array(mx.load(str(tmp_path / "c" / "tokens.safetensors"))["tokens"])
    assert (toks == rows).all()


def test_parse_buckets_sorts_and_refuses_bad_specs():
    assert T.parse_buckets("16384,4096, 8192") == (4096, 8192, 16384)
    for bad in ("", "4096,4096", "0,8", "4k"):
        with pytest.raises(DistillError):
            T.parse_buckets(bad)


def _bucketed(tmp_path, sizes=(8, 16), rows=(3, 2)):
    """A bucketed split by hand: one tiny cache per bucket, then the manifest."""
    teacher = sm.tiny_lm()
    root = tmp_path / "set"
    for s, n in zip(sizes, rows, strict=True):
        sm.tiny_targets(teacher, np.full((n, s), s % 7, dtype=np.int32),
                        root / T.bucket_dir(s))
    T.write_manifest(root, {"teacher": "t", "source": T.SCORED_TEXT}, sizes,
                     dict(zip(sizes, rows, strict=True)), 1, 40, {})
    return root


def test_a_bucketed_split_opens_as_its_buckets_shortest_first(tmp_path):
    root = _bucketed(tmp_path, (16, 8), (2, 3))
    t = T.open_targets(root)
    assert isinstance(t, T.Bucketed) and t.sizes == [8, 16] and len(t) == 5
    assert t.seq_len == 16 and T.read_meta(root)["buckets"] == [8, 16]
    m = json.loads((root / T.BUCKETS).read_text())
    assert m["rows"] == {"8": 3, "16": 2} and m["dropped_too_long"] == 1
    assert set(m["meta_sha256"]) == {"8", "16"} and T.meta_file(root).name == T.BUCKETS
    with pytest.raises(DistillError, match="clip"):
        T.open_targets(root, prefix=4)
    single = T.open_targets(root / T.bucket_dir(8))         # one cache: unchanged
    assert isinstance(single, T.Targets) and single.seq_len == 8


def test_an_empty_bucket_has_no_cache_and_a_bucketed_valid_split_is_found(tmp_path):
    root = _bucketed(tmp_path)
    T.write_manifest(root / T.VALID, {"teacher": "t"}, (8, 16), {8: 0, 16: 0}, 0, 0, {})
    assert T.valid_split(root) == [root / T.VALID]
    assert T.cache_dirs(root / T.VALID) == []


def test_a_bucketed_row_cap_is_a_total_shared_by_the_buckets(tmp_path):
    root = _bucketed(tmp_path, (8, 16), (6, 2))
    t = T.Bucketed.load(root, rows=4)
    assert [len(c) for c in t.caches] == [3, 1]
    assert [len(c) for c in T.Bucketed.load(root, rows=1).caches] == [1, 1]
    assert t.caches[0].positions() == 3 * 8


def _merge_pair(tmp_path, ident=None):
    """A main split (buckets 8, 16) with a valid/ at 8, and an added one at
    (8, 32) with a valid/ at 32, built under its own folder."""
    main = _bucketed(tmp_path / "m", (8, 16), (3, 2))
    teacher = sm.tiny_lm()
    sm.tiny_targets(teacher, np.full((1, 8), 2, dtype=np.int32), main / T.VALID / "b8")
    T.write_manifest(main / T.VALID, {"teacher": "t", "source": T.SCORED_TEXT}, (8,),
                     {8: 1}, 0, 0, {})
    add = tmp_path / "new"
    for d, sizes, rows in ((add, (8, 32), (2, 1)), (add / T.VALID, (32,), (1,))):
        for s, n in zip(sizes, rows, strict=True):
            sm.tiny_targets(teacher, np.full((n, s), 5, dtype=np.int32), d / T.bucket_dir(s))
        T.write_manifest(d, ident or {"teacher": "t", "source": T.SCORED_TEXT,
                                      "text_sha256": "other"},
                         sizes, dict(zip(sizes, rows, strict=True)), 2, 50, {"x": 1})
    return main, add


def test_a_merged_split_trains_on_every_cache_of_a_size_as_one(tmp_path):
    main, add = _merge_pair(tmp_path)
    before = (main / T.bucket_dir(8) / topk_cache.TOPK).stat().st_mtime_ns
    dest = T.merge_split(main, add, "more")
    assert dest == main / "more" and not add.exists()
    m = json.loads((main / T.BUCKETS).read_text())
    assert m["buckets"] == [8, 16, 32] and m["rows"] == {"8": 5, "16": 2, "32": 1}
    assert m["caches"]["8"] == ["b8", "more/b8"] and m["dropped_too_long"] == 3
    assert m["longest_dropped"] == 50 and m["refused"] == {"x": 1}
    assert "text_sha256" not in m["identity"]           # the main identity is kept
    assert [s.get("text_sha256") for s in m["sources"]] == [None, "other"]
    assert set(m["meta_sha256"]) == {"b8", "b16", "more/b8", "more/b32"}
    assert (main / T.bucket_dir(8) / topk_cache.TOPK).stat().st_mtime_ns == before
    t = T.open_targets(main)
    assert t.sizes == [8, 16, 32] and len(t) == 8 and t.seq_len == 32
    toks, idx, _, _ = t.caches[0].batch(np.array([4, 0, 3]))   # both caches, one batch
    assert np.asarray(toks)[:, 0].tolist() == [5, 1, 5] and idx.shape[:2] == (3, 8)
    one = T.Targets.load(main / "more" / T.bucket_dir(8))
    assert (np.asarray(idx)[0] == np.asarray(one.indices[1])).all()
    assert len(T.cache_dirs(main)) == 4 and T.read_meta(main)["buckets"] == [8, 16, 32]
    v = json.loads((main / T.VALID / T.BUCKETS).read_text())
    assert v["caches"] == {"8": ["b8"], "32": ["../more/valid/b32"]}
    assert len(T.open_targets(main / T.VALID)) == 2
    assert [len(c) for c in T.Bucketed.load(main, rows=4).caches] == [2, 1, 1]
    with pytest.raises(DistillError, match="already merged"):
        T.merge_split(main, main / "more", "more")


def test_a_merge_refuses_another_objective_and_leaves_both_untouched(tmp_path):
    main, add = _merge_pair(tmp_path, {"teacher": "other", "source": T.SCORED_TEXT})
    before = (main / T.BUCKETS).read_text()
    with pytest.raises(DistillError, match="teacher"):
        T.merge_split(main, add, "more")
    assert add.exists() and (main / T.BUCKETS).read_text() == before
    with pytest.raises(DistillError, match="not a length-bucketed"):
        T.merge_split(main / T.bucket_dir(8), add, "more")


def test_a_merge_killed_after_its_move_is_finished_by_a_rerun(tmp_path):
    main, add = _merge_pair(tmp_path)
    add.rename(main / "more")                    # the move landed, no manifest did
    with pytest.raises(DistillError, match="not a length-bucketed"):
        T.merge_split(main, add, "elsewhere")    # nothing under that name to resume
    assert T.merge_split(main, add, "more") == main / "more"
    m = json.loads((main / T.BUCKETS).read_text())
    assert m["caches"]["8"] == ["b8", "more/b8"] and len(m["sources"]) == 2
    v = json.loads((main / T.VALID / T.BUCKETS).read_text())
    assert v["caches"]["32"] == ["../more/valid/b32"]
    with pytest.raises(DistillError, match="already merged"):
        T.merge_split(main, add, "more")


def test_a_merge_refuses_the_split_itself_and_a_single_cache_valid(tmp_path):
    main, add = _merge_pair(tmp_path)
    with pytest.raises(DistillError, match="holds it"):
        T.merge_split(main, main, "self")
    with pytest.raises(DistillError, match="holds it"):
        T.merge_split(main / T.VALID, main, "up")       # the added folder holds the main
    shutil.rmtree(main / T.VALID)
    sm.tiny_targets(sm.tiny_lm(), np.full((1, 8), 2, dtype=np.int32), main / T.VALID)
    with pytest.raises(DistillError, match="valid splits cannot join"):
        T.merge_split(main, add, "more")
    assert add.exists()


def test_a_main_split_without_valid_takes_the_added_one(tmp_path):
    main, add = _merge_pair(tmp_path)
    shutil.rmtree(main / T.VALID)
    T.merge_split(main, add, "more")
    assert T.valid_split(main) == [main / T.VALID]
    assert len(T.open_targets(main / T.VALID)) == 1


def test_row_concat_reads_like_one_array():
    a, b = np.arange(12).reshape(3, 2, 2), np.arange(12, 20).reshape(2, 2, 2)
    whole, rc = np.concatenate([a, b]), T.RowConcat([a, b])
    assert rc.shape == whole.shape and len(rc[:4]) == 4
    assert (rc[[4, 0, 2], :1] == whole[[4, 0, 2], :1]).all() and (rc[3] == whole[3]).all()
    assert (np.asarray(rc[1:4][0, :2]) == whole[1, :2]).all()


def test_rows_for_holds_padded_tokens_with_a_floor_of_one():
    assert T.rows_for(4, [8, 16, 64]) == [4, 2, 1]
    assert T.rows_for(1, [2048, 18432]) == [1, 1]


def test_a_prefix_past_the_row_is_refused_and_one_equal_to_it_is_the_row(tmp_path):
    teacher = sm.tiny_lm()
    cache = sm.tiny_targets(teacher, np.zeros((2, 16), np.int32), tmp_path / "c")
    assert T.Targets.load(cache, prefix=16).seq_len == 16
    x, idx, lp, _ = T.Targets.load(cache, prefix=16).batch(range(2))
    assert x.shape[1] == idx.shape[1] == lp.shape[1] == 16
    assert T.Targets.load(cache, prefix=17).seq_len == 16          # a canary: the row
    with pytest.raises(DistillError, match="--prefix 17 is longer"):
        T.Targets.load(cache, prefix=17, strict=True)                # training: refused


def test_a_token_file_longer_than_the_topk_is_cut_to_the_scored_positions(tmp_path):
    teacher = sm.tiny_lm()
    cache = sm.tiny_targets(teacher, np.zeros((2, 16), np.int32), tmp_path / "c")
    mx.save_safetensors(str(cache / topk_cache.TOKENS),
                        {"tokens": mx.zeros((2, 17), dtype=mx.int32)})   # one position more
    t = T.Targets.load(cache)
    x, idx, _, _ = t.batch(range(2))
    assert t.seq_len == 16 and x.shape[1] == idx.shape[1] == 16


def test_score_chunk_is_a_source_field_of_the_identity_not_a_merge_key():
    ident = T.split_identity({"source": T.SCORED_TEXT, "score_chunk": 2048}, "train", 8, 5, 1)
    assert ident["score_chunk"] == 2048 and "score_chunk" not in T.MERGE_KEYS


def test_a_chunked_split_merges_into_a_one_pass_one_and_its_chunk_stays_traceable(tmp_path):
    main, add = _merge_pair(tmp_path, {"teacher": "t", "source": T.SCORED_TEXT,
                                       "score_chunk": 512})
    T.merge_split(main, add, "more")
    m = json.loads((main / T.BUCKETS).read_text())
    assert "score_chunk" not in m["identity"]            # the main identity is kept
    assert [s.get("score_chunk") for s in m["sources"]] == [None, 512]
    assert T.read_meta(main)["sources"][1]["score_chunk"] == 512


def test_write_split_scores_in_the_identitys_chunk(tmp_path):
    teacher = sm.tiny_lm()
    rows = np.random.default_rng(3).integers(0, sm.DISTILL_VOCAB, (2, 12)).astype(np.int32)
    ident = T.split_identity({"source": T.SELFGEN, "gen_seed": 0, "score_chunk": 4},
                             "train", 12, 5, 1)
    meta = T.write_split(teacher, tmp_path / "c", ident, 2, lambda: rows)
    assert meta["score_chunk"] == 4
    one = topk_cache.teacher_topk(teacher, rows, 5, 1)
    _, idx, _, _ = topk_cache.read(tmp_path / "c")
    assert np.array_equal(np.sort(np.array(idx), -1), np.sort(np.array(one.indices), -1))


def test_a_streamed_split_never_merges_with_a_resident_one(tmp_path):
    """stream-score's caches carry `streamed` (a MERGE_KEYS key): one
    harness per split, so a streamed split is refused by a resident one."""
    main, add = _merge_pair(tmp_path, {"teacher": "t", "source": T.SCORED_TEXT,
                                       "streamed": True})
    assert "streamed" in T.MERGE_KEYS
    assert T._merge_refusals(main, add) == ["streamed"]
    with pytest.raises(DistillError, match="streamed"):
        T.merge_split(main, add, "more")


def test_streamed_splits_merge_only_at_one_chunk(tmp_path):
    """A streamed hybrid's numbers depend on the chunk (F111/F112), so two
    streamed splits at different chunks are refused; at one chunk they join."""
    ident = {"teacher": "t", "source": T.SCORED_TEXT, "streamed": True, "score_chunk": 512}
    main, add = _merge_pair(tmp_path / "a", {**ident, "score_chunk": 256})
    m = json.loads((main / T.BUCKETS).read_text())
    m["identity"] = ident
    (main / T.BUCKETS).write_text(json.dumps(m))
    assert T._merge_refusals(main, add) == ["score_chunk"]
    main2, add2 = _merge_pair(tmp_path / "b", ident)
    m = json.loads((main2 / T.BUCKETS).read_text())
    m["identity"] = ident
    (main2 / T.BUCKETS).write_text(json.dumps(m))
    assert T._merge_refusals(main2, add2) == []
