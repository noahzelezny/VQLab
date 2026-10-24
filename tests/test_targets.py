"""fit/targets.py: a targets cache opened for training (memory-mapped top-k,
per-batch reads, the prefix), the split identity a retry must match, and
the partial-then-rename write_split does."""
import json

import mlx.core as mx
import numpy as np
import pytest

from vqlab.core.source import topk_cache
from vqlab.fit import targets as T
from vqlab.fit.vq_train import DistillError
from vqlab.selftest import synthetic_model as sm


@pytest.fixture(autouse=True)
def _cpu():
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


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
