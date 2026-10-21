"""fit/targets.py: a targets cache opened for training (memory-mapped top-k,
per-batch reads, the prefix), the split identity a retry must match, and
the meta score_split writes."""
import json

import mlx.core as mx
import numpy as np
import pytest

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
    _, _, lp = head.batch(range(2))
    assert mx.array_equal(lp, whole.batch(range(2))[2][:, :4]).item()
    assert T.Targets.load(cache, prefix=99).seq_len == 16
    assert len(T.Targets.load(cache, rows=1)) == 1


def test_batch_reads_the_mapped_rows_in_the_order_asked(tmp_path):
    rows = np.random.default_rng(0).integers(0, sm.DISTILL_VOCAB, (4, 8))
    rows = rows.astype(np.int32)
    cache = sm.tiny_targets(sm.tiny_lm(), rows, tmp_path / "t", top_k=5)
    t = T.Targets.load(cache)
    toks, idx, lp = t.batch(np.array([3, 1]))
    assert toks.tolist() == rows[[3, 1]].tolist() and idx.shape == (2, 8, 5)
    _, idx_all, _ = t.batch(range(4))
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


def test_split_done(tmp_path):
    d = tmp_path / "c"
    assert T.split_done(d, 4, 16, 8, 1234) is False
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({
        "source": T.SELFGEN, "num_samples": 4, "seq_len": 16, "top_k": 8, "gen_seed": 1234}))
    assert T.split_done(d, 4, 16, 8, 1234) is True
    with pytest.raises(DistillError, match="different"):
        T.split_done(d, 4, 16, 8, 99)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "junk").write_text("")
    with pytest.raises(DistillError, match="no cache meta"):
        T.split_done(tmp_path / "x", 4, 16, 8, 1234)


def test_split_done_for_scored_text_checks_the_text_hash(tmp_path):
    d = tmp_path / "c"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({
        "source": T.SCORED_TEXT, "num_samples": 2, "seq_len": 16, "top_k": 8,
        "text_sha256": "abc"}))
    assert T.split_done(d, 2, 16, 8, 1234, T.SCORED_TEXT, "abc") is True
    with pytest.raises(DistillError, match="different"):
        T.split_done(d, 2, 16, 8, 1234, T.SCORED_TEXT, "other")


def test_score_split_writes_identity_shape_and_diversity(tmp_path):
    rows = np.random.default_rng(1).integers(0, sm.DISTILL_VOCAB, (2, 8))
    meta = T.score_split(sm.tiny_lm(), rows.astype(np.int32), tmp_path / "c", 5, 1,
                         {"source": T.SELFGEN, "split": "train"})
    assert meta["shape"] == [2, 8, 5] and (meta["num_samples"], meta["seq_len"]) == (2, 8)
    assert meta["source"] == T.SELFGEN and 0 < meta["diversity"]["distinct_3"] <= 1
