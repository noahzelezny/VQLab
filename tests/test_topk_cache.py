"""The teacher top-k cache (core/source/topk_cache.py): write/read round
trip in the dwq_cache_teacher format, and the truncated KL's definition."""
import json

import mlx.core as mx
import numpy as np
import pytest

from vqlab.core.source import topk_cache
from vqlab.selftest import synthetic_model as sm


@pytest.fixture(autouse=True)
def _cpu():
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


def test_round_trip_and_format(tmp_path):
    model = sm.tiny_lm()
    rows = np.random.default_rng(0).integers(0, sm.DISTILL_VOCAB, (3, 16)).astype(np.int32)
    top = topk_cache.teacher_topk(model, rows, top_k=8, batch_size=2)
    meta = topk_cache.write(tmp_path / "c", rows, top, {"teacher": "t"})
    assert meta["format"] == topk_cache.FORMAT and meta["shape"] == [3, 16, 8]
    assert 0 < meta["captured_mass"] <= 1
    toks, idx, lp, meta2 = topk_cache.read(tmp_path / "c")
    assert np.array_equal(toks, rows)
    assert meta2 == json.loads((tmp_path / "c/meta.json").read_text())
    assert idx.dtype == mx.int32 and lp.dtype == mx.float16


def test_topk_kl_is_zero_for_the_teacher_and_positive_otherwise():
    model = sm.tiny_lm()
    rows = np.random.default_rng(1).integers(0, sm.DISTILL_VOCAB, (2, 8)).astype(np.int32)
    top = topk_cache.teacher_topk(model, rows, top_k=sm.DISTILL_VOCAB, batch_size=2)
    own = topk_cache.forward_logprobs(model, rows)
    assert float(mx.abs(topk_cache.topk_kl(own, top.indices, top.logprobs)).max()) < 1e-2
    other = topk_cache.forward_logprobs(sm.tiny_lm(seed=5), rows)
    assert float(topk_cache.topk_kl(other, top.indices, top.logprobs).min()) > 0


def test_tempered_objective_ignores_the_tail_and_the_scale():
    t_lp = mx.log(mx.array([[[0.5, 0.25, 0.125]]]))           # top-3 of a wider vocab
    idx = mx.array([[[0, 1, 2]]])
    same = mx.array([[[mx.log(0.5).item(), mx.log(0.25).item(), mx.log(0.125).item(), 9.0]]])
    for temp in (1.0, 2.0):
        kl = topk_cache.topk_kl_tempered(same + 3.0, idx, t_lp, temp)  # shift: no effect
        assert abs(float(kl.item())) < 1e-6                  # the tail entry is not billed
    off = mx.array([[[0.0, 0.0, 0.0, 0.0]]])
    assert float(topk_cache.topk_kl_tempered(off, idx, t_lp, 2.0).item()) > 0
