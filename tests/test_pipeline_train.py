"""fit/pipeline_train.py: stage ownership, the memory cut, and that chained
stages (forward and vjp) equal the whole model on a tiny VQ llama."""
import mlx.core as mx
import numpy as np
import pytest

from vqlab.fit import distill_train, vq_train
from vqlab.fit import pipeline_train as P
from vqlab.selftest import synthetic_model as sm


@pytest.fixture(autouse=True)
def _cpu():
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


def test_stages_and_ownership():
    a, b = P.stages([20], 40)
    assert (a.lo, a.hi, b.lo, b.hi) == (0, 20, 20, 40) and a.first and b.last
    assert a.owns("model.embed_tokens.weight") and not b.owns("model.embed_tokens.weight")
    assert b.owns("lm_head.weight") and b.owns("model.norm.weight")
    assert a.owns("model.layers.19.mlp.codebook") and b.owns("model.layers.20.mlp.codebook")
    with pytest.raises(ValueError):
        P.stages([0], 40)


def test_choose_cut_balances_by_budget():
    assert P.choose_cut([1.0] * 40, 0.0, (10.0, 30.0)) == 10
    assert P.choose_cut([1.0] * 40, 0.0, (100.0, 100.0)) == 20
    with pytest.raises(ValueError):
        P.choose_cut([1.0] * 40, 0.0, (5.0, 5.0))


def test_chained_stages_equal_whole_model_forward_and_grad():
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    plan = P.stages([1], 2)
    x = mx.array(np.random.default_rng(0).integers(0, sm.DISTILL_VOCAB, (2, 16)), mx.int32)
    assert P.stage_parity(student, plan, x) == 0.0
    flat = distill_train.flat_trainable(student)
    dtypes = {k: v.dtype for k, v in flat.items()}
    params = {k: v.astype(mx.float32) for k, v in flat.items()}
    with vq_train.train_graph(student, checkpoint_layers=False):
        def whole(p):
            distill_train.apply_params(student, p, dtypes)
            return mx.sum(student(x).astype(mx.float32) ** 2)
        g_ref = mx.grad(whole)(params)
        p0 = {k: v for k, v in params.items() if plan[0].owns(k)}
        p1 = {k: v for k, v in params.items() if plan[1].owns(k)}
        distill_train.apply_params(student, params, dtypes)
        h = P.stage_forward(student, plan[0], x)

        def last(p, hh):
            distill_train.apply_params(student, p, dtypes)
            return mx.sum(P.stage_forward(student, plan[1], hh).astype(mx.float32) ** 2)
        g1, dh = mx.grad(last, argnums=(0, 1))(p1, h)
        keys = list(p0)

        def first(*v):
            distill_train.apply_params(student, dict(zip(keys, v, strict=True)), dtypes)
            return [P.stage_forward(student, plan[0], x)]
        _, g0 = mx.vjp(first, [p0[k] for k in keys], [dh])
    got = {**g1, **dict(zip(keys, g0, strict=True))}
    assert set(got) == set(g_ref)
    assert all(mx.array_equal(got[k], g_ref[k]).item() for k in got)
