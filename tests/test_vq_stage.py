"""runtime/vq_stage.py: refinement stages served as extra VQSwitchLinear terms.

A staged module's forward must equal x @ W^T of the dense reconstruction
base + sum_k fold(alpha_k, C)[codes_k] * base_scale. Tolerance: each partial
output is rounded once to fp16 by its kernel before the fp32 sum, so the
gap is a few fp16 ulps of the output scale (rtol 4e-3 of max |y|), not bit
equality. A 0-stage staged module and an unstaged one are bit-equal to the
base. Tiny shapes, Metal kernels: marked gpu. A stage's row alpha (ROW
ALPHA) is checked on the CPU through the training graph's decode-then-GEMM
switch call (vq_train.switch_graph_call), which is pure mx ops.
"""
import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from vqlab.runtime import vq_pack, vq_stage
from vqlab.runtime import vq_switch as VS

E, OUT, IN, G = 4, 16, 256, 64
Staged = vq_stage.staged_switch(VS.VQSwitchLinear)


def _base(rng, dim, k, live=None):
    codes = rng.integers(0, k, (E, OUT, IN // dim)).astype(np.uint16)
    cb = (rng.standard_normal((k, dim)) * 0.05).astype(np.float16)
    sc = rng.uniform(0.5, 1.5, (E, OUT, IN // G)).astype(np.float16)
    bits = vq_pack.bits_for_k(k)
    packed = vq_pack.pack(codes.astype(np.uint32), bits)
    if live is None:
        return (VS.VQSwitchLinear(mx.array(packed), mx.array(cb), mx.array(sc),
                                  group_size=G, pack_bits=bits, in_features=IN),
                codes, cb, sc)
    codes[~live], sc[~live] = 0, 0
    tbl = np.full((E, OUT), -1, np.int32)
    tbl[live] = np.arange(int(live.sum()), dtype=np.int32)
    m = VS.VQSwitchLinear(mx.array(packed[live]), mx.array(cb), mx.array(sc[live]),
                          group_size=G, pack_bits=bits, in_features=IN,
                          row_table=mx.array(tbl))
    return m, codes, cb, sc


def _dense(codes, cb, sc):
    w = cb.astype(np.float32)[codes.astype(np.int64)].reshape(E, OUT, IN // G, G)
    return (w * sc.astype(np.float32)[..., None]).reshape(E, OUT, IN)


def _staged(rng, base, sc, live, n, k, dim, cls=Staged):
    """`cls` over `base` with n random stages -> (module, dense stage sum)."""
    m = cls.from_base(base, n, k, dim, vq_pack.bits_for_k(k))
    C = rng.standard_normal((k, dim)).astype(np.float32)
    total = np.zeros((E, OUT, IN), np.float32)
    w = {}
    for s in range(n):
        codes = rng.integers(0, k, (E, OUT, IN // dim)).astype(np.uint32)
        alpha = mx.array([0.3 / (s + 1)], dtype=mx.float32)
        book = (mx.array(C) * alpha).astype(mx.float16)
        packed = vq_pack.pack(codes, vq_pack.bits_for_k(k))
        w[f"stage{s}.codes"] = mx.array(packed[live] if live is not None else packed)
        w[f"stage{s}.codebook"] = book
        total += _dense(codes, np.array(book), sc)
    w.update(dict(base.parameters().items()))
    m.load_weights(list(w.items()))
    return m, total


def _x(rng, T):
    x = mx.array(rng.standard_normal((T, 1, 1, IN)).astype(np.float16))
    idx = mx.array(rng.integers(0, E, (T, 2)).astype(np.uint32))
    return x, idx


def _ref(x, idx, W):
    xn, ix = np.array(x.astype(mx.float32))[:, 0, 0], np.array(idx)
    return np.einsum("ti,tkoi->tko", xn, W[ix])


@pytest.mark.gpu
@pytest.mark.parametrize("dim,k", [(4, 16), (8, 256)])
@pytest.mark.parametrize("T", [3, 700])           # fused decode, prefill
@pytest.mark.parametrize("sz", [False, True])
def test_staged_forward_matches_dense(dim, k, T, sz):
    rng = np.random.default_rng(dim * 1000 + T + sz)
    live = None
    if sz:
        live = rng.random((E, OUT)) > 0.4
        live[1] = False
    base, bc, bcb, bsc = _base(rng, 4 if dim == 4 else 8, 2048 if dim == 4 else 16384, live)
    m, stage_w = _staged(rng, base, bsc, live, 2, k, dim)
    x, idx = _x(rng, T)
    y = np.array(m(x, idx).astype(mx.float32))[..., 0, :]
    want = _ref(x, idx, _dense(bc, bcb, bsc) + stage_w)
    assert np.abs(y - want).max() <= 4e-3 * np.abs(want).max()


@pytest.mark.gpu
@pytest.mark.parametrize("T", [3, 700])
def test_zero_stages_and_unstaged_are_the_base(T):
    rng = np.random.default_rng(T)
    base = _base(rng, 4, 2048)[0]
    m0 = Staged.from_base(base, 0, 16, 4, 4)
    m0.load_weights(list(base.parameters().items()))
    x, idx = _x(rng, T)
    want = np.array(base(x, idx)).view(np.uint16)
    assert np.array_equal(np.array(m0(x, idx)).view(np.uint16), want)


@pytest.mark.gpu
def test_staged_model_without_stages_is_the_class():
    assert vq_stage.staged_model(object, {}, VS.VQSwitchLinear, None, None) is object


@pytest.mark.gpu
def test_unloaded_stage_refuses_rather_than_serving_the_base():
    rng = np.random.default_rng(5)
    base = _base(rng, 4, 2048)[0]
    m = Staged.from_base(base, 1, 16, 4, 4)
    w = dict(base.parameters().items())
    w["stage0.codebook"] = mx.ones((16, 4), mx.float16)    # codes never loaded
    m.load_weights(list(w.items()), strict=False)
    with pytest.raises(RuntimeError, match="never loaded"):
        m(*_x(rng, 3))


@pytest.mark.gpu
def test_served_codebook_pads_d8_only():
    assert vq_stage.served_codebook(mx.ones((256, 8))).shape == (2048, 8)
    assert vq_stage.served_codebook(mx.ones((16, 4))).shape == (16, 4)


@pytest.mark.parametrize("K", [256, 512])
@pytest.mark.parametrize("upper", [False, pytest.param(True, marks=pytest.mark.xfail(
    strict=True, reason="gemmseg2's threadgroup codebook holds K half4 and a d8 entry "
    "reads two of them: packed d8 prefill is wrong for codes >= K/2 (not fixed here; "
    "vq_stage serves d8 stage codebooks padded to 2048 rows instead)"))])
@pytest.mark.gpu
def test_d8_prefill_threadgroup_codebook(K, upper):
    """Documents the existing d8 prefill bug the stage padding avoids."""
    rng = np.random.default_rng(K)
    codes = rng.integers(K // 2 if upper else 0, K if upper else K // 2,
                         (E, OUT, IN // 8)).astype(np.uint32)
    cb = (rng.standard_normal((K, 8)) * 0.05).astype(np.float16)
    sc = rng.uniform(0.5, 1.5, (E, OUT, IN // G)).astype(np.float16)
    bits = vq_pack.bits_for_k(K)
    m = VS.VQSwitchLinear(mx.array(vq_pack.pack(codes, bits)), mx.array(cb), mx.array(sc),
                          group_size=G, pack_bits=bits, in_features=IN)
    x, idx = _x(rng, 700)
    y = np.array(m(x, idx).astype(mx.float32))[..., 0, :]
    want = _ref(x, idx, _dense(codes, cb, sc))
    assert np.abs(y - want).max() <= 4e-3 * np.abs(want).max()


class _OpsSwitch(VS.VQSwitchLinear):
    """VQSwitchLinear served by pure mx ops (the training graph's call), so
    the staged composition runs on the CPU."""
    def __call__(self, x, indices, sorted_indices=False):
        from vqlab.fit import vq_train
        return vq_train.switch_graph_call(self, x, indices, sorted_indices)


@pytest.mark.usefixtures("cpu")
def test_all_ones_row_alpha_is_bit_identical_to_none_and_scales_rows():
    rng = np.random.default_rng(0)
    base, _codes, _cb, sc = _base(rng, 4, 16)
    base = _OpsSwitch(base["codes"], base["codebook"], base["vq_scales"], group_size=G,
                      pack_bits=base.pack_bits, in_features=IN)
    ops = vq_stage.staged_switch(_OpsSwitch)
    plain, _ = _staged(np.random.default_rng(1), base, sc, None, 2, 16, 4, ops)
    rows = ops.from_base(base, 2, 16, 4, vq_pack.bits_for_k(16), row_alpha=True)
    w = dict(tree_flatten(plain.parameters()))
    ones = {f"stage{s}.row_alpha": mx.ones((E, OUT), dtype=mx.float16) for s in range(2)}
    rows.load_weights(list({**w, **ones}.items()))
    x, idx = _x(rng, 5)
    assert np.array_equal(np.array(rows(x, idx)), np.array(plain(x, idx)))
    # a row alpha scales its stage's output row by row: stage 1 off by a zero alpha
    half = {**ones, "stage1.row_alpha": mx.zeros((E, OUT), dtype=mx.float16)}
    rows.load_weights(list({**w, **half}.items()))
    one = ops.from_base(base, 1, 16, 4, vq_pack.bits_for_k(16))
    one.load_weights([(k, v) for k, v in w.items() if not k.startswith("stage1.")])
    assert np.allclose(np.array(rows(x, idx).astype(mx.float32)),
                       np.array(one(x, idx).astype(mx.float32)), atol=1e-3)
    held = ops.from_base(base, 1, 16, 4, vq_pack.bits_for_k(16), row_alpha=True)
    held.load_weights([(k, v) for k, v in w.items() if not k.startswith("stage1.")],
                      strict=False)
    with pytest.raises(RuntimeError, match="never loaded"):
        held(x, idx)                    # the row alpha placeholder refuses too
