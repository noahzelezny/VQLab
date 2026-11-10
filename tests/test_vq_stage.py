"""runtime/vq_stage.py: refinement stages served as extra VQSwitchLinear terms.

A staged module's forward must equal x @ W^T of the dense reconstruction
base + sum_k fold(alpha_k, C)[codes_k] * base_scale. Tolerance: each partial
output is rounded once to fp16 by its kernel before the fp32 sum, so the
gap is a few fp16 ulps of the output scale (rtol 4e-3 of max |y|), not bit
equality. A 0-stage staged module and an unstaged one are bit-equal to the
base. Tiny shapes, Metal kernels: marked gpu (row alphas among them). The
composition itself (row alpha, the loaded guard, set_stages, the
tensor-parallel refusals, the names refine_write shares) is checked on the
CPU through the training graph's decode-then-GEMM switch call
(vq_train.switch_graph_call), which is pure mx ops.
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


def _staged(rng, base, sc, live, n, k, dim, cls=Staged, row_alpha=False):
    """`cls` over `base` with n random stages (`row_alpha`: each with a
    random fp32 row alpha) -> (module, dense stage sum)."""
    m = cls.from_base(base, n, k, dim, vq_pack.bits_for_k(k), row_alpha=row_alpha)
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
        stage = _dense(codes, np.array(book), sc)
        if row_alpha:
            ra = rng.uniform(0.5, 1.5, (E, OUT)).astype(np.float32)
            w[f"stage{s}.row_alpha"] = mx.array(ra)
            stage = stage * ra[..., None]
        total += stage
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
@pytest.mark.parametrize("row_alpha", [False, True])
def test_staged_forward_matches_dense(dim, k, T, sz, row_alpha):
    rng = np.random.default_rng(dim * 1000 + T + sz + 7 * row_alpha)
    live = None
    if sz:
        live = rng.random((E, OUT)) > 0.4
        live[1] = False
    base, bc, bcb, bsc = _base(rng, 4 if dim == 4 else 8, 2048 if dim == 4 else 16384, live)
    m, stage_w = _staged(rng, base, bsc, live, 2, k, dim, row_alpha=row_alpha)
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


def test_staged_model_without_stages_is_the_class():
    assert vq_stage.staged_model(object, {}, VS.VQSwitchLinear, None, None) is object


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
    ones = {f"stage{s}.row_alpha": mx.ones((E, OUT), dtype=mx.float32) for s in range(2)}
    rows.load_weights(list({**w, **ones}.items()))
    x, idx = _x(rng, 5)
    assert np.array_equal(np.array(rows(x, idx)), np.array(plain(x, idx)))
    # a row alpha scales its stage's output row by row: stage 1 off by a zero alpha
    half = {**ones, "stage1.row_alpha": mx.zeros((E, OUT), dtype=mx.float32)}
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


def _ops_base(seed=0):
    rng = np.random.default_rng(seed)
    base, _codes, _cb, sc = _base(rng, 4, 16)
    base = _OpsSwitch(base["codes"], base["codebook"], base["vq_scales"], group_size=G,
                      pack_bits=base.pack_bits, in_features=IN)
    return rng, base, sc


OPS = vq_stage.staged_switch(_OpsSwitch)


@pytest.mark.usefixtures("cpu")
def test_names_agree_with_refine_write():
    """runtime/ cannot import vqlab: its own spelling of the staged class and
    a unit's tensors must be refine_write's (the format's one home)."""
    from vqlab.fit import refine_write, vq_train
    assert Staged.__name__ == vq_stage.STAGED_SWITCH == vq_train.STAGED_SWITCH
    assert vq_stage.STAGE_TENSORS == refine_write.UNIT_TENSORS   # _placeholder's names
    assert vq_stage.ROW_ALPHA == refine_write.ROW_ALPHA
    _rng, base, _sc = _ops_base()
    for ra in (False, True):
        m = OPS.from_base(base, 2, 16, 4, 4, row_alpha=ra)
        stage = {f"p.{k}" for k, _ in tree_flatten(m.parameters()) if k.startswith("stage")}
        assert stage == {k for s in range(2) for k in refine_write.unit_keys("p", s, ra)}
        assert all(refine_write.is_stage_key(k) for k in stage)


@pytest.mark.usefixtures("cpu")
def test_unloaded_stage_refuses_rather_than_serving_the_base():
    rng, base, _sc = _ops_base(5)
    m = OPS.from_base(base, 1, 16, 4, 4)
    w = dict(base.parameters().items())
    w["stage0.codebook"] = mx.ones((16, 4), mx.float16)    # codes never loaded
    m.load_weights(list(w.items()), strict=False)
    with pytest.raises(RuntimeError, match="never loaded"):
        m(*_x(rng, 3))


@pytest.mark.usefixtures("cpu")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_a_cast_placeholder_still_refuses(dtype):
    """set_dtype re-assigns every float tensor (a new array): a cast
    codebook placeholder is still NaN, so the stage still refuses."""
    rng, base, sc = _ops_base(6)
    full, _ = _staged(np.random.default_rng(1), base, sc, None, 1, 16, 4, OPS)
    m = OPS.from_base(base, 1, 16, 4, 4)
    w = dict(tree_flatten(full.parameters()))
    m.load_weights([(k, v) for k, v in w.items() if k != "stage0.codebook"], strict=False)
    m.set_dtype(dtype)
    with pytest.raises(RuntimeError, match=r"stage0\.codebook .*never loaded"):
        m(*_x(rng, 3))


@pytest.mark.usefixtures("cpu")
def test_set_stages_down_and_up_equals_a_fresh_build():
    rng, base, sc = _ops_base(7)
    full, _ = _staged(np.random.default_rng(2), base, sc, None, 2, 16, 4, OPS)
    w = dict(tree_flatten(full.parameters()))
    x, idx = _x(rng, 5)
    one = OPS.from_base(base, 1, 16, 4, 4)
    one.load_weights([(k, v) for k, v in w.items() if not k.startswith("stage1.")])
    want1, want2 = np.array(one(x, idx)), np.array(full(x, idx))
    full.set_stages(1)
    assert "stage1" not in full and full.n_stages == 1
    assert np.array_equal(np.array(full(x, idx)), want1)
    full.set_stages(2)                    # stage 2 is back as a placeholder to load
    with pytest.raises(RuntimeError, match="never loaded"):
        full(x, idx)
    full.load_weights([(k, v) for k, v in w.items() if k.startswith("stage1.")],
                      strict=False)
    assert np.array_equal(np.array(full(x, idx)), want2)
    assert "stage1" not in dict(full.trainable_parameters())
    with pytest.raises(ValueError):
        full.set_stages(-1)


@pytest.mark.usefixtures("cpu")
@pytest.mark.parametrize("cut", ["rows", "scales-in", "codes-in", "book"])
def test_a_tensor_parallel_cut_on_either_axis_refuses(cut):
    """A loader cutting codes/vq_scales in place -- the output rows, or the
    input axis exo cuts for a down_proj -- or a stage tensor of another
    shape: the call refuses, never serves another rank's code words."""
    _rng, base, sc = _ops_base(8)
    m, _ = _staged(np.random.default_rng(3), base, sc, None, 1, 16, 4, OPS)
    if cut == "rows":
        m["vq_scales"] = m["vq_scales"][:, : OUT // 2]
    elif cut == "scales-in":
        m["vq_scales"] = m["vq_scales"][..., :2]
    elif cut == "codes-in":
        m.stage0["codes"] = m.stage0["codes"][..., :1]
    else:
        m.stage0["codebook"] = m.stage0["codebook"][:8]
    with pytest.raises(RuntimeError, match="tensor-parallel"):
        m._stage_modules()


@pytest.mark.usefixtures("cpu")
def test_a_row_alpha_not_in_fp32_refuses():
    _rng, base, sc = _ops_base(10)
    m, _ = _staged(np.random.default_rng(4), base, sc, None, 1, 16, 4, OPS, row_alpha=True)
    m.set_dtype(mx.float16)
    with pytest.raises(RuntimeError, match="not float32"):
        m._stage_modules()


@pytest.mark.usefixtures("cpu")
@pytest.mark.parametrize("where", ["module", "model"])
def test_a_tensor_parallel_shard_of_a_staged_module_is_refused(where):
    from mlx import nn
    _rng, base, _sc = _ops_base(9)

    class Tiny(nn.Module):
        def __init__(self, _args):
            super().__init__()
            self.lin = _OpsSwitch(base["codes"], base["codebook"], base["vq_scales"],
                                  group_size=G, pack_bits=base.pack_bits, in_features=IN)
            if where == "module":
                object.__setattr__(self.lin, "_vq_sharded", (0, 2))
            else:
                object.__setattr__(self, "_vq_sz_shard_args", ({}, (0, 2)))

    cfg = {"vq_stages": {"codebooks": {"d4k16": {"k": 16, "dim": 4}},
                         "modules": {"lin": {"stages": 1, "codebook": "d4k16",
                                             "pack_bits": 4}}}}
    model = vq_stage.staged_model(Tiny, cfg, _OpsSwitch, lambda m, p: (m, p), setattr)
    with pytest.raises(NotImplementedError, match="tensor-parallel"):
        model(None)
