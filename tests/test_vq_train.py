"""fit/vq_train.py: trainable groups, the differentiable decode graph,
the fused-kernel guard (the checks themselves are the selftest's) and the
chunked gated-delta scan training routes linear attention through."""
import importlib
import threading

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models import gated_delta as mlx_gd
from mlx_lm.models import qwen3_5
from mlx_lm.models.switch_layers import SwitchLinear

from vqlab.fit import vq_train
from vqlab.runtime import vq_pack, vq_switch
from vqlab.runtime.vq_dense import VQLinear
from vqlab.selftest import distill_checks, stream_check
from vqlab.selftest import synthetic_model as sm

G = vq_train.Group


pytestmark = pytest.mark.usefixtures("cpu")


@pytest.mark.parametrize("spec, want", [
    ("codebooks,scales", {G.CODEBOOKS, G.SCALES}),
    ("+affine", {G.CODEBOOKS, G.SCALES, G.AFFINE}),
    ("+affine,+norms", {G.CODEBOOKS, G.SCALES, G.AFFINE, G.NORMS}),
    ("+affine-mlp", {G.CODEBOOKS, G.SCALES, G.AFFINE_MLP}),
    ("affine,affine-experts", {G.AFFINE, G.AFFINE_EXPERTS}),
    ("codebooks", {G.CODEBOOKS}),
    ("scales,+norms", {G.SCALES, G.NORMS}),
])
def test_parse_groups(spec, want):
    assert vq_train.parse_groups(spec) == want


def test_parse_groups_refuses_unknown():
    with pytest.raises(ValueError, match="attention"):
        vq_train.parse_groups("+attention")


def test_groups_select_exactly_their_parameters():
    teacher = sm.tiny_lm()
    student, names = sm.tiny_vq_student(teacher)
    nn.quantize(student.model.layers[0].self_attn, group_size=32, bits=4)
    got = vq_train.unfreeze(student, vq_train.parse_groups("codebooks"))
    assert got == sorted(f"{n}.codebook" for n in names)
    got = set(vq_train.unfreeze(student, vq_train.parse_groups("+affine,+norms")))
    assert "model.layers.0.self_attn.q_proj.scales" in got
    assert "model.layers.0.self_attn.q_proj.biases" in got
    assert "model.layers.1.self_attn.q_proj.weight" not in got       # bf16 stays frozen
    assert "model.norm.weight" in got and "model.embed_tokens.weight" not in got
    assert set(dict(_flat(student.trainable_parameters()))) == got


def test_affine_splits_attention_from_mlp_and_leaves_the_head_frozen():
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    nn.quantize(student.model.layers[0].self_attn, group_size=32, bits=4)
    nn.quantize(student.lm_head, group_size=32, bits=4)
    affine = {p for p in vq_train.unfreeze(student, vq_train.parse_groups("+affine"))
              if vq_train.key_group(p) in vq_train.AFFINE_GROUPS}
    assert affine == {f"model.layers.0.self_attn.{m}.{k}" for m in
                      ("q_proj", "k_proj", "v_proj", "o_proj") for k in ("scales", "biases")}
    assert vq_train.unfreeze(student, vq_train.parse_groups("+affine-attn")) == \
        vq_train.unfreeze(student, vq_train.parse_groups("+affine"))
    mlp_only = vq_train.unfreeze(student, vq_train.parse_groups("+affine-mlp"))
    assert not any(vq_train.key_group(p) in vq_train.AFFINE_GROUPS for p in mlp_only)


@pytest.mark.parametrize("name, group", [
    ("language_model.model.layers.3.self_attn.q_proj", G.AFFINE_ATTN),
    ("model.layers.0.linear_attn.in_proj_qkvz", G.AFFINE_ATTN),
    ("model.layers.0.mlp.shared_expert.down_proj", G.AFFINE_MLP),
    ("language_model.lm_head", None),
])
def test_affine_group_by_module_path(name, group):
    assert vq_train.affine_group(name) is group
    if group is not None:
        assert vq_train.key_group(f"{name}.scales") is group


class _TinyMoE(nn.Module):
    """A router (8-bit after quantize, as shipped) and a 4-bit expert stack."""

    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(64, 4, bias=False)
        self.switch_mlp = SwitchLinear(64, 64, 4, bias=False)

    def __call__(self, x):
        idx = mx.argsort(-self.gate(x), axis=-1)[..., :2]
        return self.switch_mlp(mx.expand_dims(x, (-2, -3)), idx).squeeze(-2).sum(axis=-2)


def _tiny_moe() -> nn.Module:
    moe = _TinyMoE()
    nn.quantize(moe, group_size=32, bits=4,
                class_predicate=lambda p, _: p != "gate")
    nn.quantize(moe, group_size=32, bits=8, class_predicate=lambda p, _: p == "gate")
    return moe


def test_affine_experts_trains_the_expert_stack_not_the_8bit_router():
    moe = _tiny_moe()
    assert type(moe.switch_mlp).__name__ == "QuantizedSwitchLinear"
    assert set(vq_train.unfreeze(moe, vq_train.parse_groups("affine-experts"))) == \
        {"switch_mlp.scales", "switch_mlp.biases"}
    with pytest.raises(vq_train.DistillError):          # `affine` is the non-expert set
        vq_train.unfreeze(moe, vq_train.parse_groups("affine"))


def test_affine_8bit_lifts_dwq_rule_for_the_selected_group_only():
    m = nn.Module()
    m.self_attn = nn.Module()
    m.self_attn.q_proj = nn.Linear(64, 64)
    m.mlp = nn.Module()
    m.mlp.up_proj = nn.Linear(64, 64)
    nn.quantize(m, group_size=32, bits=8)
    with pytest.raises(vq_train.DistillError):           # DWQ's rule: 8-bit is left alone
        vq_train.unfreeze(m, vq_train.parse_groups("affine-attn"))
    assert set(vq_train.unfreeze(m, vq_train.parse_groups("affine-attn,affine-8bit"))) == \
        {"self_attn.q_proj.scales", "self_attn.q_proj.biases"}


def test_affine_expert_scales_get_a_gradient():
    moe = _tiny_moe()
    vq_train.unfreeze(moe, vq_train.parse_groups("affine-experts"))
    x = mx.random.normal((3, 64), key=mx.random.key(0))
    grads = nn.value_and_grad(moe, lambda m: (m(x) ** 2).sum())(moe)[1]
    g = dict(tree_flatten(grads))
    assert set(g) == {"switch_mlp.scales", "switch_mlp.biases"}
    assert all(float(mx.abs(v).sum()) > 0 for v in g.values())


def _flat(tree):
    from mlx.utils import tree_flatten
    return tree_flatten(tree)


def test_decode_gradient_closed_form():
    distill_checks.check_decode_gradient()


def test_switch_graph_routing_and_zero_grad():
    distill_checks.check_switch_routing()


def _vq_module(switch: bool, packed: bool):
    """A VQ module with skewed codes (most rows hit a few codewords), K=64,
    d=4; MoE with 4 experts of which the test routes 0, 2 and 3."""
    rng = np.random.default_rng(7)
    n_exp, out_d, in_d, k, dim, g = 4, 8, 128, 64, 4, 32
    codes = np.minimum(rng.geometric(0.2, (n_exp, out_d, in_d // dim)) - 1, k - 1)
    cb = mx.array((rng.standard_normal((k, dim)) * 0.5).astype(np.float16))
    sc = mx.array(rng.uniform(0.5, 1.5, (n_exp, out_d, in_d // g)).astype(np.float16))
    if not switch:
        codes, sc = codes[:1], sc[0]
    stored = (mx.array(vq_pack.pack(codes, 6)) if packed
              else mx.array(codes.astype(np.uint8)))
    if switch:
        return vq_switch.VQSwitchLinear(stored, cb, sc, group_size=g,
                                        pack_bits=6 if packed else 0,
                                        in_features=in_d if packed else None)
    return VQLinear(stored[0], cb, sc, group_size=g, pack_bits=6 if packed else 0,
                    in_features=in_d if packed else None)


def _graph_grads(m, call, args, r, plain: bool):
    """Forward and (dX, d codebook, d scales[, d vq_offsets]) of
    `sum(call(...) * r)`, the codebook being the module's per-expert stack
    when it has one; with `plain`, mlx's own autodiff through the
    undecorated forward instead of the tiled vjp."""
    off = vq_train.OFFSETS in m
    cb_key = vq_train.EXPERT_CODEBOOKS if vq_train.EXPERT_CODEBOOKS in m else "codebook"
    if plain:
        def dense(_self, x):
            spec = vq_train._vq_spec(m, m.group_size)
            return vq_train._dense_forward(x, m.codebook, m.vq_scales, m.codes, spec,
                                           *vq_train._offsets(m))

        def switch(_self, x, idx):
            used = np.unique(np.array(idx))
            remap = np.zeros(int(m.codes.shape[0]), np.uint32)
            remap[used] = np.arange(len(used))
            spec = vq_train._vq_spec(m, m.input_dims // int(m.vq_scales.shape[-1]))
            return vq_train._switch_forward(x, m[cb_key], m.vq_scales, m.codes,
                                            mx.array(used.astype(np.uint32)),
                                            mx.array(remap[np.array(idx)]), spec,
                                            False, *vq_train._offsets(m)
                                            ).reshape(*idx.shape, 1, spec.out_d)
        call = switch if call is vq_train.switch_graph_call else dense

    def loss(x, cbk, scl, *ofs):
        m[cb_key], m.vq_scales = cbk, scl
        if ofs:
            m.vq_offsets = ofs[0]
        return mx.sum(call(m, x, *args[1:]) * r)
    params = (m[cb_key], m.vq_scales, *vq_train._offsets(m))
    fwd = call(m, *args)
    _, grads = mx.value_and_grad(loss, argnums=tuple(range(3 + off)))(args[0], *params)
    m[cb_key], m.vq_scales = params[:2]
    if off:
        m.vq_offsets = params[2]
    return fwd, [np.array(g.astype(mx.float32)) for g in grads]


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("switch", [False, True])
def test_tiled_backward_matches_autodiff(monkeypatch, switch, packed):
    """The tiled vjp (tiles forced small: several row tiles / expert
    chunks) gives the decode graph's own autodiff gradients for X, the
    codebook and the scales, to float32-summation tolerance (mlx's codebook
    scatter sums in fp16, hence its looser bound), forms the identical
    forward, and leaves an unrouted expert's scales at exactly zero."""
    monkeypatch.setattr(vq_train, "TILE_ELEMS", 3 * 128)
    m = _vq_module(switch, packed)
    m.codebook = m.codebook.astype(mx.float32)
    rng = np.random.default_rng(3)
    call = vq_train.switch_graph_call if switch else vq_train.dense_graph_call
    x = mx.array(rng.standard_normal((6, 1, 1, 128) if switch else (5, 128)).astype(np.float32))
    idx = mx.array(np.array([[0, 2]] * 3 + [[2, 3]] * 3, dtype=np.uint32))
    args = (x, idx) if switch else (x,)
    r = mx.array(rng.standard_normal(call(m, *args).shape).astype(np.float32))
    fwd, got = _graph_grads(m, call, args, r, plain=False)
    fwd_ref, want = _graph_grads(m, call, args, r, plain=True)
    assert mx.array_equal(fwd, fwd_ref)
    tols = (1e-5, 4e-3, 2e-3)
    for name, g, w, tol in zip(("x", "codebook", "scales"), got, want, tols, strict=True):
        err = np.abs(g - w).max() / np.abs(w).max()
        assert err < tol, f"d{name} off autodiff by {err:.3g}"
    if switch:
        assert not got[2][1].any()


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("switch", [False, True])
def test_offsets_backward_matches_autodiff(monkeypatch, switch, packed):
    """With vq-offsets (W = s*c + b per group, nonzero b) the tiled vjp
    gives autodiff's gradients for X, the codebook, the scales AND the
    offsets, forms the identical forward, and leaves an unrouted expert's
    offsets at exactly zero."""
    monkeypatch.setattr(vq_train, "TILE_ELEMS", 3 * 128)
    m = _vq_module(switch, packed)
    m.codebook = m.codebook.astype(mx.float32)
    rng = np.random.default_rng(5)
    m.vq_offsets = mx.array((rng.standard_normal(m.vq_scales.shape) * 0.1).astype(np.float16))
    call = vq_train.switch_graph_call if switch else vq_train.dense_graph_call
    x = mx.array(rng.standard_normal((6, 1, 1, 128) if switch else (5, 128)).astype(np.float32))
    idx = mx.array(np.array([[0, 2]] * 3 + [[2, 3]] * 3, dtype=np.uint32))
    args = (x, idx) if switch else (x,)
    r = mx.array(rng.standard_normal(call(m, *args).shape).astype(np.float32))
    fwd, got = _graph_grads(m, call, args, r, plain=False)
    fwd_ref, want = _graph_grads(m, call, args, r, plain=True)
    assert mx.array_equal(fwd, fwd_ref)
    assert len(got) == 4
    for name, g, w, tol in zip(("x", "codebook", "scales", "offsets"), got, want,
                               (1e-5, 4e-3, 2e-3, 2e-3), strict=True):
        err = np.abs(g - w).max() / np.abs(w).max()
        assert err < tol, f"d{name} off autodiff by {err:.3g}"
    if switch:
        assert not got[3][1].any()


def test_offsets_closed_form():
    """d offsets is the group sum of dW = dY^T X (float64 reference), and
    the forward adds the offset to every weight of its group."""
    m = _vq_module(False, False)
    rng = np.random.default_rng(6)
    b = rng.standard_normal(m.vq_scales.shape).astype(np.float16) * np.float16(0.1)
    x = rng.standard_normal((7, 128)).astype(np.float32)
    r = rng.standard_normal((7, 8)).astype(np.float32)
    w0 = np.array(vq_train._dense_forward(mx.eye(128), m.codebook, m.vq_scales, m.codes,
                                          vq_train._vq_spec(m, 32))).T
    m.vq_offsets = mx.array(b)
    w1 = np.array(vq_train._dense_forward(mx.eye(128), m.codebook, m.vq_scales, m.codes,
                                          vq_train._vq_spec(m, 32), m.vq_offsets)).T
    assert np.allclose(w1 - w0, np.repeat(b.astype(np.float32), 32, axis=-1), atol=2e-3)
    _, (*_, g_b) = _graph_grads(m, vq_train.dense_graph_call, (mx.array(x),), mx.array(r),
                                plain=False)
    want = (r.T.astype(np.float64) @ x).reshape(8, 4, 32).sum(-1)
    assert np.abs(g_b - want).max() / np.abs(want).max() < 2e-3          # fp16 offsets out


@pytest.mark.parametrize("switch", [False, True])
def test_zero_offsets_leave_the_forward_bit_identical(switch):
    """`unfreeze` with vq-offsets gives every VQ module a zero offset that
    is trainable, and the step-0 graph forward equals the forward without
    it bit for bit."""
    m = _vq_module(switch, True)
    rng = np.random.default_rng(8)
    call = vq_train.switch_graph_call if switch else vq_train.dense_graph_call
    x = mx.array(rng.standard_normal((6, 1, 1, 128) if switch else (5, 128)).astype(np.float32))
    args = (x, mx.array(np.array([[0, 2]] * 6, dtype=np.uint32))) if switch else (x,)
    before = call(m, *args)
    wrap = nn.Module()
    wrap.lin = m
    paths = vq_train.unfreeze(wrap, vq_train.parse_groups("vq-offsets"))
    assert paths == ["lin.vq_offsets"]
    assert vq_train.key_group(paths[0]) is G.VQ_OFFSETS
    assert m.vq_offsets.shape == m.vq_scales.shape and not m.vq_offsets.any()
    assert mx.array_equal(call(m, *args), before)


def test_tiled_backward_is_the_float64_sum(monkeypatch):
    """The dense vjp's codebook and scales gradients against a float64
    closed form, to float32 rounding, on a skewed code histogram."""
    monkeypatch.setattr(vq_train, "TILE_ELEMS", 3 * 128)
    m = _vq_module(False, False)
    m.codebook = m.codebook.astype(mx.float32)
    rng = np.random.default_rng(4)
    x = rng.standard_normal((7, 128)).astype(np.float32)
    r = rng.standard_normal((7, 8)).astype(np.float32)
    _, (_, g_cb, g_sc) = _graph_grads(m, vq_train.dense_graph_call, (mx.array(x),),
                                      mx.array(r), plain=False)
    codes = np.array(m.codes).astype(np.int64)
    cb = np.array(m.codebook.astype(mx.float32)).astype(np.float64)
    sc = np.array(m.vq_scales.astype(mx.float32)).astype(np.float64)
    dw = (r.T.astype(np.float64) @ x).reshape(8, 4, 32)
    want_sc = (dw * cb[codes].reshape(8, 4, 32)).sum(-1)
    want_cb = np.zeros_like(cb)
    np.add.at(want_cb, codes, (dw * sc[..., None]).reshape(8, 32, 4))
    assert np.abs(g_sc - want_sc).max() / np.abs(want_sc).max() < 2e-3   # fp16 scales out
    assert np.abs(g_cb - want_cb).max() / np.abs(want_cb).max() < 1e-5


def test_layer_boundary_keeps_the_gradients():
    """`eager_layer` (train_graph's checkpoint_layers) changes only when
    things are evaluated: the loss and every trainable gradient equal the
    unbounded graph's, a layer without trainable parameters included."""
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    vq_train.unfreeze(student, vq_train.parse_groups("codebooks,scales,+norms"))
    student.model.layers[0].freeze()
    x = mx.array(np.random.default_rng(2).integers(0, 64, (2, 12)).astype(np.int32))

    def grads(bounded: bool):
        def loss(p):
            student.update(p)
            return mx.sum(student(x).astype(mx.float32) ** 2) / x.size
        with vq_train.train_graph(student, checkpoint_layers=bounded):
            out = mx.value_and_grad(loss)(student.trainable_parameters())
            mx.eval(out)
        return out[0], dict(_flat(out[1]))

    (l1, g1), (l0, g0) = grads(True), grads(False)
    assert float(l1) == float(l0) and g1.keys() == g0.keys()
    assert not any(k.startswith("model.layers.0.") for k in g1)
    for k, g in g1.items():
        assert np.allclose(np.array(g), np.array(g0[k]), rtol=1e-5, atol=1e-6), k


def test_fused_entries_refused_and_restored():
    distill_checks.check_fused_guard()


def test_parity_is_exact_on_the_decode_arm():
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    tokens = mx.zeros((1, 128), dtype=mx.int32)
    rep = vq_train.parity(student, tokens, top_k=8)
    assert rep["max_abs_diff"] == 0.0 and rep["argmax_agreement"] == 1.0
    assert rep["topk_kl_mnats"] == 0.0 and rep["top_k"] == 8


def test_parity_kl_reads_a_graph_runtime_gap_in_mnats(monkeypatch):
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    from vqlab.fit import pipeline_train
    real = pipeline_train.traced_stage_logits
    monkeypatch.setattr(pipeline_train, "traced_stage_logits",
                        lambda m, x: real(m, x) * 1.05)              # a sharper graph
    rep = vq_train.parity(student, np.arange(32, dtype=np.int32)[None], top_k=16)
    # restricted to the top-k, the gate's KL can take either sign
    assert abs(rep["topk_kl_mnats"]) > 1.0 and rep["max_abs_diff"] > 0.0


class _ModeProbe(nn.Module):
    """Returns the training flag its forward sees (mlx-lm models pick
    use_kernel=not self.training from it)."""
    def __call__(self, x):
        return self.training


def test_train_graph_runs_in_training_mode_and_restores():
    m = _ModeProbe()
    m.eval()
    with vq_train.train_graph(m, checkpoint_layers=False):
        assert m(mx.zeros((1,))) is True
    assert m.training is False


def _inputs(t, *, vector, hk=2, hv=4, dk=8, dv=6, b=2, seed=0):
    rng = np.random.default_rng(seed)
    k = rng.standard_normal((b, t, hk, dk))
    gshape = (b, t, hv, dk) if vector else (b, t, hv)
    arrays = {
        "q": 0.3 * rng.standard_normal((b, t, hk, dk)),
        "k": k / np.linalg.norm(k, axis=-1, keepdims=True),
        "v": rng.standard_normal((b, t, hv, dv)),
        "g": rng.uniform(0.5, 1.0, gshape),
        "beta": rng.uniform(0.0, 1.0, (b, t, hv)),
        "state": 0.1 * rng.standard_normal((b, hv, dv, dk)),
    }
    return {n: mx.array(a.astype(np.float32)) for n, a in arrays.items()}


def _mask(t):
    # row 1 left-padded by 3 tokens
    return mx.array(np.arange(t)[None, :] >= np.array([[0], [3]]))


def _rel_err(a, b):
    return float(mx.max(mx.abs(a - b)).item()) / max(float(mx.max(mx.abs(b)).item()), 1e-12)


# T % 64 != 0 over several chunks, T < one chunk, T a whole number of chunks
T_CASES = [150, 5, 128]
SCAN = vq_train.chunked_scan(mlx_gd.gated_delta_ops)


@pytest.mark.parametrize("t", T_CASES)
@pytest.mark.parametrize("masked", [False, True])
def test_chunked_scan_matches_ops(t, masked):
    x = _inputs(t, vector=False)
    mask = _mask(t) if masked else None
    y_ref, s_ref = mlx_gd.gated_delta_ops(*x.values(), mask)
    y, s = SCAN(*x.values(), mask)
    live = mx.ones((2, t, 1, 1)) if mask is None else mask[..., None, None]
    assert _rel_err(y * live, y_ref * live) < 1e-5
    assert _rel_err(s, s_ref) < 1e-5
    if mask is not None:  # a padding position outputs 0, as the Metal kernel
        assert float(mx.max(mx.abs(y[1, :3])).item()) == 0.0


def test_chunked_scan_without_state_keeps_ops_dtypes():
    x = _inputs(20, vector=False)
    x["state"] = None
    x["q"] = x["q"].astype(mx.bfloat16)
    _, s_ref = mlx_gd.gated_delta_ops(*x.values())
    y, s = SCAN(*x.values())
    assert y.dtype == mx.bfloat16 and s.dtype == mx.float32
    assert _rel_err(s, s_ref) < 1e-4


@pytest.mark.parametrize("masked", [False, True])
def test_chunked_scan_gradients_match_ops(masked):
    t = 150
    x = _inputs(t, vector=False)
    mask = _mask(t) if masked else None
    live = mx.ones((2, t, 1, 1)) if mask is None else mask[..., None, None]
    rng = np.random.default_rng(1)
    wy = mx.array(rng.standard_normal((2, t, 4, 6)).astype(np.float32)) * live
    ws = mx.array(rng.standard_normal((2, 4, 6, 8)).astype(np.float32))

    def loss(fn):
        def f(*args):
            y, s = fn(*args, mask)
            return (y * wy).sum() + (s * ws).sum()
        return mx.grad(f, argnums=tuple(range(6)))

    ref = loss(mlx_gd.gated_delta_ops)(*x.values())
    got = loss(SCAN)(*x.values())
    for name, r, gr in zip(x, ref, got, strict=True):
        assert _rel_err(gr, r) < 1e-4, name


def test_chunked_scan_leaves_vector_gates_and_single_tokens_to_ops():
    calls = []

    def per_token(*a):
        calls.append(a[3].shape)
        return mlx_gd.gated_delta_ops(*a)

    scan = vq_train.chunked_scan(per_token)
    scan(*_inputs(9, vector=True).values())
    scan(*_inputs(1, vector=False).values())
    scan(*_inputs(9, vector=False).values())
    assert calls == [(2, 9, 4, 8), (2, 1, 4)]


def _offset_kernel(q, k, v, g, beta, state, mask=None):
    """A stand-in for the runtime's Metal scan: ops' value, visibly moved."""
    y, s = mlx_gd.gated_delta_ops(q, k, v, g, beta, state, mask)
    return y + 1.0, s


def test_a_kernel_scan_takes_the_kernel_value_and_the_chunked_gradient():
    x = _inputs(70, vector=False, dk=vq_train.KERNEL_LANES)
    y_k, s_k = _offset_kernel(*x.values())
    y, s = vq_train.chunked_scan(mlx_gd.gated_delta_ops, kernel=_offset_kernel)(*x.values())
    assert mx.array_equal(y, y_k) and mx.array_equal(s, s_k)

    def grads(scan):
        return mx.grad(lambda *a: sum(o.sum() for o in scan(*a)), argnums=tuple(range(6)))(
            *x.values())
    want = grads(vq_train.chunked_scan(mlx_gd.gated_delta_ops))
    got = grads(vq_train.chunked_scan(mlx_gd.gated_delta_ops, kernel=_offset_kernel))
    for name, w, gr in zip(x, want, got, strict=True):
        assert mx.allclose(gr, w, rtol=1e-5, atol=1e-6), name


def test_a_kernel_scan_leaves_a_dk_the_kernel_cannot_run_to_the_recurrence():
    x = _inputs(70, vector=False)                       # dk 8: not whole lanes
    y, _ = vq_train.chunked_scan(mlx_gd.gated_delta_ops, kernel=_offset_kernel)(*x.values())
    assert mx.array_equal(y, SCAN(*x.values())[0])


def test_kernel_valued_values_a_compiled_function_as_outside_a_transform():
    rng = np.random.default_rng(3)
    a = mx.array(rng.standard_normal((1, 64, 48)).astype(np.float32))
    want = nn.softplus(a)
    seen = {}

    def loss(fn):
        def f(x):
            seen["y"] = fn(x)
            return (seen["y"] * seen["y"]).sum()
        return mx.grad(f)(a)
    plain_grad = loss(nn.softplus)
    grad = loss(vq_train.kernel_valued(nn.softplus, nn.softplus))
    assert mx.array_equal(seen["y"], want)
    assert mx.allclose(grad, plain_grad, rtol=1e-6)


def test_train_graph_values_the_decay_gate_off_the_tracer_and_restores():
    gate = mlx_gd.compute_g
    model = _Wrap(_mlx_lm_linear_attention())
    with vq_train.train_graph(model, checkpoint_layers=False):
        assert mlx_gd.compute_g is not gate
    assert mlx_gd.compute_g is gate


class _Wrap(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layers = [layer]

    def __call__(self, x):
        return self.layers[0](x)


def gated_delta(q, k, v, g, beta, state, *, use_kernel=True):
    """The shape of knurlogic's vendored qwen3_5 entry: it reaches the scan
    by importing knurlogic.engine.gated_delta inside the call."""
    from knurlogic.engine.gated_delta import recurrence
    return recurrence(q, k, v, g, beta, state, use_kernel=use_kernel)


class _VendoredScan(nn.Module):
    """A linear-attention stand-in calling the scan through `gated_delta`."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(32, 2 * 8 + 4 * 6 + 4 + 4)

    def __call__(self, x):
        b, t, _ = x.shape
        q, k, v, a, bb = mx.split(self.proj(x), [8, 16, 40, 44], -1)
        q, k = (y.reshape(b, t, 1, 8) for y in (q, k))
        y, _ = gated_delta(q, k / mx.linalg.norm(k, axis=-1, keepdims=True),
                           v.reshape(b, t, 4, 6), mx.sigmoid(a), mx.sigmoid(bb),
                           mx.zeros((b, 4, 6, 8)), use_kernel=not self.training)
        return y


def _mlx_lm_linear_attention():
    args = qwen3_5.TextModelArgs(
        model_type="qwen3_5_text", hidden_size=32, num_hidden_layers=1,
        linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, num_attention_heads=2, num_key_value_heads=1,
        intermediate_size=64, vocab_size=16)
    return qwen3_5.GatedDeltaNet(args)


# linear attention as mlx-lm defines it, and as knurlogic's vendored arch
# calls it: (model, the scan module, the per-token entry rerouted)
ARCHS = [
    (_mlx_lm_linear_attention, "mlx_lm.models.gated_delta", "gated_delta_ops"),
    (_VendoredScan, "knurlogic.engine.gated_delta", "ops"),
]


@pytest.mark.parametrize("make, scan_name, entry", ARCHS)
def test_train_graph_routes_the_ops_scan_to_chunked_and_restores(make, scan_name, entry):
    scan = importlib.import_module(scan_name)
    mx.random.seed(0)
    model = _Wrap(make())
    x = mx.random.normal((1, 70, 32))
    model.train(True)
    ref = model(x)                      # the per-token ops (use_kernel=False)
    model.train(False)
    ops = getattr(scan, entry)
    with vq_train.train_graph(model, checkpoint_layers=False):
        assert getattr(scan, entry).__qualname__ == "chunked_scan.<locals>.scan"
        got = model(x)
        _, grads = nn.value_and_grad(model, lambda m: m(x).sum())(model)
    assert getattr(scan, entry) is ops and not model.training
    assert _rel_err(got, ref) < 1e-4
    assert any(float(mx.abs(gr).sum().item()) > 0 for _, gr in tree_flatten(grads))


def test_decoder_path_is_the_parameter_prefix_of_the_stack():
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    assert vq_train.decoder_path(student) == "model"
    assert vq_train.decoder_stack(student) is student.model
    with pytest.raises(vq_train.DistillError, match="decoder stack"):
        vq_train.decoder_path(_ModeProbe())


def test_train_graph_is_not_reentrant():
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    with vq_train.train_graph(student, checkpoint_layers=False), \
            pytest.raises(vq_train.DistillError, match="already open"), \
            vq_train.train_graph(student):
        pass
    assert VQLinear.__call__ is not vq_train.dense_graph_call


def test_traced_forward_runs_plainly_without_primals():
    x = mx.array([1.0, 2.0])
    assert mx.array_equal(vq_train.traced_forward(lambda v, y: y * 2, [], x), x * 2).item()
    out = vq_train.traced_forward(lambda v, y: v[0] * y, [mx.array(3.0)], x)
    assert mx.array_equal(out, x * 3).item()


@pytest.mark.parametrize("packed", [False, True])
def test_expert_codebooks_backward_matches_autodiff(monkeypatch, packed):
    """With private per-expert codebooks that differ (so a wrong expert's
    block would show), the chunked vjp gives autodiff's gradients for X,
    every expert's codebook and the scales, forms the identical forward,
    and leaves an unrouted expert's codebook gradient exactly zero."""
    monkeypatch.setattr(vq_train, "TILE_ELEMS", 3 * 128)
    m = _vq_module(True, packed)
    rng = np.random.default_rng(9)
    m.expert_codebooks = mx.array(
        (rng.standard_normal((4, *m.codebook.shape)) * 0.5).astype(np.float32))
    x = mx.array(rng.standard_normal((6, 1, 1, 128)).astype(np.float32))
    idx = mx.array(np.array([[0, 2]] * 3 + [[2, 3]] * 3, dtype=np.uint32))
    r = mx.array(rng.standard_normal((6, 2, 1, 8)).astype(np.float32))
    fwd, got = _graph_grads(m, vq_train.switch_graph_call, (x, idx), r, plain=False)
    fwd_ref, want = _graph_grads(m, vq_train.switch_graph_call, (x, idx), r, plain=True)
    assert mx.array_equal(fwd, fwd_ref)
    for name, g, w, tol in zip(("x", "codebooks", "scales"), got, want,
                               (1e-5, 4e-3, 2e-3), strict=True):
        err = np.abs(g - w).max() / np.abs(w).max()
        assert err < tol, f"d{name} off autodiff by {err:.3g}"
    assert not got[1][1].any() and got[1][0].any()


def test_expert_codebooks_decode_each_expert_with_its_own():
    """decode_weight with a per-expert stack gives, for each expert, the
    shared-codebook decode of that expert's own codebook."""
    m = _vq_module(True, True)
    spec = vq_train._vq_spec(m, 32)
    rng = np.random.default_rng(10)
    stack = rng.standard_normal((4, *m.codebook.shape)) * 0.5
    stack = mx.array(stack.astype(np.float16))
    got = vq_train.decode_weight(m.codes, stack, m.vq_scales, spec)
    for e in range(4):
        one = slice(e, e + 1)
        want = vq_train.decode_weight(m.codes[one], stack[e], m.vq_scales[one], spec)
        assert mx.array_equal(got[e:e + 1], want)


def test_expert_codebooks_start_as_copies_and_leave_step0_bit_identical():
    """`unfreeze` with codebooks-per-expert gives a switch module E copies
    of its codebook, trainable in place of the shared one (a dense VQ linear
    keeps its own codebook out of the probe), and the step-0 graph forward
    equals the shared-codebook forward bit for bit."""
    m = _vq_module(True, True)
    rng = np.random.default_rng(11)
    x = mx.array(rng.standard_normal((6, 1, 1, 128)).astype(np.float32))
    idx = mx.array(np.array([[0, 2]] * 3 + [[1, 3]] * 3, dtype=np.uint32))
    before = vq_train.switch_graph_call(m, x, idx)
    wrap = nn.Module()
    wrap.sw, wrap.lin = m, _vq_module(False, False)
    groups = vq_train.parse_groups("codebooks-per-expert,scales")
    paths = vq_train.unfreeze(wrap, groups)
    assert paths == ["lin.vq_scales", "sw.expert_codebooks", "sw.vq_scales"]
    assert vq_train.key_group("sw.expert_codebooks") is G.CODEBOOKS_PER_EXPERT
    assert m.expert_codebooks.shape == (4, *m.codebook.shape)
    assert all(mx.array_equal(m.expert_codebooks[e], m.codebook) for e in range(4))
    assert mx.array_equal(vq_train.switch_graph_call(m, x, idx), before)


# ------------------------------------------------------ vq-latent (STE)
def _latent_module(packed: bool, init=vq_train.LatentInit.RECON, commit=0.0):
    """A dense VQ module wrapped as `lin`, with its latent initialised and
    vq-latent + scales unfrozen."""
    wrap = nn.Module()
    wrap.lin = _vq_module(False, packed)
    vq_train.init_latents(wrap, init, commit=commit)
    vq_train.unfreeze(wrap, vq_train.parse_groups("vq-latent,scales"))
    return wrap, wrap.lin


@pytest.mark.parametrize("packed", [False, True])
def test_latent_from_the_reconstruction_changes_no_code(packed):
    """Zero-step identity: a latent initialised from scale*codebook[codes]
    re-assigns to exactly the artifact's codes, and the latent forward
    equals the plain graph forward bit for bit."""
    m = _vq_module(False, packed)
    x = mx.array(np.random.default_rng(4).standard_normal((5, 128)).astype(np.float32))
    before = vq_train.dense_graph_call(m, x)
    wrap = nn.Module()
    wrap.lin = m
    vq_train.init_latents(wrap, vq_train.LatentInit.RECON)
    paths = vq_train.unfreeze(wrap, vq_train.parse_groups("vq-latent"))
    assert paths == ["lin.vq_latent"] and vq_train.key_group(paths[0]) is G.VQ_LATENT
    rec = vq_train.reassign_codes(wrap)
    assert rec["changed_vs_base"] == 0 and rec["changed_vs_prev"] == 0
    assert mx.array_equal(vq_train.dense_graph_call(m, x), before)


@pytest.mark.parametrize("commit", [0.0, 0.5])
def test_latent_gradient_is_straight_through(monkeypatch, commit):
    """dL/d latent is dL/dW_q, the dense layer's closed form r^T x (tiles
    forced small), plus 2*beta*(latent - W_q)/numel with a commitment term;
    the scales still get their own gradient."""
    monkeypatch.setattr(vq_train, "TILE_ELEMS", 3 * 128)
    wrap, m = _latent_module(True, commit=commit)
    rng = np.random.default_rng(5)
    m.vq_latent = m.vq_latent + mx.array(rng.standard_normal(m.vq_latent.shape)
                                         .astype(np.float32)) * 0.01
    vq_train.reassign_codes(wrap)
    x = mx.array(rng.standard_normal((5, 128)).astype(np.float32))
    r = mx.array(rng.standard_normal((5, 8)).astype(np.float32))

    def loss(lat, scl):
        m.vq_latent, m.vq_scales = lat, scl
        return mx.sum(vq_train.dense_graph_call(m, x) * r)
    lat0, scl0 = m.vq_latent, m.vq_scales
    d_lat, d_scl = mx.grad(loss, argnums=(0, 1))(lat0, scl0)
    m.vq_latent, m.vq_scales = lat0, scl0
    spec = vq_train._vq_spec(m, m.group_size)._replace(pack_bits=0)
    w_q = vq_train._decode_rows(m._ste_codes, m.codebook, m.vq_scales, spec).astype(mx.float32)
    want = r.T @ x + (2 * commit / lat0.size) * (lat0 - w_q)
    assert np.abs(np.array(d_lat - want)).max() < 1e-5 * np.abs(np.array(want)).max()
    assert mx.any(d_scl != 0).item()


def test_latent_codes_switch_to_the_nearest_entry():
    """Moving one subvector of the latent onto another codeword switches
    exactly that code; the forward then decodes the new one; a zero-scale
    group keeps its codes whatever its latent holds."""
    wrap, m = _latent_module(False)
    spec = vq_train._vq_spec(m, m.group_size)
    codes0 = np.array(m._ste_codes)
    new = (int(codes0[2, 3]) + 1) % m.codebook.shape[0]
    lat = np.array(m.vq_latent)
    sub = slice(3 * spec.dim, 4 * spec.dim)
    lat[2, sub] = np.array(m.codebook[new].astype(mx.float32)) * float(m.vq_scales[2, 0].item())
    sc = np.array(m.vq_scales)
    sc[5, 1] = 0
    lat[5, 32:64] += 3.0
    m.vq_latent, m.vq_scales = mx.array(lat), mx.array(sc)
    rec = vq_train.reassign_codes(wrap)
    got = np.array(m._ste_codes)
    assert got[2, 3] == new
    assert (got != codes0).sum() == 1 and rec["changed_vs_base"] == 1 / codes0.size
    assert vq_train.reassign_codes(wrap)["changed_vs_prev"] == 0
    w = vq_train._decode_rows(m._ste_codes, m.codebook, m.vq_scales,
                              spec._replace(pack_bits=0))
    want = vq_train._decode_rows(mx.array(got), m.codebook, m.vq_scales,
                                 spec._replace(pack_bits=0))
    assert mx.array_equal(w, want)


def test_latent_from_the_teacher_reads_the_fitter_spelling(tmp_path):
    """`--latent-init teacher` reads each module's bf16 tensor under the
    fitter's name (`registry.DENSE_REMAP`) and refuses a teacher without it."""
    from vqlab.core.artifacts.artifact import write_index
    from vqlab.util.fs import write_json
    m = _vq_module(False, False)
    name = "language_model.model.layers.0.mlp.up_proj"
    mlp, layer, stack, lm, wrap = (nn.Module() for _ in range(5))
    mlp.up_proj, layer.mlp, stack.layers, lm.model, wrap.language_model = m, mlp, [layer], stack, lm
    w = np.random.default_rng(6).standard_normal((8, 128)).astype(np.float32)
    key = "model.language_model.layers.0.mlp.up_proj.weight"
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {key: mx.array(w).astype(mx.bfloat16)})
    write_index(tmp_path, {key: "model.safetensors"})
    write_json(tmp_path / "config.json", {})
    assert vq_train.init_latents(wrap, vq_train.LatentInit.TEACHER, tmp_path) == 1
    assert np.allclose(np.array(m.vq_latent), np.array(mx.array(w).astype(mx.bfloat16)
                                                       .astype(mx.float32)))
    with pytest.raises(vq_train.DistillError, match="no dense spelling"):
        vq_train.teacher_key(name, {})
    other = tmp_path / "other"
    other.mkdir()
    _teacher_dir(other, {"x.weight": mx.zeros((2,))})
    with pytest.raises(vq_train.DistillError, match="latent-init recon"):   # the call site's hint
        vq_train.init_latents(wrap, vq_train.LatentInit.TEACHER, other)


def _switch_latent(packed: bool, commit=0.0):
    """A switch VQ module wrapped as `lin`, latent from its reconstruction,
    vq-latent + scales unfrozen."""
    wrap = nn.Module()
    wrap.lin = _vq_module(True, packed)
    vq_train.init_latents(wrap, vq_train.LatentInit.RECON, commit=commit)
    vq_train.unfreeze(wrap, vq_train.parse_groups("vq-latent,scales"))
    return wrap, wrap.lin


_ROUTE = np.array([[0, 2]] * 3 + [[2, 3]] * 3, dtype=np.uint32)


@pytest.mark.parametrize("packed", [False, True])
def test_switch_latent_from_the_reconstruction_changes_no_code(packed):
    """Zero-step identity on an expert stack: a reconstruction latent
    [E, out, in] re-assigns to exactly the artifact's codes, and the latent
    forward equals the plain switch graph's bit for bit."""
    m = _vq_module(True, packed)
    x = mx.array(np.random.default_rng(4).standard_normal((6, 1, 1, 128)).astype(np.float32))
    idx = mx.array(_ROUTE)
    before = vq_train.switch_graph_call(m, x, idx)
    wrap, m = _switch_latent(packed)
    m.codes = _vq_module(True, packed).codes
    assert m.vq_latent.shape == (4, 8, 128)
    assert vq_train.reassign_codes(wrap)["changed_vs_base"] == 0
    assert mx.array_equal(vq_train.switch_graph_call(m, x, idx), before)


@pytest.mark.parametrize("commit", [0.0, 0.5])
def test_switch_latent_gradient_is_straight_through(monkeypatch, commit):
    """dL/d latent of an expert stack is each routed expert's own dW (the sum
    over its (token, expert) pairs of dy^T x; chunks forced small), plus the
    commitment pull on the routed experts; an unrouted expert's latent gets
    exactly zero."""
    monkeypatch.setattr(vq_train, "TILE_ELEMS", 8 * 128)
    wrap, m = _switch_latent(True, commit)
    rng = np.random.default_rng(5)
    m.vq_latent = m.vq_latent + mx.array(rng.standard_normal(m.vq_latent.shape)
                                         .astype(np.float32)) * 0.01
    vq_train.reassign_codes(wrap)
    x = mx.array(rng.standard_normal((6, 1, 1, 128)).astype(np.float32))
    idx = mx.array(_ROUTE)
    r = mx.array(rng.standard_normal((6, 2, 1, 8)).astype(np.float32))

    def loss(lat):
        m.vq_latent = lat
        return mx.sum(vq_train.switch_graph_call(m, x, idx) * r)
    lat0 = m.vq_latent
    d_lat = np.array(mx.grad(loss)(lat0))
    m.vq_latent = lat0
    xs, rs = np.array(x).reshape(6, 128), np.array(r).reshape(6, 2, 8)
    want = np.zeros(lat0.shape, np.float32)
    for t in range(6):
        for j, e in enumerate(_ROUTE[t]):
            want[e] += np.outer(rs[t, j], xs[t])
    spec = vq_train.module_spec(m)._replace(pack_bits=0)
    w_q = np.array(vq_train.decode_weight(m._ste_codes, m.codebook, m.vq_scales, spec)
                   .astype(mx.float32))
    routed = [0, 2, 3]
    want[routed] += (2 * commit / lat0.size) * (np.array(lat0)[routed] - w_q[routed])
    assert not d_lat[1].any()
    assert np.abs(d_lat - want).max() < 1e-5 * np.abs(want).max()


def test_switch_latent_codes_switch_per_expert():
    """Moving one subvector of one expert's latent onto another codeword
    switches exactly that expert's code."""
    wrap, m = _switch_latent(False)
    codes0 = np.array(m._ste_codes)
    new = (int(codes0[3, 2, 5]) + 1) % m.codebook.shape[0]
    lat = np.array(m.vq_latent)
    lat[3, 2, 20:24] = (np.array(m.codebook[new].astype(mx.float32))
                        * float(m.vq_scales[3, 2, 0].item()))
    m.vq_latent = mx.array(lat)
    vq_train.reassign_codes(wrap)
    got = np.array(m._ste_codes)
    assert got[3, 2, 5] == new and (got != codes0).sum() == 1


def _teacher_dir(tmp_path, tensors):
    from vqlab.core.artifacts.artifact import write_index
    from vqlab.util.fs import write_json
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    write_index(tmp_path, dict.fromkeys(tensors, "model.safetensors"))
    write_json(tmp_path / "config.json", {})
    return tmp_path


@pytest.mark.parametrize("layout", ["mlx", "hf-fused"])
def test_switch_latent_from_the_teacher_reads_the_expert_stack(tmp_path, layout):
    """`--latent-init teacher` on an expert stack reads the module's own
    [E, out, in] tensor (an MLX-format teacher) or the HF layout the fitters
    read (`registry.FAMILY`: qwen3_5's fused gate_up halves), and refuses a
    teacher with neither."""
    name = "language_model.model.layers.0.mlp.switch_mlp.up_proj"
    m = _vq_module(True, False)
    sw, mlp, layer, stack, lm, wrap = (nn.Module() for _ in range(6))
    mlp.switch_mlp, layer.mlp, stack.layers, lm.model, wrap.language_model = (
        sw, mlp, [layer], stack, lm)
    sw.up_proj = m
    w = np.random.default_rng(6).standard_normal((4, 8, 128)).astype(np.float32)
    if layout == "mlx":
        tensors = {f"{name}.weight": mx.array(w).astype(mx.bfloat16)}
    else:
        gate_up = np.concatenate([np.zeros_like(w), w], axis=1)    # up is the 2nd half
        tensors = {"model.language_model.layers.0.mlp.experts.gate_up_proj":
                   mx.array(gate_up).astype(mx.bfloat16)}
    teacher = _teacher_dir(tmp_path, tensors)
    assert vq_train.init_latents(wrap, vq_train.LatentInit.TEACHER, teacher) == 1
    assert np.array_equal(np.array(m.vq_latent),
                          np.array(mx.array(w).astype(mx.bfloat16).astype(mx.float32)))
    with pytest.raises(vq_train.DistillError, match="no expert layouts"):
        vq_train.teacher_experts(name, {})


def test_deferred_latents_hold_nothing_until_bound():
    """init_latents(defer=True) gives every VQ module an empty latent and no
    codes; release_latents returns a bound one to that state."""
    wrap = nn.Module()
    wrap.a, wrap.b = _vq_module(True, False), _vq_module(False, True)
    assert vq_train.init_latents(wrap, vq_train.LatentInit.RECON, defer=True) == 2
    assert all(m.vq_latent.size == 0 and vq_train.bound_codes(m) is None
               for _, m in vq_train.latent_modules(wrap))
    start = vq_train.latent_source(wrap, vq_train.LatentInit.RECON)
    wrap.a.vq_latent = start("a")
    vq_train.bind_codes(wrap.a, mx.zeros((1,)))
    vq_train.release_latents(wrap)
    assert wrap.a.vq_latent.size == 0 and vq_train.bound_codes(wrap.a) is None


def test_latent_layers_band():
    """--latent-layers a-b (or a set, 0-1,3): only that band's VQ modules get latents (in the
    asked dtype) and unfreeze; the rest keep frozen codes."""
    assert vq_train.parse_layers("") is None
    assert vq_train.parse_layers("1-2") == {1, 2}
    assert vq_train.parse_layers("3") == {3}
    assert vq_train.parse_layers("0-1,3") == {0, 1, 3}
    for bad in ("2-1", "a-b", "-1", ","):
        with pytest.raises(vq_train.DistillError):
            vq_train.parse_layers(bad)
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    path = vq_train.decoder_path(student)
    n = vq_train.init_latents(student, vq_train.LatentInit.RECON, dtype=mx.bfloat16,
                              layers=frozenset({1}))
    got = vq_train.latent_params(student)
    assert n == len(got) > 0
    assert all(vq_train.layer_index(path, k) == 1 and v.dtype == mx.bfloat16
               for k, v in got.items())
    paths = vq_train.unfreeze(student, frozenset({vq_train.Group.VQ_LATENT}))
    assert sorted(got) == paths
    with pytest.raises(vq_train.DistillError, match=r"layers \[9\]"):
        vq_train.init_latents(sm.tiny_vq_student(sm.tiny_lm())[0], vq_train.LatentInit.RECON,
                              layers=frozenset({9}))


# ------------------------------------------------------------------ LoRA
LORA_ALL = frozenset({G.LORA_ATTN, G.LORA_LINEAR_ATTN, G.LORA_MLP, G.LORA_SHARED,
                      G.LORA_EXPERTS})


@pytest.mark.parametrize("path, group", [
    ("model.layers.0.self_attn.q_proj", G.LORA_ATTN),
    ("language_model.model.layers.0.linear_attn.in_proj_qkv", G.LORA_LINEAR_ATTN),
    ("model.layers.3.mlp.gate_proj", G.LORA_MLP),
    ("model.layers.3.mlp.shared_expert.down_proj", G.LORA_SHARED),
    ("model.layers.3.mlp.shared_experts.down_proj", G.LORA_SHARED),     # DeepSeek
    ("model.layers.3.mlp.switch_mlp.up_proj", G.LORA_EXPERTS),
    ("model.layers.3.mlp.gate", None),                       # the router
    ("model.layers.3.mlp.shared_expert_gate", None),
    ("model.layers.0.linear_attn.conv1d", None),
    ("model.layers.0.linear_attn.norm", None),
    ("model.layers.0.self_attn.q_norm", None),
    ("model.layers.0.self_attn.q_proj.lora_base", None),     # never wrapped twice
    ("lm_head", None),
    ("model.embed_tokens", None),
])
def test_linear_group_by_module_path(path, group):
    assert vq_train.linear_group(path) is group
    if group is not None:
        assert vq_train.key_group(f"{path}.lora_b") is group
        assert vq_train.key_group(f"{path}.weight") is G.FULL_LINEAR
    assert vq_train.key_group("model.layers.0.input_layernorm.weight") is G.NORMS


def _lora_grads(model, groups, x):
    vq_train.unfreeze(model, groups)
    loss = lambda m: (m(x).astype(mx.float32) ** 2).mean()  # noqa: E731
    with vq_train.train_graph(model, checkpoint_layers=False):
        return dict(tree_flatten(nn.value_and_grad(model, loss)(model)[1]))


@pytest.mark.parametrize("kind", ["plain", "affine", "vq"])
def test_lora_starts_at_the_base_and_trains_only_its_adapters(kind):
    teacher = sm.tiny_lm()
    model = sm.tiny_vq_student(teacher)[0] if kind == "vq" else sm.tiny_lm()
    if kind == "affine":
        nn.quantize(model, group_size=32, bits=4,
                    class_predicate=lambda p, m: ".layers." in p and isinstance(m, nn.Linear))
    x = mx.array(np.arange(24, dtype=np.int32)[None] % sm.DISTILL_VOCAB)
    ref = model(x)
    groups = frozenset({G.LORA_ATTN, G.LORA_MLP})
    wrapped = vq_train.add_lora(model, groups, 4, 8.0, seed=1)
    assert len(wrapped) == 2 * 7                    # q k v o + gate up down, 2 layers
    assert mx.array_equal(model(x), ref).item()     # B = 0: the base exactly
    assert vq_train.parity(model, np.array(x), top_k=8)["max_abs_diff"] == 0.0
    g = _lora_grads(model, groups, x)
    assert {k.rsplit(".", 1)[-1] for k in g} == {"lora_a", "lora_b"}
    assert len(g) == 2 * len(wrapped)
    assert all(float(mx.abs(v).sum()) > 0 for k, v in g.items() if k.endswith("lora_b"))
    # dA = B^T dY x: zero while B is
    assert all(float(mx.abs(v).sum()) == 0 for k, v in g.items() if k.endswith("lora_a"))


def test_lora_update_is_the_scaled_low_rank_weight():
    lin = nn.Linear(16, 8, bias=False)
    w = vq_train.LoRALinear(lin, 2, vq_train.lora_scale(2, 6.0), mx.random.key(0))
    w.lora_b = mx.random.normal((8, 2), key=mx.random.key(1))
    x = mx.random.normal((3, 16), key=mx.random.key(2))
    want = x @ (lin.weight + vq_train.lora_delta(w.lora_a, w.lora_b, 3.0)).T
    assert mx.allclose(w(x), want, atol=1e-5).item()


def test_add_lora_is_seeded_and_refuses_an_empty_group():
    a, b = sm.tiny_lm(), sm.tiny_lm()
    for m in (a, b):
        vq_train.add_lora(m, frozenset({G.LORA_ATTN}), 4, 8.0, seed=3)
    pa, pb = dict(tree_flatten(a.parameters())), dict(tree_flatten(b.parameters()))
    assert all(mx.array_equal(pa[k], pb[k]).item() for k in pa if "lora_a" in k)
    assert "model.layers.0.self_attn.q_proj.lora_base.weight" in pa
    with pytest.raises(vq_train.DistillError, match="lora-experts match no linear"):
        vq_train.add_lora(sm.tiny_lm(), frozenset({G.LORA_EXPERTS}), 4, 8.0, seed=0)
    with pytest.raises(vq_train.DistillError, match="rank"):
        vq_train.add_lora(sm.tiny_lm(), frozenset({G.LORA_ATTN}), 0, 8.0, seed=0)
    assert vq_train.artifact_key("x.q_proj.lora_base.weight") == "x.q_proj.weight"


def test_unfreeze_refuses_a_base_parameter_inside_a_wrapper():
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    vq_train.add_lora(student, frozenset({G.LORA_MLP}), 4, 8.0, seed=0)
    with pytest.raises(vq_train.DistillError, match="inside a LoRA-wrapped"):
        vq_train.unfreeze(student, frozenset({G.LORA_MLP, G.SCALES}))


def test_full_linear_trains_the_plain_linears_but_not_head_router_or_norms():
    model = sm.tiny_lm()
    paths = vq_train.unfreeze(model, frozenset({G.FULL_LINEAR}))
    assert len(paths) == 2 * 7 and all(p.endswith(".weight") for p in paths)
    assert not any("lm_head" in p or "norm" in p or "embed" in p for p in paths)


def test_lora_on_the_35b_shape_every_group_and_experts_routed():
    """qwen3_5_moe: attention, linear attention, the shared expert and the
    routed experts adapted; parity exact through the train graph (chunked
    gated delta); every adapter gets a gradient once B moves."""
    model = sm.tiny_hybrid_moe_lm()
    x = mx.array(np.arange(40, dtype=np.int32)[None] % sm.DISTILL_VOCAB)
    ref = model(x)
    # the chunked scan's own fp32 rounding vs the ops scan, LoRA or not
    before = vq_train.parity(model, np.array(x), top_k=8)["max_abs_diff"]
    groups = LORA_ALL - {G.LORA_MLP}
    wrapped = vq_train.add_lora(model, groups, 4, 8.0, seed=2)
    assert {vq_train.linear_group(n) for n in wrapped} == groups
    assert not any(n.endswith((".gate", "shared_expert_gate")) for n in wrapped)
    assert mx.array_equal(model(x), ref).item()
    assert vq_train.parity(model, np.array(x), top_k=8)["max_abs_diff"] == before < 1e-5
    for name, m in model.named_modules():
        if type(m).__name__ in vq_train.LORA_CLASSES:
            m.lora_b = mx.random.normal(m.lora_b.shape, key=mx.random.key(len(name))) * 0.1
    g = _lora_grads(model, groups, x)
    assert len(g) == 2 * len(wrapped)
    assert all(float(mx.abs(v).sum()) > 0 for v in g.values())
    assert all(v.shape[0] == 6 for k, v in g.items() if "switch_mlp" in k)


def test_expert_rank_is_its_own_and_the_scale_is_shared():
    model = sm.tiny_hybrid_moe_lm()
    vq_train.add_lora(model, frozenset({G.LORA_ATTN, G.LORA_EXPERTS}), 4, 8.0, seed=0,
                      expert_rank=2)
    mods = dict(model.named_modules())
    attn = mods["language_model.model.layers.1.self_attn.q_proj"]
    experts = mods["language_model.model.layers.1.mlp.switch_mlp.up_proj"]
    assert attn.lora_a.shape[0] == 4 and experts.lora_a.shape[:2] == (6, 2)
    assert attn.scale == experts.scale == 2.0
    with pytest.raises(vq_train.DistillError, match="at least 1"):
        vq_train.add_lora(sm.tiny_hybrid_moe_lm(), frozenset({G.LORA_EXPERTS}), 4, 8.0,
                          seed=0, expert_rank=-1)


def test_expert_lora_is_each_experts_own_update_and_skips_unrouted_ones():
    sw = SwitchLinear(16, 8, 4, bias=False)
    w = vq_train.LoRASwitchLinear(sw, 2, 0.5, mx.random.key(0))
    w.lora_b = mx.random.normal((4, 8, 2), key=mx.random.key(1))
    x = mx.random.normal((3, 1, 1, 16), key=mx.random.key(2))
    idx = mx.array([[0, 2], [3, 3], [1, 0]])
    got = w(x, idx)
    full = sw.weight + vq_train.lora_delta(w.lora_a, w.lora_b, 0.5)
    for t in range(3):
        for j in range(2):
            e = int(idx[t, j].item())
            assert mx.allclose(got[t, j, 0], x[t, 0, 0] @ full[e].T, atol=1e-5).item()
    w.freeze()
    w.unfreeze(keys=list(vq_train.LORA_PARAMS), recurse=False)
    g = dict(tree_flatten(nn.value_and_grad(w, lambda m: (m(x[:1], idx[:1]) ** 2).sum())(w)[1]))
    routed = mx.abs(g["lora_b"]).sum(axis=(1, 2))
    assert routed[0].item() > 0 and routed[2].item() > 0
    assert routed[1].item() == 0 and routed[3].item() == 0


def _sdpa(q, k, v, cache, scale, mask, sinks=None):
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


@pytest.mark.parametrize("chunk", [8, 5, 1])
def test_chunked_attention_is_the_whole_call_row_for_row_at_any_chunk(chunk):
    """The loss and every gradient equal the whole call's up to summation
    order (each query row's softmax is its own; dL/dk, dL/dv sum over the
    chunks). Causal (the chunk mask made explicit,
    its keys cut at its last row), an array mask with padded key columns,
    and none."""
    mx.random.seed(4)
    q = mx.random.normal((2, 4, 21, 8))
    k, v = mx.random.normal((2, 2, 21, 8)), mx.random.normal((2, 2, 21, 8))
    pad = mx.arange(21)[None, None, None] < mx.array([21, 15])[:, None, None, None]
    causal = mx.arange(21)[:, None] >= mx.arange(21)[None]
    chunked = vq_train.chunked_attention(_sdpa, chunk)
    for mask in ("causal", causal & pad, None):
        def loss(q, k, v, f, mask=mask):
            return mx.sum(f(q, k, v, None, 0.3, mask) ** 2)
        whole = mx.value_and_grad(lambda *a: loss(*a, _sdpa), argnums=(0, 1, 2))(q, k, v)
        got = mx.value_and_grad(lambda *a: loss(*a, chunked), argnums=(0, 1, 2))(q, k, v)
        assert abs(got[0].item() - whole[0].item()) <= 1e-6 * whole[0].item()
        assert mx.allclose(got[1][0], whole[1][0], rtol=1e-5, atol=1e-6).item()
        # outside one, the whole call takes the fused kernel: equal to rounding
        assert mx.allclose(chunked(q, k, v, None, 0.3, mask),
                           _sdpa(q, k, v, None, 0.3, mask), atol=1e-5).item()
        for a, b in zip(got[1][1:], whole[1][1:], strict=True):
            assert mx.allclose(a, b, rtol=1e-5, atol=1e-5).item()


def test_chunked_attention_leaves_short_calls_sinks_and_quantized_caches_alone():
    calls = []

    def sdpa(*a, **k):
        calls.append(k)
        return mx.zeros((1, 1, 4, 2))
    f = vq_train.chunked_attention(sdpa, 8)
    q = mx.zeros((1, 1, 4, 2))
    f(q, q, q, None, scale=1.0, mask="causal")
    f(mx.zeros((1, 1, 16, 2)), q, q, None, scale=1.0, mask=None, sinks=mx.zeros(1))

    class Quant:
        bits = 8
    f(mx.zeros((1, 1, 16, 2)), q, q, Quant(), scale=1.0, mask=None)
    assert len(calls) == 3


def test_train_graph_chunks_every_full_attention_namespace_and_restores_it():
    model = sm.tiny_hybrid_moe_lm()
    spaces = vq_train._attention_namespaces(model)
    assert spaces and all(callable(g[vq_train.ATTENTION_ENTRY]) for g in spaces)
    before = [g[vq_train.ATTENTION_ENTRY] for g in spaces]
    with vq_train.train_graph(model, attn_chunk=8):
        assert all(g[vq_train.ATTENTION_ENTRY] is not f for g, f in zip(spaces, before,
                                                                         strict=True))
    assert [g[vq_train.ATTENTION_ENTRY] for g in spaces] == before
    with vq_train.train_graph(model):       # valued by the runtime's call, unchunked
        assert all(g[vq_train.ATTENTION_ENTRY] is not f for g, f in zip(spaces, before,
                                                                         strict=True))
    assert [g[vq_train.ATTENTION_ENTRY] for g in spaces] == before


@pytest.mark.parametrize("segment", [64, 100, 129])
def test_a_segmented_scan_is_the_whole_scan(segment):
    """Segments are rounded down to whole recurrence chunks and the state at
    each boundary is carried exactly, so the output and final state are the
    whole scan's bit for bit, masked or not; the gradients are equal up to
    fp32 summation order (splitting the graph at chunk boundaries alone
    moves them ~1e-7 relative, checkpoint or not). q and k are unit
    vectors, as the arch's l2 norm makes them."""
    from vqlab.runtime import gated_delta_chunked as gdn
    mx.random.seed(8)
    B, T, H, D = 2, 200, 2, 8
    unit = lambda x: x / mx.linalg.norm(x, axis=-1, keepdims=True)    # noqa: E731
    q, k = unit(mx.random.normal((B, T, H, D))), unit(mx.random.normal((B, T, H, D)))
    v = mx.random.normal((B, T, H, D))
    lg = -mx.abs(mx.random.normal((B, T, H))) * 0.1
    beta = mx.sigmoid(mx.random.normal((B, T, H)))
    state = mx.random.normal((B, H, D, D))
    mask = mx.arange(T)[None] < mx.array([[T], [150]])
    for m in (None, mask):
        def loss(q, k, v, lg, beta, state, f, m=m):
            y, s = f(q, k, v, lg, beta, state, m)
            return mx.sum(y ** 2) + mx.sum(s)
        def segmented(*b):
            return vq_train.segmented_scan(*b, segment)
        whole = mx.value_and_grad(lambda *a, loss=loss: loss(*a, gdn.gated_delta_chunked),
                                  argnums=(0, 1, 2, 3, 4, 5))(q, k, v, lg, beta, state)
        got = mx.value_and_grad(lambda *a, loss=loss: loss(*a, segmented),
                                argnums=(0, 1, 2, 3, 4, 5))(q, k, v, lg, beta, state)
        y_w, s_w = gdn.gated_delta_chunked(q, k, v, lg, beta, state, m)
        y_s, s_s = vq_train.segmented_scan(q, k, v, lg, beta, state, m, segment)
        assert mx.array_equal(y_s, y_w).item() and mx.array_equal(s_s, s_w).item()
        assert abs(got[0].item() - whole[0].item()) <= 1e-6 * abs(whole[0].item())
        assert all(mx.allclose(a, b, rtol=1e-5, atol=1e-6).item()
                   for a, b in zip(got[1], whole[1], strict=True))


def test_the_training_graph_segments_the_hybrids_scan_only_when_asked(monkeypatch):
    calls = []
    real = vq_train.segmented_scan
    monkeypatch.setattr(vq_train, "segmented_scan",
                        lambda *a: calls.append(a[-1]) or real(*a))
    model = sm.tiny_hybrid_moe_lm()
    x = mx.array(np.arange(160, dtype=np.int32)[None] % sm.DISTILL_VOCAB)
    with vq_train.train_graph(model, scan_chunk=64):
        mx.eval(model(x))
    with vq_train.train_graph(model):
        mx.eval(model(x))
    with vq_train.train_graph(model, scan_chunk=512):       # longer than the row
        mx.eval(model(x))
    assert calls == [64]


def test_chunked_attention_after_a_cached_prefix_is_the_whole_call():
    """Keys longer than the queries (a cached prefix): a causal chunk's
    rows sit after the prefix, as the fused path aligns them."""
    mx.random.seed(5)
    q = mx.random.normal((1, 4, 13, 8))
    k, v = mx.random.normal((1, 2, 30, 8)), mx.random.normal((1, 2, 30, 8))
    chunked = vq_train.chunked_attention(_sdpa, 4)

    def loss(q, k, v, f):
        return mx.sum(f(q, k, v, None, 0.3, "causal") ** 2)
    whole = mx.value_and_grad(lambda *a: loss(*a, _sdpa), argnums=(0, 1, 2))(q, k, v)
    got = mx.value_and_grad(lambda *a: loss(*a, chunked), argnums=(0, 1, 2))(q, k, v)
    assert abs(got[0].item() - whole[0].item()) <= 1e-6 * whole[0].item()
    for a, b in zip(got[1], whole[1], strict=True):
        assert mx.allclose(a, b, rtol=1e-5, atol=1e-6).item()


def test_a_failed_swap_restores_what_train_graph_had_swapped(monkeypatch):
    model = sm.tiny_hybrid_moe_lm()
    spaces = vq_train._attention_namespaces(model)
    before = [g[vq_train.ATTENTION_ENTRY] for g in spaces]
    real = vq_train._graph_swaps

    def half(model, a, s):
        swaps = real(model, a, s)
        return [*swaps, (spaces[0], "no_such_entry", lambda f: f, None)]     # KeyError mid-swap
    monkeypatch.setattr(vq_train, "_graph_swaps", half)
    with pytest.raises(KeyError), vq_train.train_graph(model, attn_chunk=8):
        pass
    assert [g[vq_train.ATTENTION_ENTRY] for g in spaces] == before
    monkeypatch.setattr(vq_train, "_graph_swaps", real)
    with vq_train.train_graph(model):           # not left open
        pass


def test_train_graph_chunks_every_mlp_class_and_leaves_short_rows_whole(monkeypatch):
    model = sm.tiny_hybrid_moe_lm()
    classes = vq_train._mlp_classes(model)
    assert {c.__name__ for c in classes} == {"SparseMoeBlock"}
    before = [c.__call__ for c in classes]
    seen = []
    real = vq_train.bounded_chunks

    def spy(fn, x, summed, chunk, axis):
        seen.append((x.shape[axis], chunk))
        return real(fn, x, summed, chunk, axis)
    monkeypatch.setattr(vq_train, "bounded_chunks", spy)
    x = mx.array(np.arange(20, dtype=np.int32)[None] % sm.DISTILL_VOCAB)
    with vq_train.train_graph(model, checkpoint_layers=False, mlp_chunk=8):
        assert all(c.__call__ is not f for c, f in zip(classes, before, strict=True))
        mx.eval(model(x))
    assert seen == [(20, 8)] * 2              # two layers' MoE, chunked
    with vq_train.train_graph(model, checkpoint_layers=False, mlp_chunk=64):
        mx.eval(model(x))
    assert len(seen) == 2 and [c.__call__ for c in classes] == before
    assert vq_train._mlp_classes(nn.Linear(2, 2)) == []


class _ToyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(4, 6)
        self.down = nn.Linear(6, 4)

    def __call__(self, x):
        return self.down(nn.silu(self.up(x)))


def test_a_chunked_mlp_backward_takes_each_chunks_vjp_into_one_gradient_sum(monkeypatch):
    """One custom function over the row: its vjp recomputes each chunk and
    adds its parameter gradient into a single running sum (never one
    whole-parameter gradient per chunk), equal to the whole call's."""
    mx.random.seed(9)
    m = _ToyMLP()
    x = mx.random.normal((2, 11, 4))
    flat = dict(tree_flatten(m.trainable_parameters()))

    def loss(params, x, call):
        m.update(tree_unflatten(list(params.items())))
        return mx.sum(call(m, x) ** 2)
    whole = mx.value_and_grad(loss, argnums=(0, 1))(flat, x, _ToyMLP.__call__)
    vjps = []
    real = mx.vjp
    monkeypatch.setattr(mx, "vjp", lambda *a: vjps.append(1) or real(*a))
    got = mx.value_and_grad(loss, argnums=(0, 1))(flat, x, vq_train.chunked_mlp(_ToyMLP, 4))
    assert len(vjps) == 3                                   # one per chunk of 11 positions
    assert abs(got[0].item() - whole[0].item()) <= 1e-6 * whole[0].item()
    assert mx.allclose(got[1][1], whole[1][1], atol=1e-6).item()
    assert all(mx.allclose(got[1][0][k], whole[1][0][k], atol=1e-5).item() for k in flat)


def test_a_chunked_mlp_with_nothing_trainable_backpropagates_its_input():
    """A frozen block (a LoRA-attention run's MLP) has x as its lone primal,
    which MLX hands the vjp unwrapped; its input gradient is the whole call's."""
    mx.random.seed(9)
    m = _ToyMLP()
    m.freeze()
    x = mx.random.normal((1, 11, 4))
    whole = mx.grad(lambda x: mx.sum(m(x) ** 2))(x)
    chunked = vq_train.chunked_mlp(_ToyMLP, 4)
    got = mx.grad(lambda x: mx.sum(chunked(m, x) ** 2))(x)
    assert mx.allclose(got, whole, atol=1e-6).item()


def test_an_eager_layer_with_nothing_trainable_backpropagates_its_input():
    """A frozen decoder layer (outside a --latent-layers band) under
    eager_layer: x is its lone vjp primal; its input gradient is the plain call's."""
    class Frozen(_ToyMLP):
        pass
    mx.random.seed(9)
    m = Frozen()
    m.freeze()
    x = mx.random.normal((1, 3, 4))
    whole = mx.grad(lambda x: mx.sum(m(x) ** 2))(x)
    vq_train.eager_layer(Frozen)
    got = mx.grad(lambda x: mx.sum(m(x) ** 2))(x)
    assert mx.allclose(got, whole, atol=1e-6).item()


def test_a_chunk_flag_that_would_do_nothing_is_refused(monkeypatch):
    model = sm.tiny_hybrid_moe_lm()
    monkeypatch.setattr(vq_train, "_recurrence_namespaces", lambda m: [])
    with pytest.raises(vq_train.DistillError, match="--scan-chunk"), \
            vq_train.train_graph(model, scan_chunk=64):
        pass
    with vq_train.train_graph(sm.tiny_lm(), scan_chunk=64):     # no linear attention: fine
        pass
    monkeypatch.setattr(vq_train, "_mlp_classes", lambda m: [])
    with pytest.raises(vq_train.DistillError, match="--mlp-chunk"), \
            vq_train.train_graph(model, mlp_chunk=8):
        pass


def test_the_scan_segment_is_whole_recurrence_chunks():
    from vqlab.runtime import gated_delta_chunked as gdn
    c = gdn.CHUNK
    assert vq_train.scan_segment(1) == c and vq_train.scan_segment(2 * c + 5) == 2 * c


@pytest.mark.parametrize("make", [lambda: sm.tiny_vq_student(sm.tiny_lm())[0],
                                  sm.tiny_hybrid_moe_lm])
def test_the_layerwise_parity_graph_is_the_whole_graphs_logits(make):
    """traced_stage_logits (one layer's training graph at a time) gives the
    logits the whole-model traced forward gave, on the VQ llama and the
    hybrid qwen3_5_moe."""
    from vqlab.fit import pipeline_train
    model = make()
    x = mx.array(np.arange(40, dtype=np.int32)[None] % sm.DISTILL_VOCAB)
    flat = tree_flatten(model.trainable_parameters())
    names = [n for n, _ in flat]

    def whole(v, x):
        if v:
            model.update(tree_unflatten(list(zip(names, v, strict=True))))
        return model(x)
    with vq_train.train_graph(model, checkpoint_layers=False):
        ref = vq_train.traced_forward(whole, [v for _, v in flat], x)
        mx.eval(ref)
        model.update(tree_unflatten(flat))
        got = pipeline_train.traced_stage_logits(model, x)
    assert mx.allclose(got, ref, rtol=1e-5, atol=1e-5).item()


def test_compare_logits_slices_positions_without_changing_the_numbers(monkeypatch):
    from vqlab.core.source import topk_cache
    mx.random.seed(3)
    ref = mx.random.normal((1, 23, 40))
    got = ref + 0.01 * mx.random.normal((1, 23, 40))
    whole = vq_train.compare_logits(ref, got, 8)
    monkeypatch.setattr(topk_cache, "POSITION_SLICE", 5)
    sliced = vq_train.compare_logits(ref, got, 8)
    assert sliced["max_abs_diff"] == whole["max_abs_diff"]
    assert sliced["argmax_agreement"] == whole["argmax_agreement"]
    assert abs(sliced["topk_kl_mnats"] - whole["topk_kl_mnats"]) < 1e-6


def _attention_backward_peak(chunk: int, n: int = 1024) -> int:
    """The peak above what was resident of one backward through
    chunked_attention (0: the whole call) over [1, 4, n, 16] fp32, on the
    CPU (the GPU returns a buffer only when its command buffer completes, so
    arrays this small do not show the bound)."""
    import gc
    with mx.stream(mx.cpu):
        mx.random.seed(0)
        q, k, v = (mx.random.normal((1, 4, n, 16)) for _ in range(3))
        mx.eval(q, k, v)
        f = vq_train.chunked_attention(_sdpa, chunk) if chunk else _sdpa
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        base = mx.get_active_memory()
        mx.eval(mx.grad(lambda q, k, v: mx.sum(f(q, k, v, None, 0.25, "causal")),
                        argnums=(0, 1, 2))(q, k, v))
        return mx.get_peak_memory() - base


def test_chunked_attention_backward_holds_one_chunks_scores():
    """The backward's peak follows the chunk, not the row: per-chunk
    mx.checkpoint let mlx schedule every chunk's recompute at once and held
    every chunk's scores (the GPU measured the peak independent of the
    chunk); bounded_chunks chains them."""
    scores = 4 * 1024 * 1024 * 4                   # one fp32 [H, n, n] copy
    whole = _attention_backward_peak(0)
    small, smaller = _attention_backward_peak(256), _attention_backward_peak(64)
    assert whole > 3 * scores                       # 54.5 MiB measured
    assert small < 0.7 * whole                      # 33.1 at chunk 256
    assert smaller < scores                         # 10.0 at chunk 64


def test_a_chunked_mlp_leaves_the_modules_own_values_after_a_backward():
    """Each chunk's call (forward and every backward vjp) swaps its params
    in and the real ones back, so after a step the module holds its own
    concrete values, not a vjp's tracers."""
    m = _ToyMLP()
    real = dict(tree_flatten(m.parameters()))
    before = {k: mx.array(v) for k, v in real.items()}
    x = mx.random.normal((1, 11, 4))
    g = mx.grad(lambda x: mx.sum(vq_train.chunked_mlp(_ToyMLP, 4)(m, x) ** 2))(x)
    mx.eval(g)
    after = dict(tree_flatten(m.parameters()))
    assert set(after) == set(before)
    assert all(after[k] is real[k] for k in real)         # the module's own arrays
    assert all(mx.array_equal(after[k], v).item() for k, v in before.items())


def test_a_chunked_moe_forward_equals_the_whole_rows_across_the_pair_threshold():
    """The VQ switch graph has no branch on the (token, expert)-pair count:
    a 2304-token row of the tiny VQ MoE (4608 pairs, past the runtime's
    fused-kernel bound of 4096 the training graph never takes) gives the
    same loss chunked as whole on the CPU, so a GPU difference is the
    GPU's kernels, not this graph's arithmetic."""
    from vqlab.core.source import topk_cache
    from vqlab.selftest import stream_check
    teacher = sm.tiny_moe_lm(layers=1)
    student, _ = sm.tiny_vq_moe_student(teacher)
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    tokens = np.random.default_rng(1).integers(0, sm.DISTILL_VOCAB, (1, 2304)).astype(np.int32)
    top = topk_cache.teacher_topk(teacher, tokens, top_k=8, batch_size=1)
    r = stream_check.compare_in_memory(student, (mx.array(tokens), top.indices, top.logprobs,
                                                 None), 2.0, 0, lambda *a: None, mlp_chunk=1024)
    assert r.loss == r.ref_loss
    assert stream_check.rounding_only(r, stream_check.MLP_ROUNDING)


def test_chunked_attention_is_the_whole_calls_forward_bit_for_bit_in_bf16():
    """At the 35B's attention shape (head_dim 256, grouped KV), bf16, 8
    query chunks: every chunk attends over every key (the causal mask
    explicit), so each softmax reduces over the whole call's length and the
    output and dL/dq are the whole call's bit for bit. Cutting a chunk's
    keys at its last row moved every chunk but the last by a bf16 ulp."""
    mx.random.seed(0)
    T, D = 2048, 256
    q = (mx.random.normal((1, 4, T, D)) * 0.5).astype(mx.bfloat16)
    k = (mx.random.normal((1, 2, T, D)) * 0.5).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, T, D)).astype(mx.bfloat16)
    ct = mx.random.normal((1, 4, T, D)).astype(mx.bfloat16)
    chunked = vq_train.chunked_attention(_sdpa, 256)

    def run(f):
        out, g = mx.vjp(lambda q, k, v: f(q, k, v, None, D ** -0.5, "causal"), [q, k, v], [ct])
        mx.eval(out, g)
        return out[0], g
    (wo, wg), (co, cg) = run(_sdpa), run(chunked)
    assert mx.array_equal(co, wo).item() and mx.array_equal(cg[0], wg[0]).item()
    for got, want in zip(cg[1:], wg[1:], strict=True):     # bf16 sums over 8 chunks
        a, b = got.astype(mx.float32), want.astype(mx.float32)
        rel = float(mx.max(mx.abs(a - b)).item()) / float(mx.max(mx.abs(b)).item())
        assert rel <= 2.0 ** -7                             # one bf16 ulp of the largest


def test_the_deterministic_gather_sort_is_mlx_lms_values_in_a_fixed_order():
    """Same inputs and expert ids as mlx-lm's _gather_sort, an expert's rows
    in pair order (a unique sort key, not argsort's ties), and the gradient
    of the gather taken by a reduction over each token's copies."""
    from mlx_lm.models import switch_layers
    mx.random.seed(2)
    x = mx.random.normal((3, 5, 1, 1, 8))
    inds = mx.random.randint(0, 4, (3, 5, 2)).astype(mx.uint32)
    xs, ids, inv = vq_train.deterministic_gather_sort(x, inds)
    rx, rids, rinv = switch_layers._gather_sort(x, inds)
    assert mx.array_equal(ids, rids).item()
    flat = np.array(inds).reshape(-1)
    order = np.array(mx.argsort(inv))
    assert order.tolist() == np.lexsort((np.arange(flat.size), flat)).tolist()
    # the same rows, each expert's in pair order: equal once both are unsorted
    assert mx.array_equal(xs[inv], rx[rinv]).item()
    ct = mx.random.normal(xs.shape)

    def back(f):
        return mx.vjp(lambda x: f(x, inds)[0][inv if f is not switch_layers._gather_sort
                                               else rinv], [x], [ct[inv]])[1][0]
    assert mx.allclose(back(vq_train.deterministic_gather_sort),
                       back(switch_layers._gather_sort), atol=1e-6).item()


def test_train_graph_swaps_the_routed_sort_and_restores_it():
    from mlx_lm.models import switch_layers
    model = sm.tiny_hybrid_moe_lm()
    real = switch_layers._gather_sort
    with vq_train.train_graph(model):
        assert switch_layers._gather_sort is vq_train.deterministic_gather_sort
    assert switch_layers._gather_sort is real


# ------------------------------------------------- skip-zero (row-table) bases
SZ_SKELETON = (frozenset({G.AFFINE}), frozenset({G.LORA_ATTN, G.LORA_LINEAR_ATTN,
                                                 G.LORA_SHARED}))


def _sz_switch(seed=0, n_exp=4, out_d=12, in_d=128, k=64, dim=4, group=64, dead=0.4):
    """(row-table VQSwitchLinear, the same weights expanded): skewed dead
    rows (a share `dead`; 1.0 leaves no live row), expert 1 dead whole,
    unpacked uint8 d4 (a runtime-served geometry)."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, k, (n_exp, out_d, in_d // dim)).astype(np.uint8)
    cb = (rng.standard_normal((k, dim)) * 0.05).astype(np.float16)
    sc = (rng.standard_normal((n_exp, out_d, in_d // group)) * 0.1 + 1).astype(np.float16)
    live = rng.random((n_exp, out_d)) >= dead
    live[1] = False
    codes[~live], sc[~live] = 0, 0
    table = vq_switch.skipzero_row_table(
        mx.array(np.packbits(live, axis=-1, bitorder="little")), n_exp, out_d)
    sz = vq_switch.VQSwitchLinear(mx.array(codes[live]), mx.array(cb), mx.array(sc[live]),
                                  group_size=group, row_table=table)
    return sz, vq_switch.VQSwitchLinear(mx.array(codes), mx.array(cb), mx.array(sc),
                                        group_size=group)


def _sz_inputs():
    """(x, idx, rng) for the row-table module tests."""
    rng = np.random.default_rng(3)
    x = mx.array(rng.standard_normal((6, 1, 1, 128)).astype(np.float16))
    idx = mx.array(np.array([[0, 1]] * 3 + [[2, 3]] * 3, dtype=np.uint32))
    return x, idx, rng


def test_skipzero_train_forward_is_the_expansions():
    """A frozen row-table module in train mode: its forward and dX are the
    expanded module's bit for bit."""
    sz, plain = _sz_switch()
    x, idx, rng = _sz_inputs()
    got = vq_train.switch_graph_call(sz, x, idx)
    assert mx.array_equal(got, vq_train.switch_graph_call(plain, x, idx)).item()
    r = mx.array(rng.standard_normal(got.shape).astype(np.float16))

    def dx(m):
        return mx.grad(lambda v: mx.sum(vq_train.switch_graph_call(m, v, idx) * r))(x)
    assert mx.array_equal(dx(sz), dx(plain)).item()


@pytest.mark.gpu
def test_skipzero_train_forward_is_the_runtimes():
    """The train forward of a row-table module equals the runtime loader's own
    row-table kernels to fp16 rounding (the train graph is the
    decode-then-GEMM arm, not the fused walk, for any VQ module). The kernels
    have no CPU path, so only the served forward runs on the GPU."""
    sz, _ = _sz_switch()
    x, idx, _ = _sz_inputs()
    with mx.stream(mx.gpu):
        served = sz(x, idx)
        mx.eval(served)
    got = vq_train.switch_graph_call(sz, x, idx)
    assert got.shape == served.shape
    err = float(mx.abs(got.astype(mx.float32) - served.astype(mx.float32)).max())
    assert err <= 2e-3 * float(mx.abs(served.astype(mx.float32)).max())


def test_skipzero_without_a_live_row_is_zero():
    """A row-table module whose rows are all dead decodes to zeros (no
    gather from an empty compact tensor), forward and dX."""
    sz, plain = _sz_switch(dead=1.0)
    assert sz.codes.shape[0] == 0
    x = mx.ones((2, 1, 1, 128))
    idx = mx.array(np.array([[0, 2], [1, 3]], dtype=np.uint32))
    got = vq_train.switch_graph_call(sz, x, idx)
    assert not mx.any(got).item() and mx.array_equal(got, vq_train.switch_graph_call(
        plain, x, idx)).item()
    dx = mx.grad(lambda v: mx.sum(vq_train.switch_graph_call(sz, v, idx)))(x)
    assert not mx.any(dx).item()


def _sz_pair(tmp_path, layers=2):
    """(the packed skip-zero base as the runtime loads it, its plain form)."""
    plain, entries = sm.tiny_dead_row_moe(layers=layers)
    base = sm.save_tiny_skipzero_artifact(plain, entries, tmp_path / "sz")
    return sm.load_tiny_skipzero(base, layers=layers), plain


def _skeleton_grads(model, groups, x):
    if groups & vq_train.LORA_GROUPS:
        vq_train.add_lora(model, groups, 4, 8.0, seed=5)
        for _, m in model.named_modules():
            if type(m).__name__ in vq_train.LORA_CLASSES:
                m.lora_b = mx.ones(m.lora_b.shape) * 0.05
    return _lora_grads(model, groups, x)


@pytest.mark.parametrize("groups", SZ_SKELETON, ids=["affine", "lora"])
def test_skipzero_skeleton_gradients_equal_the_plain_expansions(tmp_path, groups):
    """The skeleton of a skip-zero base (qwen3_5_moe-shaped, packed by
    sz-pack, experts frozen) takes the gradients its plain form takes,
    exactly: the backward runs through the experts to the activations and
    gives them none."""
    sz, plain = _sz_pair(tmp_path)
    assert all(m.skipzero for _, m in sz.named_modules()
               if type(m).__name__ == "VQSwitchLinear")
    x = mx.array(np.arange(24, dtype=np.int32)[None] % sm.DISTILL_VOCAB)
    got, want = _skeleton_grads(sz, groups, x), _skeleton_grads(plain, groups, x)
    assert got and set(got) == set(want)
    assert not any("switch_mlp" in k for k in got)
    assert all(mx.array_equal(got[k], want[k]).item() for k in got)
    assert all(float(mx.abs(v).sum()) > 0 for v in got.values())


@pytest.mark.parametrize("spec", ["scales", "codebooks", "vq-offsets",
                                  "codebooks-per-expert"])
def test_skipzero_experts_refuse_every_group_that_trains_them(tmp_path, spec):
    sz, _ = _sz_pair(tmp_path)
    with pytest.raises(vq_train.DistillError, match=rf"--train {spec} would train the "
                                                    r"skip-zero expert stack"):
        vq_train.unfreeze(sz, vq_train.parse_groups(spec))


def test_skipzero_experts_refuse_latents_and_expert_adapters(tmp_path):
    sz, _ = _sz_pair(tmp_path)
    with pytest.raises(vq_train.DistillError, match="--train vq-latent would train"):
        vq_train.init_latents(sz, vq_train.LatentInit.RECON, defer=True)
    with pytest.raises(vq_train.DistillError, match="--train lora-experts would train"):
        vq_train.add_lora(sz, frozenset({G.LORA_EXPERTS, G.LORA_ATTN}), 4, 8.0, seed=0)


# ------------------------------------------------------------ stage-alpha
def _staged(d, mode=None, moved=False):
    m = sm.load_bundled(d)
    return stream_check.with_stage_alpha(m, mode, moved) if mode else m


def _graph_logits(m, states=None):
    ids = mx.array([[1, 2, 3, 4, 5, 6]])
    with vq_train.train_graph(m, checkpoint_layers=False), vq_train.stages_on(m, states):
        return np.array(m(ids).astype(mx.float32))


@pytest.mark.parametrize("mode", vq_train.STAGE_ALPHA_MODES)
def test_stage_alpha_gradients_reach_only_the_factors(staged_artifact, mode):
    m = _staged(staged_artifact, mode)
    paths = vq_train.unfreeze(m, frozenset({G.STAGE_ALPHA}))
    mods = vq_train.staged_modules(m)
    assert paths == sorted(f"{n}.{vq_train.STAGE_ALPHA}" for n, _ in mods) and len(mods) == 6
    shape = (2,) if mode == "scalar" else (2, mods[0][1].num_experts, mods[0][1].output_dims)
    assert all(mod[vq_train.STAGE_ALPHA].shape == shape for _, mod in mods)
    ids = mx.array([[1, 2, 3, 4, 5, 6]])

    def loss(flat):
        m.update(tree_unflatten(list(flat.items())))
        return mx.mean(m(ids).astype(mx.float32) ** 2)
    with vq_train.train_graph(m, checkpoint_layers=False):
        g = mx.grad(loss)(dict(tree_flatten(m.trainable_parameters())))
    assert sorted(g) == paths
    assert all(float(mx.max(mx.abs(v)).item()) > 0 for v in g.values())


def test_untrained_stage_alpha_is_the_staged_model_bit_for_bit(staged_artifact):
    plain = _graph_logits(_staged(staged_artifact))
    for mode in vq_train.STAGE_ALPHA_MODES:
        assert np.array_equal(_graph_logits(_staged(staged_artifact, mode)), plain)


def test_stages_off_is_the_base_and_states_are_nested(staged_artifact, tmp_path):
    base = sm.load_bundled(staged_artifact.parent / "base")
    m = _staged(staged_artifact, "scalar", moved=True)
    assert np.array_equal(_graph_logits(m, 0), _graph_logits(base))
    one, two = _graph_logits(m, 1), _graph_logits(m, 2)
    assert not np.array_equal(one, _graph_logits(m, 0)) and not np.array_equal(one, two)
    assert np.array_equal(two, _graph_logits(m))
    # the state is the block's only: closed, every stage serves again
    assert all(mod._stages_on is None for _, mod in vq_train.staged_modules(m))


@pytest.mark.parametrize("groups", ["vq-offsets", "codebooks-per-expert", "lora-experts"])
def test_probe_and_expert_lora_groups_refuse_a_staged_stack(staged_artifact, groups):
    """A probe exports materialized and lora-experts exports merged: neither
    has a form for refinement stages, so both refuse a staged stack."""
    m = sm.load_bundled(staged_artifact)
    g = vq_train.parse_groups(groups)
    with pytest.raises(vq_train.DistillError, match="staged expert stack"):
        if groups == "lora-experts":
            vq_train.add_lora(m, g, 2, 4.0, seed=1)
        else:
            vq_train.unfreeze(m, g)


@pytest.mark.parametrize("groups", ["codebooks,scales"])
def test_vq_groups_train_a_staged_module_as_its_switch(staged_artifact, groups):
    """A staged expert stack is a VQSwitchLinear with stages: the VQ groups
    unfreeze its base tensors as they would the plain switch's, and its spec
    is a switch's (group from its scales' width)."""
    m = sm.load_bundled(staged_artifact)
    paths = vq_train.unfreeze(m, vq_train.parse_groups(groups))
    mods = vq_train.staged_modules(m)
    want = {"codebooks": "codebook", "scales": "vq_scales", "vq-offsets": vq_train.OFFSETS,
            "codebooks-per-expert": vq_train.EXPERT_CODEBOOKS}
    for name, mod in mods:
        assert vq_train.is_switch(mod)
        assert {f"{name}.{want[g]}" for g in groups.split(",")} <= set(paths)
        assert vq_train.module_spec(mod).group_size == mod.input_dims // mod.vq_scales.shape[-1]
        assert vq_train.linear_dims(mod)[0] == mod.num_experts
    assert not any(".stage" in p for p in paths)


def test_unfreeze_logs_vq_modules_a_vq_group_leaves_untouched(staged_artifact, caplog):
    m = sm.load_bundled(staged_artifact)
    vq_train.init_stage_alphas(m, "scalar")
    with caplog.at_level("WARNING", logger=vq_train.__name__):
        vq_train.unfreeze(m, frozenset({G.STAGE_ALPHA}))
    assert not caplog.records                   # stage-alpha is no VQ tensor group
    with caplog.at_level("WARNING", logger=vq_train.__name__), \
            pytest.raises(vq_train.DistillError):
        vq_train.unfreeze(m, frozenset({G.VQ_LATENT}))
    assert "trains nothing in 6 of 6 VQ modules" in caplog.text


def test_stage_dropout_states_are_nested_seeded_and_reproducible():
    mods = [(f"layers.{i}.mlp.switch_mlp.{p}", 4) for i in range(8) for p in sm.PROJS]
    draw = vq_train.stage_dropout_states
    a = draw(mods, 0.3, 1234, 7)
    assert a == draw(mods, 0.3, 1234, 7)                     # reproducible
    assert a == draw(list(reversed(mods)), 0.3, 1234, 7)     # per module, not by order
    assert a != draw(mods, 0.3, 1234, 8) and a != draw(mods, 0.3, 1235, 7)
    assert draw(mods, 0.0, 1, 1) == {p: 4 for p, _ in mods}
    steps = [draw(mods, 0.3, 1234, s) for s in range(200)]
    on = np.array([[s[p] for p, _ in mods] for s in steps])
    assert on.min() == 0 and on.max() == 4
    # nested: P(serve >= k) = (1 - p)^k
    for k in range(1, 5):
        assert abs((on >= k).mean() - 0.7 ** k) < 0.03


def test_stage_alpha_refuses_a_model_without_stages():
    model, _ = sm.tiny_distill_batch(rows=1, seq=8, n_micro=1)
    with pytest.raises(vq_train.DistillError, match="no refinement stages"):
        vq_train.init_stage_alphas(model, "scalar")
    with pytest.raises(vq_train.DistillError, match="--stage-alpha"):
        vq_train.init_stage_alpha(model, "per-expert")


def test_vqspec_from_entry():
    e = {"in": "16", "out": 8, "dim": 4, "group": 64, "k": 256}
    assert vq_train.VQSpec.from_entry(e) == vq_train.VQSpec(16, 8, 4, 64, 0)
    assert vq_train.VQSpec.from_entry({**e, "pack_bits": 8}).pack_bits == 8


SWITCH = "language_model.model.layers.0.mlp.switch_mlp.up_proj"
DENSE_NAME = "language_model.model.layers.0.mlp.up_proj"


def test_teacher_tensor_dense_and_ambiguous(tmp_path):
    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    one = {f"{DENSE_NAME}.weight": w}
    _save(tmp_path, one)
    key, got = vq_train.teacher_tensor(tmp_path, dict.fromkeys(one, "a.safetensors"),
                                       DENSE_NAME, False)
    assert key == f"{DENSE_NAME}.weight" and np.array_equal(np.array(got), w)
    both = {**one, "model.language_model.layers.0.mlp.up_proj.weight": w}
    with pytest.raises(vq_train.DistillError, match="ambiguous"):
        vq_train.teacher_key(DENSE_NAME, both)


def _save(d, tensors, name="a.safetensors"):
    mx.save_safetensors(str(d / name), {k: mx.array(v) for k, v in tensors.items()})


def test_teacher_tensor_switch_reads_the_stack_through_teacher_experts(tmp_path):
    """switch=True on `<m>.weight` (an MLX-format stack) reads what
    switch=False reads for the same key: one layout, both ways."""
    w = np.random.default_rng(0).standard_normal((3, 2, 4)).astype(np.float32)
    _save(tmp_path, {f"{SWITCH}.weight": w})
    idx = {f"{SWITCH}.weight": "a.safetensors"}
    for switch in (True, False):
        key, got = vq_train.teacher_tensor(tmp_path, idx, SWITCH, switch)
        assert key == f"{SWITCH}.weight"
        np.testing.assert_array_equal(np.array(got), w)


def test_teacher_tensor_unfused_stack_by_absolute_paths(tmp_path):
    """An unfused per-expert layout (glm5_next's) through an index of
    absolute paths; a gap in the experts is a DistillError, not a KeyError."""
    w = np.random.default_rng(1).standard_normal((3, 2, 4)).astype(np.float32)
    keys = [f"model.language_model.layers.0.mlp.experts.{e}.up_proj.weight" for e in range(3)]
    downs = [k.replace("up_proj", "down_proj") for k in keys]
    _save(tmp_path, {**dict(zip(keys, w, strict=True)),
                     **{k: np.zeros((4, 2), np.float32) for k in downs}})
    path = str(tmp_path / "a.safetensors")
    idx = dict.fromkeys(keys + downs, path)
    _, got = vq_train.teacher_tensor("/nonexistent-root", idx, SWITCH, True)
    np.testing.assert_array_equal(np.array(got), w)
    gapped = {k: v for k, v in idx.items() if ".experts.1." not in k}
    with pytest.raises(vq_train.DistillError, match="do not read"):
        vq_train.teacher_tensor("/nonexistent-root", gapped, SWITCH, True)


# ------------------------------------- the temporary index stop (qwen4_exp)
def test_index_stopped_mx_stops_only_the_index_ops():
    stopped = vq_train.IndexStoppedMx()
    assert stopped.add is mx.add and stopped.float32 is mx.float32
    x = mx.array(np.random.default_rng(0).standard_normal((3, 8)).astype(np.float32))
    assert mx.array_equal(stopped.argpartition(x, 4, axis=-1),
                          mx.argpartition(x, 4, axis=-1))

    def top(x):
        kept = stopped.argpartition(-x, 2, axis=-1)[:, :2]
        return mx.take_along_axis(x, kept, -1).sum()
    assert mx.grad(top)(x).sum().item() == 6.0       # one per kept entry, three rows


def test_train_graph_swaps_the_arch_mx_and_restores_it():
    model = sm.tiny_hybrid_moe_lm()
    g = type(model).__call__.__globals__
    with vq_train.train_graph(model):
        assert isinstance(g["mx"], vq_train.IndexStoppedMx)
    assert g["mx"] is mx


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="knurlogic's qwen4_exp takes its MoE routing and QSA block "
                   "top-k without stop_gradient; when this passes, drop IndexStoppedMx")
def test_qwen4_exp_still_needs_the_index_stop():
    from tiny_models import tiny_qwen4_factory
    _, build, _ = tiny_qwen4_factory()
    model = build()
    ids = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])

    def loss(params):
        model.update(params)
        return model(ids).astype(mx.float32).sum()
    mx.eval(mx.grad(loss)(model.trainable_parameters()))


# ------------------------------------------ which kernel values the scan
_CALLER_SRC = """
import mlx.core as mx
from mlx import nn

def gated_delta_kernel(*a):
    raise AssertionError("never called here")

def compute_g_safe(A_log, a, dt_bias, lower_bound):
    return a


def gated_delta_update(q):
    from mlx_lm.models.gated_delta import gated_delta_ops
    return gated_delta_ops

class Caller(nn.Module):
    def __call__(self, x):
        return gated_delta_update(x)
"""


def _vendored_caller():
    """A model whose arch module vendors its own Metal scan and calls
    mlx-lm's gated_delta inside its body, as glm5_next does knurlogic's
    engine (`recurrence(..., metal=gated_delta_kernel)`)."""
    import types
    mod = types.ModuleType("fake_vendor.glm5_next")
    exec(_CALLER_SRC, vars(mod))
    return mod, mod.Caller()


def test_the_scan_is_valued_by_the_callers_own_kernel_where_it_vendors_one():
    mod, model = _vendored_caller()
    (ns, kernel), = vq_train._recurrence_namespaces(model)
    assert ns is vars(mlx_gd) and kernel is mod.gated_delta_kernel
    plain = vq_train._recurrence_namespaces(_Wrap(_mlx_lm_linear_attention()))
    assert all(k is ns.get(vq_train.RECURRENCE_KERNEL) for ns, k in plain)
    assert any(ns is vars(mlx_gd) for ns, _ in plain)


@pytest.mark.parametrize("metal", [True, False])
def test_graph_swaps_hand_the_scan_its_kernel_only_on_metal(monkeypatch, metal):
    seen = []
    monkeypatch.setattr(vq_train, "_metal_gpu", lambda: metal)
    monkeypatch.setattr(vq_train, "chunked_scan", lambda f, seg, k: seen.append(k))
    for g, name, wrap, _ in vq_train._graph_swaps(_Wrap(_mlx_lm_linear_attention()), 0):
        if name in vq_train.RECURRENCE_OPS:
            wrap(g[name])
    want = mlx_gd.gated_delta_kernel if metal else None
    assert seen and all(k is want for k in seen)


def test_graph_swaps_value_every_decay_gate_off_the_tracer():
    _, model = _vendored_caller()
    names = {n for g, n, _, _ in vq_train._graph_swaps(model, 0) if g is vars(mlx_gd)}
    assert {"compute_g"} <= names
    vendored = {n for g, n, _, _ in vq_train._graph_swaps(model, 0)
                if g.get("__name__") == "fake_vendor.glm5_next"}
    assert vendored == {"compute_g_safe"}   # glm5's gate; no index op, so no mx swap


def test_kernel_valued_binds_a_non_array_argument():
    """glm5's compute_g_safe(A_log, a, dt_bias, lower_bound) takes a float
    bound: only the arrays are primals, value and gradient as unwrapped."""
    from test_glm5_next_parity import L  # noqa: F401  (installs the arch)
    gd = importlib.import_module("mlx_lm.models.glm5_next._mlx_vlm.models.gated_delta")
    rng = np.random.default_rng(4)
    A, a, dt = (mx.array(rng.standard_normal(s).astype(np.float32)) for s in ((4,), (2, 3, 4),
                                                                              (4,)))
    wrapped = vq_train.kernel_valued(gd.compute_g_safe, gd.compute_g_safe)
    assert mx.array_equal(wrapped(A, a, dt, -5.0), gd.compute_g_safe(A, a, dt, -5.0))

    def grads(fn):
        return mx.grad(lambda A, a, dt: fn(A, a, dt, -5.0).sum(), argnums=(0, 1, 2))(A, a, dt)
    for got, want in zip(grads(wrapped), grads(gd.compute_g_safe), strict=True):
        assert mx.allclose(got, want, rtol=1e-5, atol=1e-7)


def test_a_tiny_glm5_next_runs_forward_under_train_graph():
    from test_glm5_next_parity import _model
    with mx.stream(mx.cpu):
        lm, _ = _model()
        ids = mx.array([[1, 2, 3, 4, 5, 6]])
        want = lm(ids).logits
        with vq_train.train_graph(lm, checkpoint_layers=False):
            got = lm(ids).logits
        assert got.shape == want.shape and mx.allclose(got, want, rtol=1e-4, atol=1e-4).item()


def test_index_stopped_mx_goes_only_where_code_reads_an_index_op():
    import types
    mod = types.ModuleType("fake_vendor.no_index")
    exec("import mlx.core as mx\nfrom mlx import nn\n"
         "class Plain(nn.Module):\n    def __call__(self, x):\n        return mx.exp(x)\n",
         vars(mod))
    assert not vq_train._names_index_ops(vars(mod))
    assert any(vq_train._names_index_ops(g) for g in vq_train.class_globals(
        vq_train.model_classes(sm.tiny_hybrid_moe_lm())))    # its router's argpartition
    assert not any(n == "mx" for _, n, _, _ in vq_train._graph_swaps(mod.Plain(), 0))


def test_two_models_of_one_arch_share_the_swaps_and_the_last_restores():
    from mlx_lm.models import switch_layers
    a, b = sm.tiny_hybrid_moe_lm(), sm.tiny_hybrid_moe_lm(seed=1)
    sort, cls = switch_layers._gather_sort, vq_train._layer_classes(a)[0]
    call = cls.__dict__.get("__call__")
    with vq_train.train_graph(a):
        inside = cls.__dict__["__call__"]
        with vq_train.train_graph(b):
            assert cls.__dict__["__call__"] is inside
        assert cls.__dict__["__call__"] is inside      # b's close kept a's swaps
        assert switch_layers._gather_sort is vq_train.deterministic_gather_sort
        with (pytest.raises(vq_train.DistillError, match="other chunking"),
              vq_train.train_graph(b, attn_chunk=4)):
            pass
        assert switch_layers._gather_sort is vq_train.deterministic_gather_sort
    assert switch_layers._gather_sort is sort and cls.__dict__.get("__call__") is call
    assert not vq_train._HELD


_KERNEL_CALLER_SRC = """
from mlx_lm.models.gated_delta import gated_delta_ops

def gated_delta_kernel(q, k, v, g, beta, state, mask=None):
    y, s = gated_delta_ops(q, k, v, g, beta, state, mask)
    return y + 1.0, s

def gated_delta_update(q, k, v, g, beta, state):
    return gated_delta_kernel(q, k, v, g, beta, state)
"""


def test_a_caller_that_runs_its_kernel_in_training_differentiates_on_metal(monkeypatch):
    """glm5_next's gated_delta_update calls its kernel whatever the mode; on a
    Metal GPU the graph swaps that kernel for one valued by it whose gradient
    is the chunked recurrence's (CPU-simulated: the kernel is ops + 1)."""
    import types
    mod = types.ModuleType("fake_vendor.kernel_caller")
    exec(_KERNEL_CALLER_SRC, vars(mod))
    model = _Wrap(_mlx_lm_linear_attention())
    monkeypatch.setattr(vq_train, "_recurrence_scope",
                        lambda _m: {id(vars(mod)): (vars(mod), mod.gated_delta_kernel)})
    for metal in (False, True):
        monkeypatch.setattr(vq_train, "_metal_gpu", lambda m=metal: m)
        swaps = [(g, w) for g, n, w, _ in vq_train._graph_swaps(model, 0)
                 if n == vq_train.RECURRENCE_KERNEL]
        assert len(swaps) == metal
    (_, wrap), = swaps
    kern = wrap(mod.gated_delta_kernel)
    x = _inputs(70, vector=False, dk=vq_train.KERNEL_LANES)
    assert mx.array_equal(kern(*x.values())[0], mod.gated_delta_kernel(*x.values())[0])

    def grads(scan):
        return mx.grad(lambda *a: sum(o.sum() for o in scan(*a)), argnums=tuple(range(6)))(
            *x.values())
    for w, gr in zip(grads(vq_train.chunked_scan(mlx_gd.gated_delta_ops)), grads(kern),
                     strict=True):
        assert mx.allclose(gr, w, rtol=1e-5, atol=1e-6)


def test_a_numpy_index_op_does_not_take_the_mx_swap():
    import types
    mod = types.ModuleType("fake_vendor.np_sort")
    exec("import mlx.core as mx\nimport numpy as np\nfrom mlx import nn\n"
         "class Sorts(nn.Module):\n    def __call__(self, x):\n"
         "        return mx.array(np.argsort(np.array(x)))\n", vars(mod))
    assert not vq_train._names_index_ops(vars(mod))
    exec("def top(x):\n    return mx.argpartition(x, 1)\n", vars(mod))
    assert vq_train._names_index_ops(vars(mod))


def test_hold_refuses_a_double_swap_and_another_kernel_on_a_shared_name():
    ns = {"f": "orig"}
    key = vq_train._hold(ns, "f", lambda _f: "wrapped", ((), "kernel-a"), opener=1)
    with pytest.raises(vq_train.DistillError, match="twice in one open"):
        vq_train._hold(ns, "f", lambda _f: "again", ((), "kernel-a"), opener=1)
    with pytest.raises(vq_train.DistillError, match="another kernel"):
        vq_train._hold(ns, "f", lambda _f: "other", ((), "kernel-b"), opener=2)
    assert vq_train._hold(ns, "f", lambda _f: "joined", ((), "kernel-a"), opener=2) == key
    vq_train._release(key, 1)
    assert ns["f"] == "wrapped"
    vq_train._release(key, 2)
    assert ns["f"] == "orig" and key not in vq_train._HELD


def test_the_layer_cut_keeps_the_eager_cuts_values_and_gradients(monkeypatch):
    """A one-layer transform's dense call (`layer_dense_graph_call`, no
    eager cut) computes the eager call's forward and gradients: dX and the
    scales bitwise, the codebook to its scatter-add's summation order."""
    monkeypatch.setattr(vq_train, "TILE_ELEMS", 3 * 128)
    m = _vq_module(False, True)
    m.codebook = m.codebook.astype(mx.float32)
    rng = np.random.default_rng(5)
    x = mx.array(rng.standard_normal((5, 128)).astype(np.float32))
    r = mx.array(rng.standard_normal((5, 8)).astype(np.float32))
    eager = _graph_grads(m, vq_train.dense_graph_call, (x,), r, plain=False)
    lazy = _graph_grads(m, vq_train.layer_dense_graph_call, (x,), r, plain=False)
    assert mx.array_equal(eager[0], lazy[0])
    (gx, gcb, gs), (lx, lcb, ls) = eager[1], lazy[1]
    assert np.array_equal(gx, lx) and np.array_equal(gs, ls)
    assert np.abs(gcb - lcb).max() <= 1e-5 * np.abs(gcb).max()


def test_train_graph_refuses_two_models_sharing_swaps_under_other_layer_cuts():
    """`layer_vjp` is part of the swap config: a second model of the arch
    opened under the other setting would be served the first's calls."""
    a, b = sm.tiny_hybrid_moe_lm(), sm.tiny_hybrid_moe_lm()
    with vq_train.train_graph(a, checkpoint_layers=False):
        refused = vq_train.train_graph(b, checkpoint_layers=False, layer_vjp=True)
        with pytest.raises(vq_train.DistillError, match="another model sharing"), refused:
            pass
        with vq_train.train_graph(b, checkpoint_layers=False):
            pass
    assert vq_train.layer_graph_calls(False) is vq_train.GRAPH_CALLS
    assert vq_train.layer_graph_calls(True)["VQLinear"] is vq_train.layer_dense_graph_call


def test_untraced_runs_on_another_thread_outside_the_transform():
    """`untraced` computes fn where no gradient transform is open (another
    thread; mlx's tracing state is per thread) and returns its value bit for
    bit, non-array arguments passed as given. On the CPU test device the
    fused-kernel threshold mx.fast sdpa has on the GPU is not reachable, so
    this pins the mechanics; the real-artifact parity pins the kernel."""
    seen = []

    def fn(a, label):
        seen.append((threading.current_thread() is threading.main_thread(), label))
        return a * 2
    a = mx.arange(6, dtype=mx.bfloat16).reshape(2, 3)
    got = mx.value_and_grad(lambda a: mx.sum(vq_train.kernel_valued(
        vq_train.untraced(fn), lambda a, _l: a * 2)(a, "x")))(a)
    assert seen == [(False, "x")]
    assert got[0].item() == 30.0 and mx.array_equal(got[1], mx.full((2, 3), 2.0))
    assert vq_train.untraced(fn)(a, "y").dtype == mx.bfloat16


@pytest.mark.parametrize("chunk", [0, 8])
def test_runtime_attention_takes_the_untraced_value_and_the_fallbacks_gradient(chunk):
    """The forward value is the whole call made outside any transform, bit
    for bit, under value_and_grad too; the gradient is the traced call's
    (the chunked one's with `chunk`)."""
    mx.random.seed(6)
    q = mx.random.normal((1, 4, 21, 8)).astype(mx.bfloat16)
    k, v = (mx.random.normal((1, 2, 21, 8)).astype(mx.bfloat16) for _ in range(2))
    f = vq_train.runtime_attention(_sdpa, chunk)
    grad = vq_train.chunked_attention(_sdpa, chunk) if chunk else _sdpa
    want = _sdpa(q, k, v, None, 0.3, "causal")
    seen = []

    def loss(fn, q, k, v):
        out = fn(q, k, v, None, 0.3, "causal")
        seen.append(out)
        return mx.sum(out.astype(mx.float32) ** 2)
    _, got = mx.value_and_grad(lambda *a: loss(f, *a), argnums=(0, 1, 2))(q, k, v)
    assert mx.array_equal(seen[-1], want)
    assert mx.array_equal(f(q, k, v, None, 0.3, "causal"), want)
    _, ref = mx.value_and_grad(lambda *a: loss(grad, *a), argnums=(0, 1, 2))(q, k, v)
    for a, b in zip(got, ref, strict=True):
        assert mx.array_equal(a, b)


def test_runtime_attention_leaves_sinks_and_quantized_caches_to_the_differentiable_call():
    calls = []

    def sdpa(*a, **k):
        calls.append(k)
        return mx.zeros((1, 1, 4, 2))
    f = vq_train.runtime_attention(sdpa)
    q = mx.zeros((1, 1, 4, 2))

    class Quant:
        bits = 8
    f(q, q, q, None, scale=1.0, mask=None, sinks=mx.zeros(1))
    f(q, q, q, Quant(), scale=1.0, mask=None)
    assert [c["sinks"] is not None for c in calls] == [True, False]
