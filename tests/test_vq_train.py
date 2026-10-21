"""fit/vq_train.py: trainable groups, the differentiable decode graph,
the fused-kernel guard (the checks themselves are the selftest's) and the
chunked gated-delta scan training routes linear attention through."""
import importlib

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models import gated_delta as mlx_gd
from mlx_lm.models import qwen3_5

from vqlab.fit import vq_train
from vqlab.selftest import distill_checks
from vqlab.selftest import synthetic_model as sm

G = vq_train.Group


@pytest.fixture(autouse=True)
def _cpu():
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


@pytest.mark.parametrize("spec, want", [
    ("codebooks,scales", {G.CODEBOOKS, G.SCALES}),
    ("+affine", {G.CODEBOOKS, G.SCALES, G.AFFINE}),
    ("+affine,+norms", set(G)),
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


def _flat(tree):
    from mlx.utils import tree_flatten
    return tree_flatten(tree)


def test_decode_gradient_closed_form():
    distill_checks.check_decode_gradient()


def test_switch_graph_routing_and_zero_grad():
    distill_checks.check_switch_routing()


def test_fused_entries_refused_and_restored():
    distill_checks.check_fused_guard()


def test_parity_is_exact_on_the_decode_arm():
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    tokens = mx.zeros((1, 128), dtype=mx.int32)
    rep = vq_train.parity(student, tokens)
    assert rep["max_abs_diff"] == 0.0 and rep["argmax_agreement"] == 1.0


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
