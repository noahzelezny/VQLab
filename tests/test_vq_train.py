"""fit/vq_train.py: trainable groups, the differentiable decode graph and
the fused-kernel guard (the checks themselves are the selftest's)."""
import mlx.core as mx
import pytest
from mlx import nn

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
