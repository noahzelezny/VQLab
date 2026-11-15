"""fit.geo_build's teacher read and expert-identity check (CPU only, hermetic).

A per-expert-key family (glm5_next: one 2-D tensor per expert) must come back
as the whole [E, OUT, IN] stack, not expert 0 wrapped to [1, OUT, IN]; and a
fit whose (experts, out) disagrees with the shipped module is refused.
"""
from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from vqlab.family.registry import FAMILY  # noqa: E402
from vqlab.fit.geo_build import experts_out_mismatch, teacher_weight  # noqa: E402

E, OUT, IN = 4, 8, 16
SHARD = "model-00001-of-00001.safetensors"


def _per_expert_teacher(tmp_path, prefix=None):
    """A tiny glm5_next teacher on layer 3; returns (index, gate_proj stack)."""
    fam = FAMILY["glm5_next"]
    tensors, ref = {}, {}
    with mx.stream(mx.cpu):
        mx.random.seed(7)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            key_t, _ = fam["proj"][proj]
            ts = [mx.random.normal((OUT, IN)).astype(mx.bfloat16) for _ in range(E)]
            ref[proj] = mx.stack(ts).astype(mx.float32)
            for e, t in enumerate(ts):
                k = fam["src_key"].format(li=3, key=key_t, e=e)
                tensors[k.replace(*prefix) if prefix else k] = t
        mx.save_safetensors(str(tmp_path / SHARD), tensors)
    return dict.fromkeys(tensors, SHARD), ref


def test_teacher_weight_reads_every_expert(tmp_path):
    index, ref = _per_expert_teacher(tmp_path)
    W = teacher_weight(str(tmp_path), index, "glm5_next",
                       "language_model.model.layers.3.mlp.switch_mlp.gate_proj")
    assert W.shape == (E, OUT, IN) and W.dtype == mx.float32
    assert bool(mx.all(ref["gate_proj"] == W))


def test_teacher_weight_prefix_alias(tmp_path):
    index, ref = _per_expert_teacher(
        tmp_path, prefix=("model.language_model.", "model.model."))
    W = teacher_weight(str(tmp_path), index, "glm5_next",
                       "language_model.model.layers.3.mlp.switch_mlp.down_proj")
    assert W.shape == (E, OUT, IN)
    assert bool(mx.all(ref["down_proj"] == W))


def test_fresh_fit_with_wrong_expert_count_is_refused():
    n = "language_model.model.layers.3.mlp.switch_mlp.gate_proj"
    a_index = {n + ".codes": ("shard", {"shape": [288, OUT, 4]})}
    assert "(1, 8) != shipped (288, 8)" in experts_out_mismatch(n, a_index, (1, OUT, 4))
    assert experts_out_mismatch(n, a_index, (288, OUT, 4)) is None
    # restore case: a module shipped affine is identified by its weight
    affine = {n + ".weight": ("shard", {"shape": [288, OUT, 2]})}
    assert experts_out_mismatch(n, affine, (288, OUT, 4)) is None
    assert experts_out_mismatch(n, {}, (288, OUT, 4))
