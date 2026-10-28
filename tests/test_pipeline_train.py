"""fit/pipeline_train.py: stage ownership, the memory cut, that chained
stages (forward and vjp) equal the whole model on a tiny VQ llama and on the
hybrid qwen3_5_moe at every cut, what a pipelined run refuses, and the
two-rank step and training run themselves under mlx.launch
(selftest/pipeline_check.py)."""
import dataclasses
import os
import shutil
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from vqlab.fit import distill_train, vq_train
from vqlab.fit import pipeline_train as P
from vqlab.selftest import synthetic_model as sm

pytestmark = pytest.mark.usefixtures("cpu")


def test_stages_and_ownership():
    a, b = P.stages([20], 40)
    assert (a.lo, a.hi, b.lo, b.hi) == (0, 20, 20, 40) and a.first and b.last
    assert a.owns("model.embed_tokens.weight")
    assert not b.owns("model.embed_tokens.weight")
    assert b.owns("lm_head.weight") and b.owns("model.norm.weight")
    assert a.owns("model.layers.19.mlp.codebook")
    assert b.owns("model.layers.20.mlp.codebook")
    assert b.owns("vision_tower.layers.3.weight")       # another tower's layers
    c, _ = P.stages([1], 2, "language_model.model")
    assert c.owns("language_model.model.layers.0.x") and not c.owns("model.layers.0.x")
    with pytest.raises(ValueError):
        P.stages([0], 40)


def test_choose_cut_balances_by_budget():
    assert P.choose_cut([1.0] * 40, 0.0, (10.0, 30.0)) == 10
    assert P.choose_cut([1.0] * 40, 0.0, (100.0, 100.0)) == 20
    with pytest.raises(ValueError):
        P.choose_cut([1.0] * 40, 0.0, (5.0, 5.0))


def test_embedding_shapes_the_hidden_state():
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    x = mx.zeros((2, 5), mx.int32)
    h = P.embedding(student)(x)
    assert h.shape == (2, 5, student.args.hidden_size) and h.dtype == mx.float32


def test_chained_stages_equal_whole_model_forward_and_grad():
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    plan = P.stages([1], 2, vq_train.decoder_path(student))
    x = mx.array(np.random.default_rng(0).integers(0, sm.DISTILL_VOCAB, (2, 16)),
                 mx.int32)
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


@pytest.mark.parametrize("cut", [1, 2, 3])
def test_hybrid_stages_equal_the_whole_model_at_every_cut(cut):
    """qwen3_5 picks its masks by absolute layer index (fa_idx / ssm_idx):
    a stage starting on either attention kind still gives the whole
    model's logits, plainly and in the training graph."""
    model = sm.tiny_hybrid_moe_lm(layers=4)
    plan = P.stages([cut], 4, vq_train.decoder_path(model))
    x = mx.array(np.random.default_rng(0).integers(0, sm.DISTILL_VOCAB, (2, 16)), mx.int32)
    assert P.stage_parity(model, plan, x) == 0.0
    with vq_train.train_graph(model, checkpoint_layers=False):
        assert P.stage_parity(model, plan, x) == 0.0


@pytest.mark.parametrize("change", [{"anchor": 0.1}, {"stream": "resident"},
                                    {"mlp_chunk": 8}, {"pipeline_cut": 0},
                                    {"groups": frozenset({vq_train.Group.VQ_LATENT})}])
def test_a_pipelined_run_refuses_what_the_step_cannot_split(change):
    cfg = dataclasses.replace(
        distill_train.TrainConfig(groups=vq_train.DEFAULT_GROUPS, pipeline_cut=1), **change)
    with pytest.raises(vq_train.DistillError, match="pipelined run cannot take"):
        P.check_pipelined(cfg)


def test_stage_dir_names_the_stage_and_export_finds_it(tmp_path):
    a, b = P.stages([20], 40)
    assert P.stage_dir(tmp_path, b) == tmp_path / distill_train.STAGES_DIR / "20-40"
    for st in (a, b):
        P.stage_dir(tmp_path, st).mkdir(parents=True)
    assert distill_train.stage_runs(tmp_path) == [P.stage_dir(tmp_path, a),
                                                  P.stage_dir(tmp_path, b)]


@pytest.mark.parametrize("arm", [[], ["--lora"], ["--hybrid"], ["--hybrid", "--cut", "2"],
                                 ["--lora", "--loss-chunk", "8"],
                                 ["--hybrid", "--loss-chunk", "8", "--cut", "3"],
                                 ["--loop"], ["--loop", "--hybrid"]])
def test_two_rank_pipeline_step_under_mlx_launch(arm):
    """The whole check, two processes on the CPU: bit-exact or it exits 1;
    VQ groups, LoRA adapters, the hybrid MoE at a cut on either attention
    kind, the head over position chunks, and a whole resumed training run
    over length buckets."""
    launch = Path(sys.executable).with_name("mlx.launch")
    if not launch.exists() and not shutil.which("mlx.launch"):
        pytest.skip("mlx.launch is not installed beside this interpreter")
    proc = subprocess.run(
        [str(launch if launch.exists() else "mlx.launch"), "-n", "2", "--",
         sys.executable, "-m", "vqlab.selftest.pipeline_check", *arm],
        capture_output=True, text=True, timeout=300, check=False,
        # this tree's vqlab, not whichever one the interpreter has installed
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    exact = "equal to the in-memory run" if "--loop" in arm else "max rel grad err 0.00e+00"
    assert proc.stdout.count(exact) == 2, proc.stdout
