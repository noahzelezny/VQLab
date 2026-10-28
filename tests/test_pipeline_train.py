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
from mlx.utils import tree_flatten

from vqlab.core.box import memory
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
    assert P.choose_cuts([1.0] * 40, 0.0, (10.0, 30.0)) == [10]
    assert P.choose_cuts([1.0] * 40, 0.0, (100.0, 100.0)) == [20]
    assert P.choose_cuts([1.0] * 40, 10.0, (100.0, 100.0)) == [25]     # the head is last's
    assert P.choose_cuts([1.0] * 30, 0.0, (10.0, 10.0, 10.0)) == [10, 20]
    assert P.choose_cuts([1.0] * 4, 0.0, (100.0, 1.0, 100.0)) == [2, 3]  # never empty
    with pytest.raises(ValueError):
        P.choose_cuts([1.0] * 40, 0.0, (5.0, 5.0))
    with pytest.raises(ValueError):
        P.choose_cuts([1.0] * 2, 0.0, (5.0, 5.0, 5.0))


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
                                    {"mlp_chunk": 8}, {"pipeline_cuts": ()},
                                    {"groups": frozenset({vq_train.Group.VQ_LATENT})}])
def test_a_pipelined_run_refuses_what_the_step_cannot_split(change):
    cfg = dataclasses.replace(
        distill_train.TrainConfig(groups=vq_train.DEFAULT_GROUPS, pipeline_cuts=(1,)), **change)
    with pytest.raises(vq_train.DistillError, match="pipelined run cannot take"):
        P.check_pipelined(cfg)


def test_stage_dir_names_the_stage_and_export_finds_it(tmp_path):
    a, b = P.stages([20], 40)
    assert P.stage_dir(tmp_path, b) == tmp_path / distill_train.STAGES_DIR / "20-40"
    for st in (a, b):
        P.stage_dir(tmp_path, st).mkdir(parents=True)
    assert distill_train.stage_runs(tmp_path) == [P.stage_dir(tmp_path, a),
                                                  P.stage_dir(tmp_path, b)]


def launch_argv(ranks: int, module: str, *args: str) -> list[str] | None:
    """`mlx.launch -n RANKS -- python -m MODULE ARGS` with this interpreter,
    or None when mlx.launch is not installed beside it."""
    launch = Path(sys.executable).with_name("mlx.launch")
    if not launch.exists() and not shutil.which("mlx.launch"):
        return None
    return [str(launch if launch.exists() else "mlx.launch"), "-n", str(ranks), "--",
            sys.executable, "-m", module, *args]


def run_launched(argv: list[str] | None, **kw) -> subprocess.CompletedProcess:
    """Run a launch_argv on this tree's vqlab (not whichever one the
    interpreter has installed); skips the test without mlx.launch."""
    if argv is None:
        pytest.skip("mlx.launch is not installed beside this interpreter")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
           **kw.pop("env", {})}
    return subprocess.run(argv, capture_output=True, text=True, timeout=300, check=False,
                          env=env, **kw)


@pytest.mark.parametrize(("ranks", "arm"), [
    (2, []), (2, ["--lora"]), (2, ["--hybrid"]), (2, ["--hybrid", "--cut", "2"]),
    (2, ["--lora", "--loss-chunk", "8"]), (2, ["--hybrid", "--loss-chunk", "8", "--cut", "3"]),
    (2, ["--loop"]), (2, ["--loop", "--hybrid"]),
    (3, ["--cut", "1,3"]), (3, ["--hybrid", "--cut", "1,2", "--loss-chunk", "8"]),
    (3, ["--loop", "--hybrid", "--cut", "1,2"])])
def test_pipeline_check_under_mlx_launch(ranks, arm):
    """The whole check, one CPU process per stage: bit-exact or it exits 1;
    VQ groups, LoRA adapters, the hybrid MoE at a cut on either attention
    kind, the head over position chunks, a whole resumed training run over
    length buckets, and three stages (a middle one sends both ways)."""
    proc = run_launched(launch_argv(ranks, "vqlab.selftest.pipeline_check", *arm))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    exact = "equal to the in-memory run" if "--loop" in arm else "max rel grad err 0.00e+00"
    assert proc.stdout.count(exact) == ranks, proc.stdout


class FakeLink:
    """`Link.any` against a fixed answer from the other ranks."""

    def __init__(self, others: bool) -> None:
        self.others, self.asked = others, []

    def any(self, flag: bool) -> bool:
        self.asked.append(flag)
        return flag or self.others


def test_one_ranks_memory_pause_pauses_every_rank():
    def calm() -> None:
        pass

    def pressed() -> None:
        raise memory.MemoryPressure("critical")
    assert P.coordinated(calm, FakeLink(False))() is None
    with pytest.raises(memory.MemoryPressure, match="another pipeline rank"):
        P.coordinated(calm, FakeLink(True))()
    link = FakeLink(False)
    with pytest.raises(memory.MemoryPressure, match="critical"):
        P.coordinated(pressed, link)()
    assert link.asked == [True]          # it still joined the vote, so no peer hangs


def test_hold_reads_only_the_stages_weights():
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    a, b = P.stages([1], 2, vq_train.decoder_path(student))
    flat = dict(tree_flatten(student.parameters()))
    for st in (a, b):
        assert P.hold(student, st) == sum(v.nbytes for k, v in flat.items() if st.owns(k))
    assert P.hold(student, a) + P.hold(student, b) == sum(v.nbytes for v in flat.values())
