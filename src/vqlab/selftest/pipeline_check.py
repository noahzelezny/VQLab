"""`vqlab fit pipeline-check`: a two-stage pipeline step equals the same
step run whole, bit for bit, and a pipelined training run equals the
one-process run.

    mlx.launch -n R -- python -m vqlab.selftest.pipeline_check \\
        [--cut N[,N...]] [--micro N] [--lora] [--hybrid] [--loss-chunk N] [--loop]

R is one more than the cuts (two ranks for one cut, three for two: a
middle stage, which receives and sends both ways, is exercised).

The pipeline library (fit/pipeline_train.py) cannot import the tiny synthetic
models (selftest sits above every stage), so the check lives here and the
command's module in vqlab.commands points at this file. CPU, no download;
each rank builds the same seeded teacher and student.

STEP (the default): one `stage_grads` step against `whole_step`. `--lora`
trains LoRA adapters on the attention instead of the VQ groups
(stream_check.with_lora, B moved off zero); `--hybrid` runs the 4-layer
tiny qwen3_5_moe (linear and full attention alternating, routed experts)
with LoRA on the attention and the routed experts, so a stage starting on
either attention kind is exercised; `--loss-chunk N` takes the last stage's
head over position chunks.

LOOP (`--loop`): `distill_train.train` through `pipeline_train.Pipelined`
on each rank (its own stage sub-run) against the in-memory run in the
same process, over a two-bucket targets set (16 and 32 tokens) with LoRA
(`--hybrid`: the qwen3_5_moe, its attention also over query chunks and its
scan in segments),
the head over position chunks, canaries, snapshots and a resume half-way
(Adam state read back from the stage's checkpoint): every loss, canary and
final param bit for bit.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from vqlab.fit import distill_train, pipeline_train, vq_train
from vqlab.fit.distill_train import (
    Batch,
    Objective,
    TrainConfig,
    adam_step,
    make_adam,
    masters,
)
from vqlab.fit.pipeline_train import (
    MxLink,
    owned,
    pipelined,
    stage_dir,
    stage_grads,
    stage_of,
    stage_parity,
    stages,
    whole_step,
)
from vqlab.fit.targets import Bucketed, Targets
from vqlab.selftest import synthetic_model as sm
from vqlab.selftest.stream_check import (
    CHUNK_ROUNDING,
    LORA_CHECK,
    LORA_MOE_CHECK,
    LORA_RANK,
    grad_err,
    hybrid_batch,
    param_diff,
    with_lora,
)

PARITY_TOP_K = 8         # the chained parity's top-k (of the tiny vocabulary)
HYBRID_LAYERS = 4       # linear, full, linear, full: a cut at 1 or 2 starts each kind
LLAMA_LAYERS = 4        # room for three stages


def ranks(cuts: Sequence[int]) -> tuple[int, MxLink]:
    """This process's rank and its link; refuses a group that is not one
    rank per stage of `cuts`."""
    group = mx.distributed.init(strict=True)
    if group.size() != len(cuts) + 1:
        raise vq_train.DistillError(f"{len(cuts)} cut(s) make {len(cuts) + 1} stages; this "
                                    f"group has {group.size()} ranks")
    return group.rank(), MxLink(group)


def fixture(lora: bool, hybrid: bool, rows: int, seq: int, n_micro: int
            ) -> tuple[nn.Module, list[Batch]]:
    """The seeded student (both ranks build the same) and its microbatches."""
    if hybrid:
        student = with_lora(sm.tiny_hybrid_moe_lm(layers=HYBRID_LAYERS), LORA_MOE_CHECK,
                            LORA_RANK, moved=True)
        return student, hybrid_batch(rows, seq, n_micro)
    student, micro = sm.tiny_distill_batch(rows, seq, n_micro, layers=LLAMA_LAYERS)
    if lora:
        with_lora(student, LORA_CHECK, LORA_RANK, moved=True)
    return student, micro


def check(cuts: Sequence[int] = (1,), n_micro: int = 2, rows: int = 4, seq: int = 32,
          temperature: float = 2.0, lora: bool = False, hybrid: bool = False,
          loss_chunk: int = 0, log: Callable[..., None] = print) -> float:
    """Run one pipelined step on this rank (one rank per stage, started by
    `mlx.launch`), and compare its loss, gradients and post-Adam params
    (and the parity gate chained through the stages, pipeline_train.parity)
    against the same step (and gate) run whole in this process -> the max relative
    gradient error (raises DistillError unless it is exactly zero, or the
    loss differs by more than a chunked head's summation order)."""
    rank, link = ranks(cuts)
    student, micro = fixture(lora, hybrid, rows, seq, n_micro)
    tokens = mx.concatenate([m[0] for m in micro])
    plan = stages(cuts, len(vq_train.decoder_stack(student).layers),
                  vq_train.decoder_path(student))
    stage = plan[rank]
    par = stage_parity(student, plan, tokens)
    if par != 0.0:
        raise vq_train.DistillError(f"chained stages differ from the whole model by "
                                    f"{par}")
    # the parity gate chained through the stages reports the whole gate's numbers
    gate = pipeline_train.parity(student, stage, rank, link, np.array(tokens), PARITY_TOP_K)
    whole_gate = vq_train.parity(student, np.array(tokens), PARITY_TOP_K)
    if gate != whole_gate:
        raise vq_train.DistillError(f"rank {rank} chained parity {gate} differs from the "
                                    f"whole model's {whole_gate}")
    params = owned(student, stage)
    dtypes = masters(student)[1]
    with vq_train.train_graph(student, checkpoint_layers=False):
        ref_loss, ref_g = whole_step(student, micro, Objective(temperature))
        loss, grads = stage_grads(student, stage, rank, link, params, dtypes,
                                  micro, Objective(temperature, chunk=loss_chunk))
    err = grad_err(grads, {k: ref_g[k] for k in grads})
    pa = adam_step(params, grads, make_adam(1e-3, params))
    pb = adam_step(params, {k: ref_g[k] for k in params}, make_adam(1e-3, params))
    perr = param_diff(pa, pb)
    log(f"rank {rank} stage [{stage.lo},{stage.hi}): {len(grads)} params, "
        f"max rel grad err {err:.2e}, max post-Adam param diff {perr:.2e}"
        + (f", loss {loss:.6f} vs whole {ref_loss:.6f}" if loss is not None else ""))
    # a chunked head sums its loss over the chunks: only its order moves it
    # (stream_check.CHUNK_ROUNDING); the gradients stay bit for bit
    tol = CHUNK_ROUNDING * abs(ref_loss) if loss_chunk else 0.0
    if err != 0.0 or (loss is not None and abs(loss - ref_loss) > tol):
        raise vq_train.DistillError(f"rank {rank} pipeline step differs from the whole "
                                    f"step")
    return err


# ------------------------------------------------------------------ loop
LOOP_SIZES = (16, 32)       # the bucketed targets' row lengths
LOOP_ROWS = 4               # rows per bucket
LOOP_STEPS, LOOP_RESUME = 4, 2      # steps in all; the first run stops after LOOP_RESUME
LOOP_CHUNK = 8              # --loss-chunk (and the hybrid's --attn-chunk)
LOOP_SCAN = 64              # the hybrid's --scan-chunk: one recurrence chunk


def loop_targets(root: Path, hybrid: bool) -> tuple[Bucketed, Targets]:
    """A two-bucket targets set of a teacher of the student's shape (the
    tiny llama's fp teacher, or a differently seeded tiny qwen3_5_moe) and
    a canary."""
    teacher = (sm.tiny_hybrid_moe_lm(seed=1, layers=HYBRID_LAYERS) if hybrid
               else sm.tiny_lm(layers=2))
    rng = np.random.default_rng(7)
    caches = tuple(
        Targets.load(sm.tiny_targets(
            teacher, rng.integers(0, sm.DISTILL_VOCAB, (LOOP_ROWS, n)).astype(np.int32),
            root / f"b{n}", top_k=32))
        for n in LOOP_SIZES)
    return Bucketed(caches, {}), caches[0]


def loop_student(hybrid: bool) -> nn.Module:
    """`fixture`'s student: the 2-layer tiny VQ llama with moved LoRA
    adapters on the attention, or the hybrid with them on the attention and
    the routed experts."""
    return fixture(lora=True, hybrid=hybrid, rows=1, seq=8, n_micro=1)[0]


def loop_check(cuts: Sequence[int] = (1,), hybrid: bool = False, log: Callable[..., None] = print
               ) -> float:
    """The pipelined run (this rank's stage sub-run, resumed half-way) against
    the in-memory run of the same config -> the max final-param difference
    (raises DistillError unless every loss, canary and param is equal). The
    hybrid also runs its full attention over query chunks and its linear
    attention's scan in segments, inside the stages."""
    rank, link = ranks(cuts)
    cfg = TrainConfig(groups=LORA_MOE_CHECK if hybrid else LORA_CHECK, steps=LOOP_STEPS,
                      lr=1e-3, batch_size=2,
                      ckpt_every=1, eval_every=2, canary_stop=False, snapshot_every=2,
                      lora_rank=LORA_RANK, lora_alpha=2.0 * LORA_RANK,
                      loss_chunk=LOOP_CHUNK, pipeline_cuts=tuple(cuts),
                      # one microbatch a step: the in-memory step takes the batch whole
                      micro_rows=2,
                      attn_chunk=LOOP_CHUNK if hybrid else 0,
                      scan_chunk=LOOP_SCAN if hybrid else 0)
    quiet: Callable[..., None] = lambda *_: None    # noqa: E731
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        targets, canary = loop_targets(root / "targets", hybrid)
        ref_run = root / "whole"
        ref_run.mkdir()
        ref = distill_train.train(loop_student(hybrid), targets, ref_run,
                                  dataclasses.replace(cfg, pipeline_cuts=(), micro_rows=0),
                                  [canary], quiet)
        ref_final = dict(mx.load(str(ref_run / distill_train.FINAL)))
        student = loop_student(hybrid)
        stage = stage_of(student, cfg, rank)
        run = stage_dir(root / "pipe", stage)
        run.mkdir(parents=True)
        for steps in (LOOP_RESUME, LOOP_STEPS):
            leg = dataclasses.replace(cfg, steps=steps)
            state = distill_train.train(student, targets, run, leg, [canary], quiet,
                                        build=pipelined(student, leg, run, rank, link),
                                        owns=stage.owns)
            student = loop_student(hybrid)  # the resume starts from a fresh process's model
        final = dict(mx.load(str(run / distill_train.FINAL)))
        losses = distill_train.losses(run)
        diff = param_diff(final, {k: ref_final[k] for k in final})
        # the stage's init holds only its own params (`owns`), as its final does
        init = set(mx.load(str(run / distill_train.INIT)))
        same = (losses == distill_train.losses(ref_run) and state.canary == ref.canary
                and diff == 0.0 and len(final) > 0 and init == set(final))
    log(f"rank {rank} stage [{stage.lo},{stage.hi}) loop: {len(final)} params, "
        f"{len(losses)} losses, max final param diff {diff:.2e}, "
        f"{'equal' if same else 'DIFFERENT'} to the in-memory run")
    if not same:
        raise vq_train.DistillError(f"rank {rank} pipelined run differs from the "
                                    f"in-memory run")
    return diff


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="vqlab fit pipeline-check",
        description="two-stage pipeline step (or run) of a tiny model vs the same "
                    "whole; run under `mlx.launch -n 2` (CPU, no model)")
    ap.add_argument("--cut", default="1",
                    help="first layer of every stage after the first, comma-separated "
                         "(one rank per stage)")
    ap.add_argument("--micro", type=int, default=2, help="microbatches per step")
    ap.add_argument("--lora", action="store_true",
                    help="train LoRA adapters on the attention instead of the VQ groups")
    ap.add_argument("--hybrid", action="store_true",
                    help="the tiny qwen3_5_moe (linear + full attention, routed "
                         "experts) with LoRA")
    ap.add_argument("--loss-chunk", type=int, default=0,
                    help="the last stage's head over position chunks of N")
    ap.add_argument("--loop", action="store_true",
                    help="a whole pipelined training run (buckets, LoRA, --loss-chunk, "
                         "canaries, resume) vs the in-memory run")
    a = ap.parse_args(argv)
    mx.set_default_device(mx.cpu)
    cuts = [int(c) for c in a.cut.split(",")]
    try:
        if a.loop:
            loop_check(cuts=cuts, hybrid=a.hybrid)
        else:
            check(cuts=cuts, n_micro=a.micro, lora=a.lora, hybrid=a.hybrid,
                  loss_chunk=a.loss_chunk)
    except vq_train.DistillError as e:
        sys.exit(f"FAIL: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
