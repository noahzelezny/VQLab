"""`vqlab fit pipeline-check`: a two-stage pipeline step of the tiny VQ llama
equals the same step run whole, bit for bit.

    mlx.launch -n 2 -- python -m vqlab.selftest.pipeline_check [--cut N] [--micro N] [--lora]

The pipeline library (fit/pipeline_train.py) cannot import the tiny synthetic
model (selftest sits above every stage), so the check lives here and the
command's module in vqlab.commands points at this file. CPU, no download;
each rank builds the same seeded teacher and student. `--lora` trains LoRA
adapters on the attention instead (stream_check.with_lora, B moved off zero).
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

import mlx.core as mx

from vqlab.fit import vq_train
from vqlab.fit.distill_train import Objective, adam_step, make_adam, masters
from vqlab.fit.pipeline_train import (
    MxLink,
    owned,
    stage_grads,
    stage_parity,
    stages,
    whole_step,
)
from vqlab.selftest import synthetic_model as sm
from vqlab.selftest.stream_check import LORA_CHECK, LORA_RANK, with_lora


def check(cut: int = 1, n_micro: int = 2, rows: int = 4, seq: int = 32,
          temperature: float = 2.0, lora: bool = False,
          log: Callable[..., None] = print) -> float:
    """Run one pipelined step of the tiny VQ llama on this rank (two ranks,
    started by `mlx.launch`), and compare its loss, gradients and post-Adam
    params against the same step run whole in this process -> the max
    relative gradient error (raises DistillError unless it is exactly zero)."""
    group = mx.distributed.init(strict=True)
    rank = group.rank()
    if group.size() != 2:
        raise vq_train.DistillError(f"the check is two-stage; this group has "
                                    f"{group.size()}")
    # seeded, so both ranks build the same student and targets
    student, micro = sm.tiny_distill_batch(rows, seq, n_micro, layers=2)
    if lora:
        with_lora(student, LORA_CHECK, LORA_RANK, moved=True)
    tokens = mx.concatenate([m[0] for m in micro])
    plan = stages([cut], len(vq_train.decoder_stack(student).layers),
                  vq_train.decoder_path(student))
    stage = plan[rank]
    par = stage_parity(student, plan, tokens)
    if par != 0.0:
        raise vq_train.DistillError(f"chained stages differ from the whole model by "
                                    f"{par}")
    params = owned(student, stage)
    dtypes = masters(student)[1]
    with vq_train.train_graph(student, checkpoint_layers=False):
        ref_loss, ref_g = whole_step(student, micro, Objective(temperature))
        loss, grads = stage_grads(student, stage, rank, MxLink(group), params, dtypes,
                                  micro, Objective(temperature))
    err = max(float(mx.max(mx.abs(grads[k] - ref_g[k])).item())
              / max(float(mx.max(mx.abs(ref_g[k])).item()), 1e-30) for k in grads)
    pa = adam_step(params, grads, make_adam(1e-3, params))
    pb = adam_step(params, {k: ref_g[k] for k in params}, make_adam(1e-3, params))
    perr = max(float(mx.max(mx.abs(pa[k] - pb[k])).item()) for k in pa)
    log(f"rank {rank} stage [{stage.lo},{stage.hi}): {len(grads)} params, "
        f"max rel grad err {err:.2e}, max post-Adam param diff {perr:.2e}"
        + (f", loss {loss:.6f} vs whole {ref_loss:.6f}" if loss is not None else ""))
    if err != 0.0 or (loss is not None and loss != ref_loss):
        raise vq_train.DistillError(f"rank {rank} pipeline step differs from the whole "
                                    f"step")
    return err


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="vqlab fit pipeline-check",
        description="two-stage pipeline step of a tiny VQ llama vs the same step "
                    "whole; run under `mlx.launch -n 2` (CPU, no model)")
    ap.add_argument("--cut", type=int, default=1, help="first layer of stage 2")
    ap.add_argument("--micro", type=int, default=2, help="microbatches per step")
    ap.add_argument("--lora", action="store_true",
                    help="train LoRA adapters on the attention instead of the VQ groups")
    a = ap.parse_args(argv)
    mx.set_default_device(mx.cpu)
    try:
        check(cut=a.cut, n_micro=a.micro, lora=a.lora)
    except vq_train.DistillError as e:
        sys.exit(f"FAIL: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
