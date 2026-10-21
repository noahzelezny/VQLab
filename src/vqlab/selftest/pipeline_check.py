"""`vqlab fit pipeline-check`: a two-stage pipeline step of the tiny VQ llama
equals the same step run whole, bit for bit.

    mlx.launch -n 2 -- python -m vqlab.selftest.pipeline_check [--cut N] [--micro N]

The pipeline library (fit/pipeline_train.py) cannot import the tiny synthetic
model (selftest sits above every stage), so the check lives here and the
command's module in vqlab.commands points at this file. CPU, no download;
each rank builds the same seeded teacher and student.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_unflatten

from vqlab.fit import distill_train, vq_train
from vqlab.fit.pipeline_train import (
    MxLink,
    adam_step,
    decoder_stack,
    owned,
    stage_grads,
    stage_parity,
    stages,
    whole_step,
)
from vqlab.selftest import synthetic_model as sm


def check(cut: int = 1, n_micro: int = 2, rows: int = 4, seq: int = 32,
          temperature: float = 2.0, log: Callable[..., None] = print) -> float:
    """Run one pipelined step of the tiny VQ llama on this rank (two ranks,
    started by `mlx.launch`), and compare its loss, gradients and post-Adam
    params against the same step run whole in this process -> the max
    relative gradient error (raises unless it is exactly zero)."""
    group = mx.distributed.init(strict=True)
    rank = group.rank()
    if group.size() != 2:
        raise SystemExit(
            f"REFUSED: the check is two-stage; this group has {group.size()}")
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)       # seeded: identical on both ranks
    rng = np.random.default_rng(5)
    tokens = mx.array(rng.integers(0, sm.DISTILL_VOCAB, (rows, seq)).astype(np.int32))
    t_lp = teacher(tokens).astype(mx.float32)
    t_lp = t_lp - mx.logsumexp(t_lp, axis=-1, keepdims=True)
    t_idx = mx.argsort(-t_lp, axis=-1)[..., :32]
    t_lp = mx.take_along_axis(t_lp, t_idx, axis=-1)
    plan = stages([cut], len(decoder_stack(student).layers))
    stage = plan[rank]
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    par = stage_parity(student, plan, tokens)
    if par != 0.0:
        raise SystemExit(
            f"REFUSED: chained stages differ from the whole model by {par}")
    params = owned(student, stage)
    dtypes = {k: v.dtype for k, v in distill_train.flat_trainable(student).items()}
    hid = student.args.hidden_size
    step = rows // n_micro
    micro = [(tokens[s:s + step], t_idx[s:s + step], t_lp[s:s + step])
             for s in range(0, rows, step)]
    with vq_train.train_graph(student, checkpoint_layers=False):
        ref_loss, ref_g = whole_step(student, micro, temperature)
        loss, grads = stage_grads(
            student, stage, rank, MxLink(group), params, dtypes, micro,
            lambda t: mx.zeros((*t.shape, hid), mx.float32), temperature)
    err = max(float(mx.max(mx.abs(grads[k] - ref_g[k])).item())
              / max(float(mx.max(mx.abs(ref_g[k])).item()), 1e-30) for k in grads)
    opt_a, opt_b = optim.Adam(learning_rate=1e-3), optim.Adam(learning_rate=1e-3)
    for o in (opt_a, opt_b):
        o.init(tree_unflatten(list(params.items())))
    pa = adam_step(params, grads, opt_a)
    pb = adam_step(params, {k: ref_g[k] for k in params}, opt_b)
    perr = max(float(mx.max(mx.abs(pa[k] - pb[k])).item()) for k in pa)
    log(f"rank {rank} stage [{stage.lo},{stage.hi}): {len(grads)} params, "
        f"max rel grad err {err:.2e}, max post-Adam param diff {perr:.2e}"
        + (f", loss {loss:.6f} vs whole {ref_loss:.6f}" if loss is not None else ""))
    if err != 0.0 or (loss is not None and loss != ref_loss):
        raise SystemExit(f"FAIL: rank {rank} pipeline step differs from the whole step")
    return err


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="vqlab fit pipeline-check",
        description="two-stage pipeline step of a tiny VQ llama vs the same step "
                    "whole; run under `mlx.launch -n 2` (CPU, no model)")
    ap.add_argument("--cut", type=int, default=1, help="first layer of stage 2")
    ap.add_argument("--micro", type=int, default=2, help="microbatches per step")
    a = ap.parse_args(argv)
    mx.set_default_device(mx.cpu)
    check(cut=a.cut, n_micro=a.micro)
    return 0


if __name__ == "__main__":
    sys.exit(main())
