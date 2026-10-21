"""Pipeline-parallel distillation: one model's decoder layers split across
processes (boxes), each training only the parameters of the layers it holds.

WHY. A 35B distill step holds every layer's decoded expert weights and
their gradients at once (~151 GB measured 2026-10-21); a 397B never fits one
box. Splitting the layers across two boxes halves what each holds, and the
only traffic is the hidden state at the cut ([B, S, H] forward) and its
cotangent (same shape, backward). Design: lab/docs/PIPELINE-TRAIN-DESIGN-2026-10-21.md.

THE STEP (GPipe over microbatches; with two stages 1F1B buys nothing a
recomputing first stage does not already have):
  first stage  h = layers[0:k](embed(x)); send h          (every microbatch)
  last stage   recv h; loss = KL(head(layers[k:](h))); grads of its params
               and dL/dh by value_and_grad; send dL/dh
  first stage  recv dL/dh; grads = vjp of its forward at dL/dh (recomputed:
               stage-granular activation checkpointing, so nothing is held
               across the wait)
Each stage then applies its own Adam to its own params. Adam is
elementwise, so the split run equals the one-process run up to the float
summation order of a microbatched mean; at the same microbatching it is bit-exact (`check`).

WHAT IS GENERIC. A stage is the arch's own forward with its `layers` list
sliced (the first stage's final norm and head skipped, the last stage fed
`input_embeddings`), so every arch whose inner model builds its masks from
the hidden state alone works; `stage_parity` refuses any other (hybrid
attention archs that index layers by absolute position must pass it first).
The per-module math is the caller's: `vq_train.train_graph` (and any fused
backward that replaces its decode graph) runs unchanged inside a stage.

TRANSPORT. `Link` is send/recv of one array; `MxLink` is mx.distributed
(ring backend over TCP; `mlx.launch -n 2` for two local ranks). Nothing
here names a host: a cross-box launcher builds its ring hostfile from
vqlab.config's [boxes] (not yet written; see the design doc).
"""
from __future__ import annotations

import argparse
import contextlib
import itertools
import re
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.core.source import topk_cache
from vqlab.fit import distill_train, vq_train

_LAYER_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.")


@dataclass(frozen=True)
class Stage:
    """Layers [lo, hi) of an n-layer model; the first stage also owns the
    embedding, the last the final norm and the head."""
    lo: int
    hi: int
    n_layers: int

    @property
    def first(self) -> bool:
        return self.lo == 0

    @property
    def last(self) -> bool:
        return self.hi == self.n_layers

    def owns(self, key: str) -> bool:
        """Whether parameter `key` (a full dotted path) lives on this stage."""
        m = _LAYER_KEY.search(key)
        if m:
            return self.lo <= int(m.group(1)) < self.hi
        return self.first if "embed" in key else self.last


def stages(cuts: Sequence[int], n_layers: int) -> list[Stage]:
    """Stages from the cut points (the first layer index of every stage after
    the first): stages([20], 40) -> [0, 20), [20, 40)."""
    bounds = [0, *cuts, n_layers]
    if bounds != sorted(set(bounds)):
        raise ValueError(f"cuts {list(cuts)} do not split {n_layers} layers into "
                         "non-empty stages")
    return [Stage(lo, hi, n_layers) for lo, hi in itertools.pairwise(bounds)]


def choose_cut(layer_bytes: Sequence[float], head_bytes: float,
               budgets: tuple[float, float]) -> int:
    """The two-stage cut that minimizes the larger stage's share of its own
    box's budget (bytes a step holds per layer, plus the head on the last
    stage) -> the first layer of the second stage. Raises if no cut fits."""
    total = sum(layer_bytes)
    best, best_load = 0, float("inf")
    run = 0.0
    for k in range(1, len(layer_bytes)):
        run += layer_bytes[k - 1]
        load = max(run / budgets[0], (total - run + head_bytes) / budgets[1])
        if load < best_load:
            best, best_load = k, load
    if best_load > 1.0:
        raise ValueError(f"no cut fits: the best ({best}) needs {best_load:.2f}x a budget")
    return best


# ----------------------------------------------------------------- forward
def decoder_stack(model: nn.Module) -> nn.Module:
    """The decoder stack holding `layers` (mlx-lm's `model.model`, or a VLM's
    `language_model.model`)."""
    for path in ("model", "language_model.model"):
        m = model
        for part in path.split("."):
            m = getattr(m, part, None)
        if m is not None and hasattr(m, "layers"):
            return m
    raise SystemExit("REFUSED: no decoder `layers` list found on this model")


@contextlib.contextmanager
def _sliced(model: nn.Module, stage: Stage) -> Iterator[nn.Module]:
    """The decoder with only this stage's layers and, on a non-last stage,
    an identity final norm; restored on exit."""
    inner = decoder_stack(model)
    layers, norm = inner.layers, inner.norm
    inner.layers = layers[stage.lo:stage.hi]
    if not stage.last:
        inner.norm = lambda h: h
    try:
        yield inner
    finally:
        inner.layers, inner.norm = layers, norm


def stage_forward(model: nn.Module, stage: Stage, x: mx.array) -> mx.array:
    """Tokens [B, S] (first stage) or hidden [B, S, H] (later) -> this
    stage's output: the hidden at the next cut, or logits on the last.
    The cache argument is a full-length list of None (no cache, as before):
    a hybrid arch that picks its masks by absolute layer index (qwen3_5's
    fa_idx / ssm_idx) indexes it, while the layer loop zips it against the
    sliced list."""
    cache = [None] * stage.n_layers
    with _sliced(model, stage) as inner:
        if stage.last:
            return (model(x, cache=cache) if stage.first
                    else model(None, cache=cache, input_embeddings=x))
        return (inner(x, cache=cache) if stage.first
                else inner(None, cache=cache, input_embeddings=x))


def stage_parity(model: nn.Module, plan: Sequence[Stage], x: mx.array) -> float:
    """max |logit| difference between the chained stages and the whole
    model on `x`: zero for an arch the split is valid for."""
    h = x
    for st in plan:
        h = stage_forward(model, st, h)
    return float(mx.max(mx.abs(h.astype(mx.float32) - model(x).astype(mx.float32))).item())


# ------------------------------------------------------------- transport
class Link(Protocol):
    """Point-to-point transport between adjacent stages."""

    def send(self, x: mx.array, dst: int) -> None: ...

    def recv_like(self, x: mx.array, src: int) -> mx.array: ...


class MxLink:
    """mx.distributed send/recv on the default group (ring backend)."""

    def __init__(self, group: mx.distributed.Group) -> None:
        self.group = group

    def send(self, x: mx.array, dst: int) -> None:
        mx.eval(mx.distributed.send(x, dst, group=self.group))

    def recv_like(self, x: mx.array, src: int) -> mx.array:
        y = mx.distributed.recv_like(x, src, group=self.group)
        mx.eval(y)
        return y


# ------------------------------------------------------------------ step
Batch = tuple[mx.array, mx.array, mx.array]          # tokens, teacher idx, teacher logprobs


def accumulate(acc: dict[str, mx.array], g: dict[str, mx.array], w: float) -> None:
    """acc += w * g, key by key (a microbatch's share of the batch gradient)."""
    for k, v in g.items():
        acc[k] = acc[k] + w * v if k in acc else w * v
    mx.eval(list(acc.values()))


def stage_grads(model: nn.Module, stage: Stage, rank: int, link: Link,
                params: dict[str, mx.array], dtypes: dict, micro: Sequence[Batch],
                hidden_like: Callable[[mx.array], mx.array], temperature: float
                ) -> tuple[float | None, dict[str, mx.array]]:
    """One GPipe step of a two-stage pipeline on this rank -> (mean loss on
    the last stage else None, gradients of this stage's `params`, summed
    over microbatches weighted by their share of the batch)."""
    total = sum(m[0].shape[0] for m in micro)
    acc: dict[str, mx.array] = {}

    def fwd(p: dict[str, mx.array], x: mx.array) -> mx.array:
        distill_train.apply_params(model, p, dtypes)
        return stage_forward(model, stage, x)

    if stage.first:
        keys = list(params)
        for tokens, _, _ in micro:
            h = fwd(params, tokens)
            mx.eval(h)
            link.send(h, rank + 1)
        for tokens, _, _ in micro:
            ct = link.recv_like(hidden_like(tokens), rank + 1)
            _, g = mx.vjp(lambda *v, t=tokens: [fwd(dict(zip(keys, v, strict=True)), t)],
                          [params[k] for k in keys], [ct])
            accumulate(acc, dict(zip(keys, g, strict=True)), tokens.shape[0] / total)
        return None, acc

    def loss_fn(p: dict[str, mx.array], h: mx.array, t_idx: mx.array, t_lp: mx.array):
        return mx.mean(topk_cache.topk_kl_tempered(fwd(p, h), t_idx, t_lp, temperature))

    vg = mx.value_and_grad(loss_fn, argnums=(0, 1))
    loss = 0.0
    for tokens, t_idx, t_lp in micro:
        h = link.recv_like(hidden_like(tokens), rank - 1)
        lv, (g, dh) = vg(params, h, t_idx, t_lp)
        mx.eval(lv, dh)
        link.send(dh, rank - 1)
        w = tokens.shape[0] / total
        accumulate(acc, g, w)
        loss += w * float(lv.item())
    return loss, acc


def owned(model: nn.Module, stage: Stage) -> dict[str, mx.array]:
    """This stage's trainable parameters as fp32 masters (keys are full paths)."""
    return {k: v.astype(mx.float32) for k, v in distill_train.flat_trainable(model).items()
            if stage.owns(k)}


def adam_step(params: dict[str, mx.array], grads: dict[str, mx.array],
              opt: optim.Optimizer) -> dict[str, mx.array]:
    """One optimizer update of a stage's own params (state lives in `opt`)."""
    tree = tree_unflatten(list(params.items()))
    out = dict(tree_flatten(opt.apply_gradients(tree_unflatten(list(grads.items())), tree)))
    mx.eval(out, opt.state)
    return out


# ----------------------------------------------------------------- check
def whole_step(model: nn.Module, micro: Sequence[Batch], temperature: float
               ) -> tuple[float, dict[str, mx.array]]:
    """The same step in one process: loss and grads of every trainable
    param, accumulated over the same microbatches with the same weights
    (microbatching itself changes the fp16 gradient rounding, ~4e-3
    relative on the tiny llama, exactly as a different --batch-size does;
    the pipeline must not add anything on top)."""
    flat = distill_train.flat_trainable(model)
    params = {k: v.astype(mx.float32) for k, v in flat.items()}
    dtypes = {k: v.dtype for k, v in flat.items()}
    total = sum(m[0].shape[0] for m in micro)

    def loss_fn(p, x, t_idx, t_lp):
        distill_train.apply_params(model, p, dtypes)
        return mx.mean(topk_cache.topk_kl_tempered(model(x), t_idx, t_lp, temperature))
    vg = mx.value_and_grad(loss_fn)
    loss, acc = 0.0, {}
    for x, t_idx, t_lp in micro:
        w = x.shape[0] / total
        lv, g = vg(params, x, t_idx, t_lp)
        accumulate(acc, g, w)
        loss += w * float(lv.item())
    distill_train.apply_params(model, params, dtypes)
    return loss, acc


def check(cut: int = 1, n_micro: int = 2, rows: int = 4, seq: int = 32,
          temperature: float = 2.0, log: Callable[..., None] = print) -> float:
    """Run one pipelined step of the tiny VQ llama on this rank (two ranks,
    started by `mlx.launch`), and compare its loss, gradients and post-Adam
    params against the same step run whole in this process -> the max
    relative gradient error (raises unless it is exactly zero)."""
    import numpy as np

    from vqlab.selftest import synthetic_model as sm
    group = mx.distributed.init(strict=True)
    rank = group.rank()
    if group.size() != 2:
        raise SystemExit(f"REFUSED: the check is two-stage; this group has {group.size()}")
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
        raise SystemExit(f"REFUSED: chained stages differ from the whole model by {par}")
    params = owned(student, stage)
    dtypes = {k: v.dtype for k, v in distill_train.flat_trainable(student).items()}
    hid = student.args.hidden_size
    step = rows // n_micro
    micro = [(tokens[s:s + step], t_idx[s:s + step], t_lp[s:s + step])
             for s in range(0, rows, step)]
    with vq_train.train_graph(student, checkpoint_layers=False):
        ref_loss, ref_g = whole_step(student, micro, temperature)
        loss, grads = stage_grads(student, stage, rank, MxLink(group), params, dtypes, micro,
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
        description="two-stage pipeline step of a tiny VQ llama vs the same step whole; "
                    "run under `mlx.launch -n 2` (CPU, no model)")
    ap.add_argument("--cut", type=int, default=1, help="first layer of stage 2")
    ap.add_argument("--micro", type=int, default=2, help="microbatches per step")
    a = ap.parse_args(argv)
    mx.set_default_device(mx.cpu)
    check(cut=a.cut, n_micro=a.micro)
    return 0


if __name__ == "__main__":
    sys.exit(main())
