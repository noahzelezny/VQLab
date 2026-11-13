"""Pipeline-parallel distillation: one model's decoder layers split across
processes (boxes), each training only the parameters of the layers it holds.

WHY. A 35B distill step holds every layer's decoded expert weights and
their gradients at once (~151 GB measured 2026-10-21); a 397B never fits one
box. Splitting the layers across two boxes halves what each holds, and the
only traffic is the hidden state at the cut ([B, S, H] forward) and its
cotangent (same shape, backward). Design: the lab notebook's pipeline-train
design note (2026-10-21).

THE STEP (GPipe over microbatches, any number of stages in a chain):
  first stage  h = layers[0:k](embed(x)); send h          (every microbatch)
  middle       recv h (kept); send layers[k:m](h)         (every microbatch)
  last stage   recv every h first; then per microbatch loss = KL(head(...)),
               grads of its params and dL/dh by value_and_grad; send dL/dh
  middle       recv dL/dout; grads and dL/dh by the pullback of its
               recomputed forward; send dL/dh
  first stage  recv dL/dh; grads by the pullback of its recomputed forward
               (stage-granular activation checkpointing: nothing but the
               received hiddens is held across the wait)
The last stage takes every hidden before it sends a cotangent, so no rank
ever blocks sending while its peer blocks sending back: a large tensor
fills the socket and a crossed send would deadlock.
Each stage then applies its own Adam (distill_train.adam_step) to its own
params. Adam is elementwise, so the split run equals the one-process run up
to the float summation order of a microbatched mean; at the same
microbatching it is bit-exact (the check: selftest/pipeline_check.py).

WHAT IS GENERIC. A stage is the arch's own forward with its `layers` list
sliced (the first stage's final norm and head skipped, the last stage fed
`input_embeddings`), so every arch whose inner model builds its masks from
the hidden state alone works; `stage_parity` refuses any other (hybrid
attention archs that index layers by absolute position must pass it first:
qwen3_5_moe does, at every cut, forward and step, pipeline-check --hybrid).
The per-module math is the caller's: `vq_train.train_graph` (and any fused
backward that replaces its decode graph) runs unchanged inside a stage.
mlx-lm's own `pipeline(group)` (a per-arch method) is not used: it serves
inference, dropping the layers a rank does not own and passing the hidden
state forward only; training needs the cotangent back across the cut and
every layer in place for the whole-model reference, so the split here is a
temporary view of `layers` the arch cannot tell from the whole.

TRANSPORT. `Link` is send/recv of one array between neighbours, plus
`any` (a flag every rank agrees on: the coordinated memory pause) and
`gather` (one number from every rank: the budgets an automatic cut is
chosen against); `MxLink` is mx.distributed (ring backend over TCP;
`mlx.launch -n N` for local ranks). Nothing here names a host: the
cross-box launcher (pipeline_launch.py) builds its ring hostfile from
vqlab.config's [boxes].
"""
from __future__ import annotations

import contextlib
import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab import family
from vqlab.core.box import memory
from vqlab.fit import distill_train, vq_train
from vqlab.fit.distill_train import (
    Batch,
    Objective,
    TrainConfig,
    accumulate,
    apply_params,
    canary_kl,
    flat_trainable,
    masters,
    microbatches,
    optimizer_step,
    shares,
    split_head_grads,
)
from vqlab.fit.targets import Targets
from vqlab.fit.vq_train import (
    DistillError,
    decoder_path,
    decoder_stack,
    detached,
    layer_index,
    traced_forward,
)


@dataclass(frozen=True)
class Stage:
    """Layers [lo, hi) of an n-layer decoder stack at parameter path `path`
    ("model", "language_model.model"); the first stage also owns the
    embedding, the last the final norm and the head, unless `head` is
    False: then it stops at the last layer's output and the zero-layer
    stage `head_stage` (norm and head on a hidden) owns them, which is
    how the training loss is taken over position chunks."""
    lo: int
    hi: int
    n_layers: int
    path: str = "model"
    head: bool = True

    @property
    def first(self) -> bool:
        return self.lo == 0

    @property
    def last(self) -> bool:
        return self.hi == self.n_layers

    def owns(self, key: str) -> bool:
        """Whether parameter `key` (a full dotted path) lives on this stage.
        Only the decoder stack's own `layers` count as layers: another
        tower's `layers.N` is a top-level tensor (the last stage's)."""
        i = layer_index(self.path, key)
        if i is not None:
            return self.lo <= i < self.hi
        return self.first if "embed" in key else self.last and self.head


def stages(cuts: Sequence[int], n_layers: int, path: str = "model") -> list[Stage]:
    """Stages from the cut points (the first layer index of every stage after
    the first): stages([20], 40) -> [0, 20), [20, 40)."""
    bounds = [0, *cuts, n_layers]
    if bounds != sorted(set(bounds)):
        raise ValueError(f"cuts {list(cuts)} do not split {n_layers} layers into "
                         "non-empty stages")
    return [Stage(lo, hi, n_layers, path) for lo, hi in itertools.pairwise(bounds)]


def head_stage(n_layers: int, path: str = "model") -> Stage:
    """The final norm and the head alone, on a [B, S, H] hidden: position-
    wise, so a slice of positions gives those positions' logits exactly."""
    return Stage(n_layers, n_layers, n_layers, path)


CUT_SEARCH_STEPS = 60      # bisections of the load: 2^-60 of the first bracket


def choose_cuts(layer_bytes: Sequence[float], head_bytes: float,
                budgets: Sequence[float], fit: bool = True) -> list[int]:
    """The cuts (first layer of every stage after the first) that split the
    layers into len(budgets) contiguous stages minimizing the largest
    stage's share of its own box's budget (bytes a step holds per layer,
    plus the head on the last stage). Bisects the load; at a load, the
    stages are filled greedily in order, which is optimal for contiguous
    stages since filling an earlier one only helps the later ones. Raises
    ValueError if no split fits every budget, unless not `fit` (a run under
    --force-memory: the split still balances the shares, over budget)."""
    n, k = len(layer_bytes), len(budgets)
    if not 1 < k <= n:
        raise ValueError(f"{k} stages cannot split {n} layers")
    if min(budgets) <= 0:
        raise ValueError(f"a budget is {min(budgets):.2f}: a machine has no room for a stage")

    def fill(load: float) -> list[int] | None:
        i, cuts = 0, []
        for s, budget in enumerate(budgets[:-1]):
            start, held = i, 0.0
            while i < n - (k - 1 - s) and held + layer_bytes[i] <= load * budget:
                held += layer_bytes[i]
                i += 1
            if i == start:
                return None
            cuts.append(i)
        return cuts if sum(layer_bytes[i:]) + head_bytes <= load * budgets[-1] else None

    lo, hi = 0.0, (sum(layer_bytes) + head_bytes) / min(budgets)
    for _ in range(CUT_SEARCH_STEPS):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if fill(mid) else (mid, hi)
    cuts = fill(hi)
    if cuts is None or (fit and hi > 1.0):
        raise ValueError(f"no split fits: the best needs {hi:.2f}x a budget")
    return cuts


# ----------------------------------------------------------------- forward
def embedding(model: nn.Module) -> nn.Module:
    """The decoder stack's token embedding: what a stage's hidden state is
    shaped and typed like ([B, S, H] in the model's activation dtype)."""
    for child in decoder_stack(model).children().values():
        if type(child).__name__.endswith("Embedding"):
            return child
    raise DistillError(f"no token embedding on the decoder stack at "
                       f"{decoder_path(model)}")


@contextlib.contextmanager
def _sliced(model: nn.Module, stage: Stage) -> Iterator[nn.Module]:
    """The decoder with only this stage's layers and, on a stage without the
    head, an identity final norm; restored on exit."""
    inner = decoder_stack(model)
    layers, norm = inner.layers, inner.norm
    inner.layers = layers[stage.lo:stage.hi]
    if not (stage.last and stage.head):
        inner.norm = lambda h: h
    try:
        yield inner
    finally:
        inner.layers, inner.norm = layers, norm


def stage_forward(model: nn.Module, stage: Stage, x: mx.array,
                  tokens: mx.array | None = None) -> mx.array:
    """Tokens [B, S] (first stage) or hidden [B, S, H] (later) -> this
    stage's output: the hidden at the next cut, or logits on the last.
    `tokens` are the batch's tokens, which a later stage needs only on an
    arch whose layers read them (FamilyPlugin.stage_forward: such an
    arch's own stage, used in place of the slice). The cache argument is a
    full-length list of None (no cache, as before): a hybrid arch that
    picks its masks by absolute layer index (qwen3_5's fa_idx / ssm_idx)
    indexes it, while the layer loop zips it against the sliced list."""
    own = family.stage_forward(getattr(model, "model_type", None))
    if own is not None:
        try:
            return own(model, stage.lo, stage.hi, stage.last and stage.head, x,
                       x if stage.first else tokens)
        except family.StageNeedsTokens as e:
            raise DistillError(str(e)) from e
    cache = [None] * stage.n_layers
    with _sliced(model, stage) as inner:
        if stage.last and stage.head:
            return (model(x, cache=cache) if stage.first
                    else model(None, cache=cache, input_embeddings=x))
        return (inner(x, cache=cache) if stage.first
                else inner(None, cache=cache, input_embeddings=x))


def traced_stage_logits(model: nn.Module, x: mx.array, stage: Stage | None = None,
                        tokens: mx.array | None = None) -> mx.array:
    """The model's logits on tokens `x` one decoder layer at a time, as a
    streamed step's forward sweep computes them: each layer (the last with
    the head) under the gradient transform its recompute runs in
    (`traced_forward` over the trainable parameters it owns, its input an
    argument and, after the first, a primal), its output cut from the graph
    before the next layer runs. So one layer's training graph (its decoded
    experts included) is alive at a time, not the whole model's: the graph
    side of the parity gate, which held every layer's graph at once and
    swapped a 128 GB box at 2048 tokens of the 35B. With `stage`, only its
    layers, on its input (tokens on the first stage, else the hidden `x`),
    to its output (the hidden at its cut, or logits on the last); `tokens`
    the batch's, on a later stage of an arch whose layers read them."""
    n, path = len(decoder_stack(model).layers), decoder_path(model)
    flat = dict(tree_flatten(model.trainable_parameters()))
    h, tokens = x, x if stage is None or stage.first else tokens
    for i in range(stage.lo, stage.hi) if stage else range(n):
        st = Stage(i, i + 1, n, path)
        keys = [k for k in flat if st.owns(k)]
        prim = [flat[k] for k in keys] + ([] if st.first else [h])

        def f(v: list[mx.array], x: mx.array, st=st, keys=keys) -> mx.array:
            if keys:
                model.update(tree_unflatten(list(zip(keys, v[:len(keys)], strict=True))))
            return stage_forward(model, st, x if st.first else v[-1], tokens)
        h = detached(traced_forward(f, prim, h))
    model.update(tree_unflatten(list(flat.items())))   # the values, not the tracers
    return h


def stage_parity(model: nn.Module, plan: Sequence[Stage], x: mx.array) -> float:
    """max |logit| difference between the chained stages and the whole
    model on `x`: zero for an arch the split is valid for."""
    h = x
    for st in plan:
        h = stage_forward(model, st, h, x)
    diff = mx.abs(h.astype(mx.float32) - model(x).astype(mx.float32))
    return float(mx.max(diff).item())


# ------------------------------------------------------------- transport
class Link(Protocol):
    """Transport between the ranks of a chain of stages: point-to-point
    send/recv between neighbours, and two collectives every rank calls."""

    def send(self, x: mx.array, dst: int) -> None: ...

    def recv_like(self, x: mx.array, src: int) -> mx.array: ...

    def any(self, flag: bool) -> bool: ...

    def gather(self, value: float) -> list[float]: ...


class MxLink:
    """mx.distributed on a group (ring backend)."""

    def __init__(self, group: mx.distributed.Group) -> None:
        self.group = group

    def send(self, x: mx.array, dst: int) -> None:
        mx.eval(mx.distributed.send(x, dst, group=self.group))

    def recv_like(self, x: mx.array, src: int) -> mx.array:
        y = mx.distributed.recv_like(x, src, group=self.group)
        mx.eval(y)
        return y

    def any(self, flag: bool) -> bool:
        """Whether any rank's `flag` is set (every rank gets the answer)."""
        return float(mx.distributed.all_sum(mx.array([float(flag)]),
                                            group=self.group).item()) > 0

    def gather(self, value: float) -> list[float]:
        """Every rank's `value`, in rank order (float32 is exact to a GiB
        count; callers pass budgets in GiB)."""
        mine = mx.zeros(self.group.size()).at[self.group.rank()].add(value)
        return mx.distributed.all_sum(mine, group=self.group).tolist()


def agreed_tokens(link: Link) -> Callable[[int], int]:
    """A parity gate's `agree`: every rank's token count -> the largest, so
    the chained forward runs one length on every stage (each rank reads its
    own modules' gates, which can differ)."""
    return lambda n: int(max(link.gather(float(n))))


# ------------------------------------------------------------------ step
def stage_grads(model: nn.Module, stage: Stage, rank: int, link: Link,
                params: dict[str, mx.array], dtypes: dict, micro: Sequence[Batch],
                objective: Objective) -> tuple[float | None, dict[str, mx.array]]:
    """One GPipe step of a chain of stages on this rank -> (mean loss on
    the last stage else None, gradients of this stage's `params`, summed
    over microbatches weighted by their share of the batch). A received
    hidden state is shaped and typed by the embedding of the microbatch's
    tokens, never evaluated (a stage need not hold the embedding)."""
    weights = shares(micro)
    acc: dict[str, mx.array] = {}
    embed = embedding(model)
    keys = list(params)
    prim = [params[k] for k in keys]
    n = len(keys)

    def body(v: list[mx.array], x: mx.array) -> mx.array:
        """This stage's forward of v = its params (+ its received hidden on a
        later stage, a primal so the pullback gives dL/dh). The first
        stage's tokens are an ARGUMENT of the traced forward and of its
        pullback, as the whole step's are: a layer with no trainable
        parameter (qwen3_5's linear attention under lora-attn) otherwise
        runs outside the transform on other kernels (traced_forward)."""
        apply_params(model, dict(zip(keys, v[:n], strict=True)), dtypes)
        return stage_forward(model, stage, x if stage.first else v[n])

    if not stage.last:
        held = []
        for tokens, *_ in micro:
            x = tokens if stage.first else link.recv_like(embed(tokens), rank - 1)
            held.append(x)
            pv = prim if stage.first else [*prim, x]
            h = traced_forward(body, pv, x)
            mx.eval(h)
            link.send(h, rank + 1)
        for (tokens, *_), x, w in zip(micro, held, weights, strict=True):
            ct = link.recv_like(embed(tokens), rank + 1)
            pv = prim if stage.first else [*prim, x]
            g = mx.grad(lambda v, t, ct=ct: mx.sum(body(v, t) * ct))(pv, x)
            accumulate(acc, dict(zip(keys, g[:n], strict=True)), w)
            if not stage.first:
                mx.eval(g[n])
                link.send(g[n], rank - 1)
        return None, acc

    def loss_fn(p: dict[str, mx.array], h: mx.array, t_idx: mx.array, t_lp: mx.array,
                lw: mx.array | None):
        apply_params(model, p, dtypes)
        return objective(stage_forward(model, stage, h), t_idx, t_lp, lw)

    vg = mx.value_and_grad(loss_fn, argnums=(0, 1))
    loss = 0.0
    received = [link.recv_like(embed(m[0]), rank - 1) for m in micro]
    for (tokens, t_idx, t_lp, lw), h, w in zip(micro, received, weights, strict=True):
        if objective.chunked(tokens.shape[1]):
            lv, g, dh = chunked_head_grads(model, stage, params, dtypes, h, t_idx, t_lp,
                                           lw, objective)
        else:
            lv, (g, dh) = vg(params, h, t_idx, t_lp, lw)
        mx.eval(lv, dh)
        link.send(dh, rank - 1)
        accumulate(acc, g, w)
        loss += w * float(lv.item())
    return loss, acc


def chunked_head_grads(model: nn.Module, stage: Stage, params: dict[str, mx.array],
                       dtypes: dict, x: mx.array, t_idx: mx.array, t_lp: mx.array,
                       lw: mx.array | None, objective: Objective
                       ) -> tuple[mx.array, dict[str, mx.array], mx.array | None]:
    """A stage ending in the head, its loss taken with the head over position
    chunks (distill_train.split_head_grads) -> (loss, grads of `params`,
    dL/dx). Its layers are the body; on a later stage the received hidden
    `x` is the body's last primal, so its pullback also gives dL/dx (None
    on the first stage, whose `x` is tokens, passed as an argument). The
    one-process step is the stage [0, n)."""
    body_st = Stage(stage.lo, stage.hi, stage.n_layers, stage.path, head=False)
    head_st = head_stage(stage.n_layers, stage.path)
    hk = [k for k in params if head_st.owns(k)]
    keys = [k for k in params if k not in hk]
    n = len(keys)

    def body(v: list[mx.array], t: mx.array) -> mx.array:
        apply_params(model, dict(zip(keys, v[:n], strict=True)), dtypes)
        return stage_forward(model, body_st, t if stage.first else v[n])

    def head(v: list[mx.array], h: mx.array) -> mx.array:
        apply_params(model, dict(zip(hk, v, strict=True)), dtypes)
        return stage_forward(model, head_st, h)
    prim = [params[k] for k in keys] + ([] if stage.first else [x])
    loss, g, g_head = split_head_grads(body, head, prim, [params[k] for k in hk], x,
                                       t_idx, t_lp, lw, objective)
    grads = dict(zip(keys, g[:n], strict=True))
    grads.update(zip(hk, g_head, strict=True))
    return loss, grads, None if stage.first else g[n]


def owned(model: nn.Module, stage: Stage) -> dict[str, mx.array]:
    """This stage's trainable parameters as fp32 masters (keys are full paths)."""
    return {k: v.astype(mx.float32) for k, v in flat_trainable(model).items()
            if stage.owns(k)}


# ----------------------------------------------------------------- check
def whole_step(model: nn.Module, micro: Sequence[Batch], objective: Objective
               ) -> tuple[float, dict[str, mx.array]]:
    """The same step in one process: loss and grads of every trainable
    param, accumulated over the same microbatches with the same weights
    (microbatching itself changes the fp16 gradient rounding, ~4e-3
    relative on the tiny llama, exactly as a different --batch-size does;
    the pipeline must not add anything on top)."""
    params, dtypes = masters(model)

    def loss_fn(p, x, t_idx, t_lp, lw):
        apply_params(model, p, dtypes)
        return objective(model(x), t_idx, t_lp, lw)
    vg = mx.value_and_grad(loss_fn)
    loss, acc = 0.0, {}
    for (x, t_idx, t_lp, lw), w in zip(micro, shares(micro), strict=True):
        lv, g = vg(params, x, t_idx, t_lp, lw)
        accumulate(acc, g, w)
        loss += w * float(lv.item())
    apply_params(model, params, dtypes)
    return loss, acc


# -------------------------------------------------------------- strategy
# what a pipelined run does not take yet: each is a whole-model or
# per-process term the two-stage step would have to split (the anchor's
# loss sums over both stages' params; a streamed step is its own step;
# --mlp-chunk also drifts on the GPU), as is vq-latent (check_pipelined)
PIPELINE_REFUSED = {"anchor": 0.0, "stream": "", "mlp_chunk": 0}


def from_last(link: Link, stage: Stage, rank: int, values: Sequence[float]) -> list[float]:
    """`values` on the last stage (any placeholders of the same length
    elsewhere), relayed down the chain to the first, neighbours only. Sent
    as the float64s' bits (int32 pairs: the GPU has no float64), so every
    rank gets the same numbers."""
    if stage.last:
        bits = mx.array(np.asarray(values, np.float64).view(np.int32))
    else:
        bits = link.recv_like(mx.zeros(2 * len(values), mx.int32), rank + 1)
    if not stage.first:
        link.send(bits, rank - 1)
    return list(values) if stage.last else np.asarray(bits, np.int32).view(np.float64).tolist()


PARITY_KEYS = ("tokens", "max_abs_diff", "max_rel_diff", "argmax_agreement", "top_k",
               "topk_kl_mnats")     # vq_train.parity's report, as relayed


def parity(model: nn.Module, stage: Stage, rank: int, link: Link, tokens: np.ndarray,
           top_k: int, attn_chunk: int = 0, scan_chunk: int = 0, mlp_chunk: int = 0
           ) -> dict:
    """vq_train.parity chained through the stages (distill_train.parity_gate's
    `measure` for a pipelined run): every stage runs its runtime forward on
    the runtime hidden it receives and its training graph a layer at a time
    (`traced_stage_logits`) on the graph hidden it receives, and sends both
    on; the last compares the two logits (compare_logits), and the report
    is relayed back, so every rank gates on the same numbers."""
    x = mx.array(tokens)
    embed = embedding(model)
    runtime_in, graph_in = (x, x) if stage.first else (
        link.recv_like(embed(x), rank - 1), link.recv_like(embed(x), rank - 1))
    runtime = stage_forward(model, stage, runtime_in)
    mx.eval(runtime)
    with vq_train.train_graph(model, checkpoint_layers=False, attn_chunk=attn_chunk,
                              scan_chunk=scan_chunk, mlp_chunk=mlp_chunk):
        graph = traced_stage_logits(model, graph_in, stage)
    if stage.last:
        rep = {"tokens": int(x.size), **vq_train.compare_logits(runtime, graph, top_k)}
        values = [float(rep[k]) for k in PARITY_KEYS]
    else:
        link.send(runtime, rank + 1)
        link.send(graph, rank + 1)
        values = [0.0] * len(PARITY_KEYS)
    rep = dict(zip(PARITY_KEYS, from_last(link, stage, rank, values), strict=True))
    return {**rep, "tokens": int(rep["tokens"]), "top_k": int(rep["top_k"])}


def check_pipelined(cfg: TrainConfig) -> None:
    """Refuse a pipelined config the step cannot take (PIPELINE_REFUSED,
    vq-latent, whose code re-assignment is whole-model), naming them."""
    bad = [k for k, ok in PIPELINE_REFUSED.items() if getattr(cfg, k) != ok]
    if vq_train.Group.VQ_LATENT in cfg.groups:
        bad.append("vq-latent")
    if not cfg.pipeline_cuts:
        bad.append("no --pipeline-cut")
    if bad:
        raise DistillError(f"a pipelined run cannot take: {', '.join(bad)}")


def stage_of(model: nn.Module, cfg: TrainConfig, rank: int) -> Stage:
    """This rank's stage of the split at cfg.pipeline_cuts. Refuses an arch
    with its own stage forward (FamilyPlugin.stage_forward): the transport shapes a
    received hidden by the embedding and sends no tokens, and neither holds
    for one (qwen4_exp's hidden is hc streams wide, its PLE reads ids)."""
    mt = getattr(model, "model_type", None)
    if family.stage_forward(mt) is not None:
        raise DistillError(f"a pipelined run cannot take {mt}: its stage boundary "
                           "is not an embedding-shaped hidden")
    n = len(decoder_stack(model).layers)
    return stages(cfg.pipeline_cuts, n, decoder_path(model))[rank]


def hold(model: nn.Module, stage: Stage) -> int:
    """Read (evaluate) only the weights this stage runs, on a lazily loaded
    model: its layers, the embedding on the first stage, the final norm and
    head on the last. Every other tensor stays an unread lazy array, so a
    rank holds its own layers only -> the bytes read."""
    mine = [v for k, v in tree_flatten(model.parameters()) if stage.owns(k)]
    mx.eval(mine)
    return sum(v.nbytes for v in mine)


def coordinated(watchdog: Callable[[], None], link: Link) -> Callable[[], None]:
    """A step watchdog every rank calls between the same steps: each runs its
    own check, then they agree (`Link.any`), so when one rank's memory is
    under pressure every rank raises MemoryPressure at the same step
    boundary and checkpoints it, and none is left waiting in a recv. A
    thermal pause sleeps inside the check: the others wait in the collective
    for it, which is a pause, not a deadlock."""
    def check() -> None:
        why = ""
        try:
            watchdog()
        except memory.MemoryPressure as e:
            why = str(e)
        if link.any(bool(why)):
            raise memory.MemoryPressure(why or "another pipeline rank is under memory "
                                               "pressure")
    return check


class Pipelined:
    """distill_train's Strategy (and Resumable) for one rank of a pipeline:
    each step's batch split into microbatches of cfg.micro_rows rows,
    `stage_grads` over them, this stage's own Adam on the params it owns.
    The last stage relays the step's loss and the canaries' KLs back down
    the chain, so every rank logs, keeps best and stops on the same
    numbers."""

    code_log_ahead = 0

    def __init__(self, model: nn.Module, cfg: TrainConfig, init: dict[str, mx.array],
                 dtypes: dict, rank: int, link: Link) -> None:
        check_pipelined(cfg)
        self.model, self.cfg, self.dtypes = model, cfg, dtypes
        self.rank, self.link = rank, link
        self.stage = stage_of(model, cfg, rank)
        self.p = {k: v for k, v in init.items() if self.stage.owns(k)}
        self.opt = cfg.adam(self.p)
        self.step_no = 0

    def graph(self) -> contextlib.AbstractContextManager[None]:
        return vq_train.train_graph(self.model, self.cfg.grad_checkpoint,
                                    self.cfg.attn_chunk, self.cfg.scan_chunk)

    def _from_last(self, values: Sequence[float]) -> list[float]:
        return from_last(self.link, self.stage, self.rank, values)

    def step(self, batch: Batch) -> float:
        self.step_no += 1
        rows = batch[0].shape[0]
        micro = microbatches(batch, math.ceil(rows / max(1, self.cfg.micro_rows)))
        loss, grads = stage_grads(self.model, self.stage, self.rank, self.link, self.p,
                                  self.dtypes, micro, self.cfg.objective)
        self.p = optimizer_step(self.p, grads, self.opt, self.cfg, self.step_no)
        return self._from_last([loss or 0.0])[0]

    def latent_moved(self) -> float | None:
        return None

    def params(self) -> dict[str, mx.array]:
        return self.p

    def kept(self) -> dict[str, mx.array]:
        return self.p

    def opt_state(self) -> dict:
        return self.opt.state

    def codes(self) -> dict[str, mx.array]:
        return {}

    def restore(self, params: dict[str, mx.array], opt_state: dict, step: int,
                codes: dict[str, mx.array]) -> None:
        del codes               # none: vq-latent is refused (check_pipelined)
        self.p, self.opt.state, self.step_no = dict(params), opt_state, step

    def evaluate(self, canaries: Sequence[Targets], batch_size: int) -> list[float]:
        """Each canary's mean top-k KL through the chain: every stage but the
        last forwards each batch's hidden state, the last scores it."""
        apply_params(self.model, self.p, self.dtypes)
        embed = embedding(self.model)

        def forward(x: mx.array) -> mx.array:
            h = x if self.stage.first else self.link.recv_like(embed(x), self.rank - 1)
            return stage_forward(self.model, self.stage, h)
        if self.stage.last:
            return self._from_last([canary_kl(forward, t, batch_size) for t in canaries])
        for t in canaries:
            for s in range(0, len(t), batch_size):
                x = t.batch(range(s, min(s + batch_size, len(t))))[0]
                self.link.send(forward(x), self.rank + 1)
        return self._from_last([0.0] * len(canaries))


class StageCheckpointer(distill_train.WholeCheckpointer):
    """A stage sub-run's WholeCheckpointer whose resume is agreed across the
    ranks: the ranks checkpoint the same steps, but a kill (a crash on one
    rank ends every other, mlx.launch; a queue stop) lands between one
    rank's commit and the next's, so one stage can hold step s+1 and
    another s. Resumed apart, the ranks would draw different batches and
    train on each other's hiddens silently. Every rank takes the lowest
    committed step; a rank past it rolls back to that step's retained
    checkpoint (its newer checkpoints, snapshots and canary records
    dropped; to step 0, the run's start), or refuses when the checkpoint is
    gone or its best params are past the step."""

    def __init__(self, run: Path, strategy: distill_train.Resumable, keep: int, link: Link
                 ) -> None:
        super().__init__(run, strategy, keep)
        self.link = link

    def resume(self) -> distill_train.State:
        state = distill_train.State.read(self.run) or distill_train.State()
        agreed = int(min(self.link.gather(float(state.step))))
        if agreed < state.step:
            self._roll_back(state, agreed)
        return super().resume()

    def _roll_back(self, state: distill_train.State, step: int) -> None:
        """Commit `step` in place of state.step (super().resume then drops
        the newer checkpoints and loads this one)."""
        where = f"{self.run}: committed step {state.step}, another pipeline rank {step}"
        if step and step not in self._files():
            raise DistillError(f"{where}; its checkpoint is no longer kept, so the ranks "
                               f"cannot resume together; give a new --out")
        if state.best_step > step:
            raise DistillError(f"{where}; its best params are step {state.best_step}'s, "
                               f"which the ranks cannot re-reach together; give a new --out")
        for s in range(step + 1, state.step + 1):
            distill_train.snapshot(self.run, s).unlink(missing_ok=True)
        state.step, state.stopped, state.done = step, None, False
        state.canary = [c for c in state.canary if c[0] <= step]
        state.write(self.run)


def pipelined(model: nn.Module, cfg: TrainConfig, run: Path, rank: int, link: Link
              ) -> distill_train.Build:
    """distill_train.train's Build for this rank: `Pipelined` saved by a
    StageCheckpointer in its stage's own sub-run (stage_dir), which holds
    its params, Adam state, snapshots, best and final; export unions them
    (distill_train.tuned_params)."""
    def build(init: dict[str, mx.array], dtypes: dict
              ) -> tuple[Pipelined, StageCheckpointer]:
        s = Pipelined(model, cfg, init, dtypes, rank, link)
        return s, StageCheckpointer(run, s, cfg.keep_ckpts, link)
    return build


def stage_dir(run: Path, stage: Stage) -> Path:
    """Where a stage's sub-run lives under a pipelined run (STAGES_DIR)."""
    return Path(run) / distill_train.STAGES_DIR / f"{stage.lo}-{stage.hi}"
