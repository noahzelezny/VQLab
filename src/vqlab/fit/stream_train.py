"""Layer-streamed distillation: one training step of a model larger than
RAM, holding one decoder layer at a time.

WHY. A distill step holds every layer's decoded weights and gradients at
once (~151 GB on the 35B, measured 2026-10-21); the 397B, DeepSeek and GLM
are bigger than any box even at rest. The streamed scorers already walk
such models one layer at a time (core.source.mem_budget.stream_layers);
this is the same walk made trainable. Design and I/O budget: the lab
notebook's stream-train design note (2026-10-21).

THE STEP. Every decoder layer is a one-layer pipeline stage
(pipeline_train.Stage / stage_forward, the sliced-`layers` forward, so the
arch's own masks and norms run), and its weights live in a per-layer file:
  forward   for i < n-1: page layer i in, h[i+1] = layer_i(h[i]) for every
            microbatch, page it out. Only the boundary hiddens are kept.
  last      page layer n-1 in; loss = the distillation objective on its
            logits (distill_train.distill_loss), grads of its params and
            dL/dh.
  reverse   for i = n-1 .. 0: (layer n-1 is still in) recompute layer i
            from h[i] and take the vjp at dL/dh[i+1] -> its grads and
            dL/dh[i]; Adam on its own params with its own paged state;
            write the page for step+1; page it out.
Adam is elementwise, so per-layer optimizers equal one whole-model Adam;
the vjp chain is the whole graph's backward cut at layer boundaries.
selftest/stream_check.py proves the step equals the in-memory step bit for
bit (selftest distill check 5 on a tiny llama; `vqlab fit stream-check` on
an artifact). Two kernel-path traps make that need care; see
`_Pager.stage_fn` and `_Pager.traced`.

WHAT IS RESIDENT. Everything outside `layers` (embedding, final norm,
head): small next to the stack, and a tied head needs the embedding on the
last stage too. Their trainables belong to the first or last stage
(Stage.owns) and are paged with it.

WHAT IS PAGED. A layer's frozen weights are read from `layer_NNNN` (written
once by `unbundle`, keys relative to the layer; never rewritten). Its
trainables' fp32 masters and Adam moments are `page_NNNN_sSSSSSS`
(distill_train.pack_page format): read at step s, written at s+1, and the
step-s pages deleted only after state.json commits s+1, so a crash at any
point resumes from a whole step. The pages ARE the checkpoint.

The per-module math is vq_train's: the step runs inside `train_graph`, so a
fused backward that replaces its decode graph drops in unchanged.
"""
from __future__ import annotations

import contextlib
import gc
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.fit.distill_train import (
    Batch,
    accumulate,
    adam_step,
    apply_params,
    distill_loss,
    flat_trainable,
    pack_page,
    save_tensors,
    unpack_page,
)
from vqlab.fit.pipeline_train import Stage, stage_forward
from vqlab.fit.vq_train import DistillError, decoder_path, decoder_stack, traced_forward
from vqlab.util.fs import GIB, read_json, write_json_atomic

STATE = "state.json"


@dataclass(frozen=True)
class LayerStore:
    """A streamed run's directory: per-layer weights, per-layer pages, state."""
    root: Path

    def weights(self, i: int) -> Path:
        return self.root / f"layer_{i:04d}.safetensors"

    def page(self, i: int, step: int) -> Path:
        return self.root / f"page_{i:04d}_s{step:06d}.safetensors"

    def step(self) -> int:
        """The last committed step (0 for a fresh run)."""
        f = self.root / STATE
        return int(read_json(f)["step"]) if f.exists() else 0

    def commit(self, step: int) -> None:
        """Record `step` as whole, then drop the pages it superseded."""
        write_json_atomic(self.root / STATE, {"step": step})
        for p in self.root.glob(f"page_*_s{step - 1:06d}.safetensors"):
            p.unlink()


@contextlib.contextmanager
def _load_stream(cpu_stream: bool) -> Iterator[None]:
    """Where a weight read is bound (FINDINGS IV.1: at the read op's
    creation). Opt-in per family, as the streamed scorers' cpu_stream_load."""
    with mx.stream(mx.cpu) if cpu_stream else contextlib.nullcontext():
        yield


def release(layer: nn.Module, path: Path) -> None:
    """Point `layer` at fresh, unevaluated reads of its file: its resident
    arrays lose their last reference and return their memory."""
    layer.update(tree_unflatten(list(mx.load(str(path)).items())))
    gc.collect()
    mx.clear_cache()


def materialize(layer: nn.Module, path: Path, cpu_stream: bool) -> None:
    """Read `layer`'s weights from its file into memory."""
    with _load_stream(cpu_stream):
        w = mx.load(str(path))
        mx.eval(w)
    layer.update(tree_unflatten(list(w.items())))


def unbundle(model: nn.Module, store: LayerStore, cpu_stream: bool = False) -> None:
    """Write each decoder layer's parameters to its own file (keys relative
    to the layer, so a reload needs no sanitize or shard index) and leave
    the layer pointing at it, unevaluated. One layer resident at a time."""
    store.root.mkdir(parents=True, exist_ok=True)
    for i, layer in enumerate(decoder_stack(model).layers):
        with _load_stream(cpu_stream):
            w = dict(tree_flatten(layer.parameters()))
            mx.eval(w)
        save_tensors(store.weights(i), w)
        del w
        release(layer, store.weights(i))


class _Pager:
    """Pages one layer stage in and out: weights, fp32 masters, Adam state."""

    def __init__(self, model: nn.Module, store: LayerStore, step: int, lr: float,
                 cpu_stream: bool) -> None:
        self.model, self.store, self.step = model, store, step
        self.lr, self.cpu_stream = lr, cpu_stream
        self.layers = decoder_stack(model).layers
        self.n = len(self.layers)
        if self.n < 2:
            raise DistillError("streaming needs at least two decoder layers")
        flat = flat_trainable(model)
        self.dtypes = {k: v.dtype for k, v in flat.items()}
        path = decoder_path(model)
        self.keys = [[k for k in flat if Stage(i, i + 1, self.n, path).owns(k)]
                     for i in range(self.n)]
        self.path = path

    def stage(self, i: int) -> Stage:
        return Stage(i, i + 1, self.n, self.path)

    def page_in(self, i: int) -> tuple[dict[str, mx.array], optim.Optimizer]:
        """Layer i's weights in, its masters applied -> (masters, optimizer)."""
        materialize(self.layers[i], self.store.weights(i), self.cpu_stream)
        opt = optim.Adam(learning_rate=self.lr)
        page = self.store.page(i, self.step)
        if page.exists():
            params, opt.state = unpack_page(dict(mx.load(str(page))))
        elif self.step:
            raise DistillError(f"{page} is missing; the store is not at step "
                               f"{self.step}")
        else:
            flat = flat_trainable(self.model)
            params = {k: flat[k].astype(mx.float32) for k in self.keys[i]}
            opt.init(tree_unflatten(list(params.items())))
        apply_params(self.model, params, self.dtypes)
        mx.eval(params)
        return params, opt

    def page_out(self, i: int, params: dict[str, mx.array], grads: dict[str, mx.array],
                 opt: optim.Optimizer) -> dict[str, mx.array]:
        """Adam on layer i's params, its page for step+1 written, the layer
        released -> the updated masters."""
        new = adam_step(params, grads, opt) if params else params
        save_tensors(self.store.page(i, self.step + 1), pack_page(new, opt.state))
        release(self.layers[i], self.store.weights(i))
        return new

    def forward(self, st: Stage, keys: list[str], *v: mx.array) -> mx.array:
        """Stage `st` on input v[-1] with its params v[:len(keys)] applied
        (the function every grad transform here differentiates)."""
        apply_params(self.model, dict(zip(keys, v[:len(keys)], strict=True)),
                     self.dtypes)
        return stage_forward(self.model, st, v[-1])

    def stage_fn(self, st: Stage, params: dict[str, mx.array], x: mx.array
                 ) -> tuple[list[str], list[mx.array], Callable[..., mx.array]]:
        """(param keys, the differentiated primals: the params, then x unless
        x is the first stage's tokens, and f(primals, x) -> the stage's
        output). x always rides along as a non-differentiated ARGUMENT of
        the grad transform, never a closure (vq_train.traced_forward says
        why)."""
        keys = list(params)
        prim = [params[k] for k in keys] + ([] if st.first else [x])

        def f(v: list[mx.array], x: mx.array) -> mx.array:
            return self.forward(st, keys, *v[:len(keys)], x if st.first else v[-1])
        return keys, prim, f

    def traced(self, st: Stage, params: dict[str, mx.array], x: mx.array) -> mx.array:
        """The stage's output computed under the same grad transform the
        backward recomputes it in (vq_train.traced_forward), so the stored
        boundary is the one the recompute reproduces."""
        _, prim, f = self.stage_fn(st, params, x)
        return traced_forward(f, prim, x)

    def vjp(self, st: Stage, params: dict[str, mx.array], x: mx.array, ct: mx.array
            ) -> tuple[list[str], list[mx.array]]:
        """Recompute the stage from x and pull `ct` back -> (param keys,
        gradients of the primals). grad of sum(out * ct) is the vjp at ct
        exactly (its cotangent at out is ones * ct), taken in the same
        transform, with x an argument, as `traced`."""
        keys, prim, f = self.stage_fn(st, params, x)
        if not prim:
            return keys, []
        g = mx.grad(lambda v, x: mx.sum(f(v, x) * ct))(prim, x)
        return keys, g


def _forward_sweep(pager: _Pager, micro: Sequence[Batch]) -> list[list[mx.array]]:
    """Layers 0..n-2 paged through once -> the boundary hiddens: hs[i] is
    layer i's input per microbatch (hs[0] the tokens)."""
    hs: list[list[mx.array]] = [[m[0] for m in micro]]
    for i in range(pager.n - 1):
        params, _ = pager.page_in(i)
        hs.append([pager.traced(pager.stage(i), params, x) for x in hs[-1]])
        mx.eval(hs[-1])
        release(pager.layers[i], pager.store.weights(i))
    return hs


def _last_layer(pager: _Pager, hs: list[mx.array], micro: Sequence[Batch],
                temperature: float, grads_out: dict[str, mx.array] | None
                ) -> tuple[float, list[mx.array]]:
    """The last layer: loss, its own update, and dL/dh at its input ->
    (batch loss, cotangent per microbatch)."""
    i = pager.n - 1
    params, opt = pager.page_in(i)
    keys, total = list(params), sum(m[0].shape[0] for m in micro)

    def loss_fn(p: dict[str, mx.array], h: mx.array, t_idx: mx.array, t_lp: mx.array):
        logits = pager.forward(pager.stage(i), keys, *[p[k] for k in keys], h)
        return distill_loss(logits, t_idx, t_lp, temperature)
    vg = mx.value_and_grad(loss_fn, argnums=(0, 1))
    acc: dict[str, mx.array] = {}
    cts, loss = [], 0.0
    for h, (rows, t_idx, t_lp) in zip(hs, micro, strict=True):
        lv, (g, dh) = vg(params, h, t_idx, t_lp)
        w = rows.shape[0] / total
        accumulate(acc, g, w)
        mx.eval(dh)
        cts.append(dh)
        loss += w * float(lv.item())
    _finish(pager, i, params, acc, opt, grads_out)
    return loss, cts


def _reverse_sweep(pager: _Pager, hs: list[list[mx.array]], cts: list[mx.array],
                   micro: Sequence[Batch],
                   grads_out: dict[str, mx.array] | None) -> None:
    """Layers n-2..0: recompute each from its stored input, vjp at the
    incoming cotangent, update, page out; the cotangent walks down."""
    total = sum(m[0].shape[0] for m in micro)
    for i in range(pager.n - 2, -1, -1):
        params, opt = pager.page_in(i)
        st = pager.stage(i)
        acc: dict[str, mx.array] = {}
        nxt = []
        for x, ct, (rows, _, _) in zip(hs[i], cts, micro, strict=True):
            keys, g = pager.vjp(st, params, x, ct)
            if not g:
                continue
            accumulate(acc, dict(zip(keys, g[:len(keys)], strict=True)),
                       rows.shape[0] / total)
            if not st.first:
                nxt.append(g[-1])
        mx.eval(nxt)
        cts = nxt
        hs[i + 1] = []
        _finish(pager, i, params, acc, opt, grads_out)


def stream_step(model: nn.Module, store: LayerStore, micro: Sequence[Batch],
                temperature: float, lr: float, cpu_stream: bool = False,
                grads_out: dict[str, mx.array] | None = None,
                log: Callable[..., None] = print) -> float:
    """One streamed training step at the store's committed step -> the
    batch loss. Commits step+1. `grads_out` collects every gradient (the
    check's evidence; a real run leaves it None)."""
    pager = _Pager(model, store, store.step(), lr, cpu_stream)
    t0 = time.time()
    hs = _forward_sweep(pager, micro)
    loss, cts = _last_layer(pager, hs[-1], micro, temperature, grads_out)
    _reverse_sweep(pager, hs, cts, micro, grads_out)
    store.commit(pager.step + 1)
    log(f"step {pager.step + 1}: loss {loss:.6f}, {pager.n} layers streamed in "
        f"{time.time() - t0:.1f}s, peak {mx.get_peak_memory() / GIB:.2f} GiB")
    return loss


def _finish(pager: _Pager, i: int, params: dict[str, mx.array],
            acc: dict[str, mx.array], opt: optim.Optimizer,
            grads_out: dict[str, mx.array] | None) -> None:
    """Layer i's gradients (zeros for a param no microbatch reached) through
    its Adam and out to its page."""
    grads = {k: acc.get(k, mx.zeros_like(v)) for k, v in params.items()}
    if grads_out is not None:
        grads_out.update(grads)
    pager.page_out(i, params, grads, opt)


def read_params(store: LayerStore, n_layers: int) -> dict[str, mx.array]:
    """Every layer's fp32 masters at the committed step: the tuned tensors
    `fit distill export` merges into the artifact."""
    step = store.step()
    out: dict[str, mx.array] = {}
    for i in range(n_layers):
        out.update(unpack_page(dict(mx.load(str(store.page(i, step)))))[0])
    return out
