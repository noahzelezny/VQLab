"""Layer-streamed distillation: one training step of a model larger than
RAM, holding one decoder layer at a time.

WHY. A distill step holds every layer's decoded weights and gradients at
once (~151 GB on the 35B, measured 2026-10-21); the 397B, DeepSeek and GLM
are bigger than any box even at rest. The streamed scorers already walk
such models one layer at a time (core.source.mem_budget.stream_layers);
this is the same walk made trainable. Design and I/O budget:
lab/docs/STREAM-TRAIN-DESIGN-2026-10-21.md.

THE STEP. Every decoder layer is a one-layer pipeline stage
(pipeline_train.Stage / stage_forward, the sliced-`layers` forward, so the
arch's own masks and norms run), and its weights live in a per-layer file:
  forward   for i < n-1: page layer i in, h[i+1] = layer_i(h[i]) for every
            microbatch, page it out. Only the boundary hiddens are kept.
  last      page layer n-1 in; loss = tempered top-k KL on its logits
            (topk_cache.topk_kl_tempered), grads of its params and dL/dh.
  reverse   for i = n-1 .. 0: (layer n-1 is still in) recompute layer i
            from h[i] and take the vjp at dL/dh[i+1] -> its grads and
            dL/dh[i]; Adam on its own params with its own paged state;
            write the page for step+1; page it out.
Adam is elementwise, so per-layer optimizers equal one whole-model Adam;
the vjp chain is the whole graph's backward cut at layer boundaries.
`compare` proves the step equals the in-memory step bit for bit (selftest
distill_checks check 5 on a tiny llama; `vqlab fit stream-check` on an
artifact). Two kernel-path traps make that need care; see `_Pager.stage_fn`
and `_Pager.traced`.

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

import argparse
import contextlib
import gc
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.core.source import topk_cache
from vqlab.fit import distill_train, vq_train
from vqlab.fit.pipeline_train import (
    Batch,
    Stage,
    accumulate,
    adam_step,
    decoder_stack,
    stage_forward,
    whole_step,
)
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
        distill_train.save_tensors(store.weights(i), w)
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
        flat = distill_train.flat_trainable(model)
        self.dtypes = {k: v.dtype for k, v in flat.items()}
        self.keys = [[k for k in flat if Stage(i, i + 1, self.n).owns(k)]
                     for i in range(self.n)]

    def stage(self, i: int) -> Stage:
        return Stage(i, i + 1, self.n)

    def page_in(self, i: int) -> tuple[dict[str, mx.array], optim.Optimizer]:
        """Layer i's weights in, its masters applied -> (masters, optimizer)."""
        materialize(self.layers[i], self.store.weights(i), self.cpu_stream)
        opt = optim.Adam(learning_rate=self.lr)
        page = self.store.page(i, self.step)
        if page.exists():
            params, opt.state = distill_train.unpack_page(dict(mx.load(str(page))))
        elif self.step:
            raise SystemExit(f"REFUSED: {page} is missing; the store is not at step {self.step}")
        else:
            flat = distill_train.flat_trainable(self.model)
            params = {k: flat[k].astype(mx.float32) for k in self.keys[i]}
            opt.init(tree_unflatten(list(params.items())))
        distill_train.apply_params(self.model, params, self.dtypes)
        mx.eval(params)
        return params, opt

    def page_out(self, i: int, params: dict[str, mx.array], grads: dict[str, mx.array],
                 opt: optim.Optimizer) -> dict[str, mx.array]:
        """Adam on layer i's params, its page for step+1 written, the layer
        released -> the updated masters."""
        new = adam_step(params, grads, opt) if params else params
        distill_train.save_tensors(self.store.page(i, self.step + 1),
                                   distill_train.pack_page(new, opt))
        release(self.layers[i], self.store.weights(i))
        return new

    def forward(self, st: Stage, keys: list[str], *v: mx.array) -> mx.array:
        """Stage `st` on input v[-1] with its params v[:len(keys)] applied
        (the function every grad transform here differentiates)."""
        distill_train.apply_params(self.model, dict(zip(keys, v[:len(keys)], strict=True)),
                                   self.dtypes)
        return stage_forward(self.model, st, v[-1])

    def stage_fn(self, st: Stage, params: dict[str, mx.array], x: mx.array
                 ) -> tuple[list[str], list[mx.array], Callable[..., mx.array]]:
        """(param keys, the differentiated primals: the params, then x unless
        x is the first stage's tokens, and f(primals, x) -> the stage's
        output). x always rides along as a non-differentiated ARGUMENT of
        the grad transform, never a closure: whole_step passes the tokens
        that way, and mlx traces an argument, which moves layer 0's fast
        kernels onto their traced path (Qwen3.5-2B, tokens closed over: a
        second microbatch's loss 0.043964 vs 0.043832 whole)."""
        keys = list(params)
        prim = [params[k] for k in keys] + ([] if st.first else [x])

        def f(v: list[mx.array], x: mx.array) -> mx.array:
            return self.forward(st, keys, *v[:len(keys)], x if st.first else v[-1])
        return keys, prim, f

    def traced(self, st: Stage, params: dict[str, mx.array], x: mx.array) -> mx.array:
        """The stage's output computed under the same grad transform the
        backward recomputes it in (the aux output of a value_and_grad whose
        gradient is never evaluated). mx.fast sdpa runs its fused kernel
        only outside one, so a plain forward stores a boundary the
        recompute does not reproduce (Qwen3.5-2B: loss 0.034538 vs 0.034620,
        13% worst grad error)."""
        _, prim, f = self.stage_fn(st, params, x)
        if not prim:
            return stage_forward(self.model, st, x)

        def with_aux(v: list[mx.array], x: mx.array) -> tuple[mx.array, mx.array]:
            out = f(v, x)
            return mx.sum(out), out
        (_, out), _ = mx.value_and_grad(with_aux)(prim, x)
        return out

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
        return mx.mean(topk_cache.topk_kl_tempered(logits, t_idx, t_lp, temperature))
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
                   micro: Sequence[Batch], grads_out: dict[str, mx.array] | None) -> None:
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
    compare's evidence; a real run leaves it None)."""
    pager = _Pager(model, store, store.step(), lr, cpu_stream)
    if pager.n < 2:
        raise SystemExit("REFUSED: streaming needs at least two decoder layers")
    t0 = time.time()
    hs = _forward_sweep(pager, micro)
    loss, cts = _last_layer(pager, hs[-1], micro, temperature, grads_out)
    _reverse_sweep(pager, hs, cts, micro, grads_out)
    store.commit(pager.step + 1)
    log(f"step {pager.step + 1}: loss {loss:.6f}, {pager.n} layers streamed in "
        f"{time.time() - t0:.1f}s, peak {mx.get_peak_memory() / GIB:.2f} GiB")
    return loss


def _finish(pager: _Pager, i: int, params: dict[str, mx.array], acc: dict[str, mx.array],
            opt: optim.Optimizer, grads_out: dict[str, mx.array] | None) -> None:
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
        out.update(distill_train.unpack_page(dict(mx.load(str(store.page(i, step)))))[0])
    return out


# ----------------------------------------------------------------- check
@dataclass(frozen=True)
class Parity:
    """Streamed step vs the same step whole."""
    loss: float
    ref_loss: float
    grad_err: float      # max over tensors of max|g - g_ref| / max|g_ref|
    param_diff: float    # max |post-Adam param difference|

    @property
    def exact(self) -> bool:
        return self.grad_err == 0.0 and self.param_diff == 0.0 and self.loss == self.ref_loss


def compare(model: nn.Module, micro: Sequence[Batch], temperature: float, lr: float,
            root: Path, cpu_stream: bool = False,
            log: Callable[..., None] = print) -> Parity:
    """The in-memory step first (whole_step + one whole-model Adam), then the
    model unbundled into `root` and the same step streamed; the two compared."""
    with vq_train.train_graph(model, checkpoint_layers=False):
        ref_loss, ref_g = whole_step(model, micro, temperature)
        mx.eval(ref_g)
        init = {k: v.astype(mx.float32) for k, v in distill_train.flat_trainable(model).items()}
        opt = optim.Adam(learning_rate=lr)
        opt.init(tree_unflatten(list(init.items())))
        ref_p = adam_step(init, ref_g, opt)
        whole_peak = mx.get_peak_memory()
        del opt
        store = LayerStore(root)
        unbundle(model, store, cpu_stream)
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        grads: dict[str, mx.array] = {}
        loss = stream_step(model, store, micro, temperature, lr, cpu_stream, grads, log)
    stream_peak = mx.get_peak_memory()
    params = read_params(store, len(decoder_stack(model).layers))
    if set(grads) != set(ref_g):
        raise SystemExit(f"FAIL: streamed {len(grads)} grads, whole {len(ref_g)}")
    gerr = max(float(mx.max(mx.abs(grads[k] - ref_g[k])).item())
               / max(float(mx.max(mx.abs(ref_g[k])).item()), 1e-30) for k in ref_g)
    perr = max(float(mx.max(mx.abs(params[k] - ref_p[k])).item()) for k in ref_p)
    log(f"{len(ref_g)} trainable tensors; loss {loss:.8f} streamed vs {ref_loss:.8f} whole; "
        f"max rel grad err {gerr:.2e}; max post-Adam param diff {perr:.2e}; "
        f"peak {stream_peak / GIB:.2f} GiB streamed vs {whole_peak / GIB:.2f} GiB whole")
    return Parity(loss, ref_loss, gerr, perr)


def artifact_batch(artifact: Path, targets: Path, rows: int, seq: int, n_micro: int,
                   groups: frozenset[vq_train.Group]) -> tuple[nn.Module, list[Batch]]:
    """A real artifact loaded lazily (nothing read until a layer is paged
    in) and microbatches from a `fit distill targets` cache."""
    from vqlab.family.model_loader import load_artifact
    model, _ = load_artifact(artifact, lazy=True)
    if not vq_train.unfreeze(model, groups):
        raise SystemExit("REFUSED: the selected groups match no parameter in this model")
    t = distill_train.Targets.load(targets, rows)
    toks = mx.array(t.tokens[:, :seq])
    idx, lp = t.indices[:, :seq], t.logprobs[:, :seq]
    step = max(1, len(t.tokens) // n_micro)
    return model, [(toks[s:s + step], idx[s:s + step], lp[s:s + step])
                   for s in range(0, len(t.tokens), step)]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="vqlab fit stream-check",
        description="one layer-streamed distill step of a real artifact (layers paged from "
                    "disk one at a time, under the configured scratch) vs the same step in "
                    "memory: loss, every gradient and the post-Adam params, with both peaks. "
                    "`--selftest` runs it on the tiny synthetic VQ llama instead (CPU)")
    ap.add_argument("--artifact", type=Path, required=True)
    ap.add_argument("--targets", type=Path, required=True,
                    help="its `fit distill targets` cache")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--micro", type=int, default=1, help="microbatches per step")
    ap.add_argument("--train", default="codebooks,scales", help="trainable groups")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--cpu-stream-load", action="store_true",
                    help="bind layer reads to the CPU stream (FINDINGS IV.1; per family)")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (default GPU)")
    a = ap.parse_args(argv)
    if a.cpu:
        mx.set_default_device(mx.cpu)
    from vqlab import config
    model, micro = artifact_batch(a.artifact, a.targets, a.rows, a.seq, a.micro,
                                  vq_train.parse_groups(a.train))
    with tempfile.TemporaryDirectory(prefix="stream-check-", dir=config.scratch()) as root:
        res = compare(model, micro, a.temperature, a.lr, Path(root), a.cpu_stream_load)
    print("PASS: bit-exact" if res.exact else "DIFFERS (see the errors above)")
    return 0 if res.exact else 1


if __name__ == "__main__":
    sys.exit(main())
