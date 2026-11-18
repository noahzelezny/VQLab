"""Layer-streamed distillation: one training step holding one decoder
layer's activations (and, in disk mode, one layer's weights) at a time.

WHY. A distill step holds every layer's decoded weights and gradients at
once (~151 GB on the 35B, measured 2026-10-21); the 397B, DeepSeek and GLM
are bigger than any box even at rest. The streamed scorers already walk
such models one layer at a time (core.source.mem_budget.stream_layers);
this is the same walk made trainable. Design and I/O budget: the lab
notebook's stream-train design note (2026-10-21).

THE STEP. Every decoder layer is a one-layer pipeline stage
(pipeline_train.Stage / stage_forward, the sliced-`layers` forward, so the
arch's own masks and norms run):
  forward   for i < n-1: layer i in, h[i+1] = layer_i(h[i]) for every
            microbatch, layer i out. Only the boundary hiddens are kept.
  last      layer n-1 in; loss = the distillation objective on its logits
            (distill_train.Objective), grads of its params and dL/dh.
  reverse   for i = n-1 .. 0: (layer n-1 is still in) recompute layer i
            from h[i] and take the vjp at dL/dh[i+1] -> its grads and
            dL/dh[i]; Adam on its own params with its own state; keep the
            result for step+1; layer i out.
Adam is elementwise, so per-layer optimizers equal one whole-model Adam;
the vjp chain is the whole graph's backward cut at layer boundaries.
selftest/stream_check.py proves the step equals the in-memory step bit for
bit on the CPU (selftest distill check 5 on a tiny llama; `vqlab fit
stream-check` on an artifact). On the GPU the codebook gradient's float32
scatter-add has no fixed order, so two runs of ANY mode differ there by
rounding; scales-only training stays bit-exact. Two kernel-path traps make
the recompute need care; see `Pager.stage_fn` and vq_train.traced_forward.

TWO PAGE STORES (`Pages`). What sits between steps is each layer's frozen
weights, its trainables' fp32 masters and its Adam moments:
  resident  `HeldPages`: the weights stay loaded, masters and Adam are held
            in memory. One layer's activations are alive instead of the
            whole step's graph, so full-length rows fit where the in-memory
            step does not (the 35B at 4096 tokens: 45 GiB peak against ~151
            GB). Checkpointed like the in-memory run (WholeCheckpointer).
  disk      `DiskPages`: the weights are read from the ARTIFACT'S OWN SHARDS
            (Artifact.index, lazy mx.load) and released after use, for a
            model larger than RAM; before the first step every layer is
            checked bit-equal against the lazily loaded model and the run
            refused otherwise (a loader that transforms a tensor would
            train the wrong numbers). Masters and Adam are per-layer files
            `page_NNNN_sSSSSSS` (distill_train.pack_page format; under
            `--page-dir`, else `<run>/pages`): read at
            step s, written at s+1, the step-s pages deleted only after
            state.json commits s+1 (`PageCheckpointer`), so a crash at any
            point resumes from a whole step. The pages ARE the checkpoint.
            A run with no latents and a small trained state (adapters,
            scales: `distill_train.pages_held`) holds its masters and Adam
            in memory instead and writes the pages only at a `--ckpt-every`
            step (`hold`): paging it
            every step rewrote ~0.3 GB a step for nothing (the 35B's LoRA
            run, 77 GB over 300 steps).

CODE SWITCHING (vq-latent). A layer's latents are trainables like any other,
so they live in its page with their Adam moments; the codes its forward
runs live there too (`c:` tensors), so both sweeps of a step and a resumed
step run the same codes. Codes for step s+1 are re-chosen at layer i's
page-out of step s (from the masters just updated: what the in-memory step
re-assigns from at the start of s+1) when s+1 is a `--reassign-every`
step, else carried; a resident checkpoint keeps them too (`c:` tensors in
WholeCheckpointer's file), so a resume between re-assignments runs the
codes it stopped on; a page without codes (step 0, a checkpoint written
before codes were kept) has them chosen at page-in. Disk mode never holds
more than one layer's latents: `init_latents(defer=True)` leaves every
latent empty, the step-0
page-in fills a layer's from `vq_train.latent_source`, page-out empties
it again, the forward sweep reads only the codes (a latent is not an input
of the forward, so its lazy read is never evaluated there), and a
snapshot keeps each latent as its exportable form, the argmin codes stored
as the base stores them (`Pager.params`, in every mode), never the latent.
A stateless `--latent-opt` keeps no moments in the page, and
distill_train's write guard refuses disk mode's per-step page rewrite once
it exceeds the run's write budget.

THE LOOP is distill_train's: `Streamed` is its Strategy, `streamed` the
Build `fit distill train --stream {resident,disk}` hands it. Canaries,
snapshots, best/final and the run record are the loop's, whatever the mode.
`--anchor` sums over every layer's params at once and is refused here. The
per-module math is vq_train's: the step runs inside `train_graph`, so a
fused backward that replaces its decode graph drops in unchanged.
"""
from __future__ import annotations

import contextlib
import functools
import gc
import json
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Protocol

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.core.artifacts.artifact import Artifact
from vqlab.core.source import topk_cache
from vqlab.fit import vq_train
from vqlab.fit.distill_train import (
    CODE_LOG,
    RUN_JSON,
    Batch,
    Build,
    Checkpointer,
    Objective,
    State,
    Strategy,
    TrainConfig,
    WholeCheckpointer,
    accumulate,
    apply_params,
    canary_kl,
    mean_kl,
    microbatches,
    moved_fraction,
    optimizer_step,
    pack_page,
    pages_held,
    save_tensors,
    shares,
    split_head_grads,
    unpack_codes,
    unpack_page,
)
from vqlab.fit.pipeline_train import Stage, head_stage, stage_forward
from vqlab.fit.targets import Targets
from vqlab.fit.vq_train import (
    DistillError,
    decoder_path,
    decoder_stack,
    layer_index,
    traced_forward,
    train_graph,
)
from vqlab.runtime import vq_switch
from vqlab.util.fs import read_json

STREAM_MODES = ("resident", "disk")
PAGE_DIR = "pages"
# masters (fp32; a latent in its own dtype), Adam state tree, the codes each
# latent module's forward runs
LayerState = tuple[dict[str, mx.array], dict, dict[str, mx.array]]


class Pages(Protocol):
    """Where one layer's frozen weights and trainable state live between
    steps."""

    resident: bool    # the whole model stays loaded (a canary runs it whole)

    def weights_in(self, i: int) -> None: ...

    def weights_out(self, i: int) -> None: ...

    def read(self, i: int, step: int) -> LayerState | None: ...

    def write(self, i: int, step: int, state: LayerState) -> None: ...


class HeldPages:
    """Resident mode: weights stay loaded; each layer's masters and Adam are
    held in memory (one entry per layer, the step is implied)."""
    resident = True

    def __init__(self) -> None:
        self.held: dict[int, LayerState] = {}

    def weights_in(self, _i: int) -> None:
        return None

    def weights_out(self, _i: int) -> None:
        return None

    def read(self, i: int, _step: int) -> LayerState | None:
        return self.held.get(i)

    def write(self, i: int, _step: int, state: LayerState) -> None:
        self.held[i] = state


@contextlib.contextmanager
def _load_stream(cpu_stream: bool) -> Iterator[None]:
    """Where a weight read is bound (FINDINGS IV.1: at the read op's
    creation). Opt-in per family, as the streamed scorers' cpu_stream_load."""
    with mx.stream(mx.cpu) if cpu_stream else contextlib.nullcontext():
        yield


def page_root(run: Path, page_dir: str = "") -> Path:
    """Where a disk-mode run keeps its pages: `page_dir` (`--page-dir`, a
    faster disk than the run's) or `<run>/pages`."""
    return Path(page_dir) if page_dir else Path(run) / PAGE_DIR


def page_file(root: Path, i: int, step: int) -> Path:
    """Layer i's masters and Adam state at `step` (distill_train.pack_page)."""
    return Path(root) / f"page_{i:04d}_s{step:06d}.safetensors"


def pages_at(root: Path, step: int) -> list[Path]:
    """Every layer's page file at `step` that exists."""
    return sorted(Path(root).glob(f"page_*_s{step:06d}.safetensors"))


class DiskPages:
    """Disk mode: a layer's frozen weights come from the artifact's own
    shards, its masters and Adam from per-layer page files under `root`."""
    resident = False

    def __init__(self, model: nn.Module, artifact: Path, root: Path,
                 cpu_stream: bool = False, hold: bool = False) -> None:
        self.root, self.cpu_stream, self.hold = Path(root), cpu_stream, hold
        # hold: layer -> (step, state) written since the last flush
        self.held: dict[int, tuple[int, LayerState]] = {}
        self.layers = decoder_stack(model).layers
        art = Artifact.open(artifact)
        path = decoder_path(model)
        # per layer: artifact key -> shard path
        self.tensors: list[dict[str, Path]] = [{} for _ in self.layers]
        # the model's own name of each stored tensor (a LoRA wrapper moves
        # its base under `.lora_base`: vq_train.artifact_key)
        self.names = [{vq_train.artifact_key(k): k
                       for k, _ in tree_flatten(layer.parameters())}
                      for layer in self.layers]
        for key, shard in art.index.items():
            i = layer_index(path, key)
            if i is not None and i < len(self.layers):
                self.tensors[i][key] = art.dir / shard
        # a skip-zero base's row-table modules (docs/SKIPZERO.md): the
        # runtime's own conversion turns their sz_ tensors into what it loads
        self.skipzero = (art.config.get("vq_skipzero") or {}).get("modules", {})
        self.root.mkdir(parents=True, exist_ok=True)

    def _reads(self, i: int) -> dict[str, mx.array]:
        """Lazy reads of layer i's tensors by the model's names (by the LINK
        path: a hub snapshot's realpath is an extension-less blob mx.load
        cannot infer); a skip-zero module's sz_ tensors as the runtime loads
        them (`vq_switch.skipzero_weights`: its codes and scales are the
        shard's bytes, its row table derived from the row mask)."""
        by_shard: dict[Path, list[str]] = {}
        for key, shard in self.tensors[i].items():
            by_shard.setdefault(shard, []).append(key)
        out: dict[str, mx.array] = {}
        with _load_stream(self.cpu_stream):
            for shard, keys in by_shard.items():
                loaded = mx.load(str(shard))
                out.update({key: loaded[key] for key in keys})
            out = vq_switch.skipzero_weights(out, self.skipzero)
        names, cut = self.names[i], f".layers.{i}."
        rels = {key: key.split(cut, 1)[1] for key in out}
        return {names.get(rels[key], rels[key]): v for key, v in out.items()}

    def verify(self) -> None:
        """Every layer's shard tensors equal what the loader gave the model,
        key for key and bit for bit; then the model's copies are released.
        Raises DistillError on any difference: a sanitize() rename or a
        transformed value would train numbers the shards do not hold."""
        for i, layer in enumerate(self.layers):
            loaded = {k: v for k, v in tree_flatten(layer.parameters())
                      if not vq_train.is_unstored(k)}
            reads = self._reads(i)
            if set(loaded) != set(reads):
                odd = sorted(set(loaded) ^ set(reads))[:3]
                raise DistillError(f"layer {i}: the loader's tensors differ from the "
                                   f"shards' ({odd} ...); disk mode cannot page this "
                                   f"model, use --stream resident")
            mx.eval(loaded, reads)
            for k, v in loaded.items():
                r = reads[k]
                if (v.shape, v.dtype) != (r.shape, r.dtype) or not mx.array_equal(v, r):
                    raise DistillError(f"layer {i}: {k} as loaded differs from the "
                                       f"shard's bytes (the loader transforms it); "
                                       f"disk mode cannot page this model, use "
                                       f"--stream resident")
            del loaded, reads
            self.weights_out(i)

    def weights_in(self, i: int) -> None:
        reads = self._reads(i)
        mx.eval(reads)
        self.layers[i].update(tree_unflatten(list(reads.items())))

    def weights_out(self, i: int) -> None:
        """Point the layer at fresh, unevaluated reads: its resident arrays
        lose their last reference and return their memory."""
        self.layers[i].update(tree_unflatten(list(self._reads(i).items())))
        vq_train.release_latents(self.layers[i])
        vq_train.release_stages(self.layers[i])
        gc.collect()
        mx.clear_cache()

    def read(self, i: int, step: int) -> LayerState | None:
        if i in self.held and self.held[i][0] == step:
            return self.held[i][1]
        f = page_file(self.root, i, step)
        if not f.exists():
            return None
        tensors = dict(mx.load(str(f)))
        return (*unpack_page(tensors), unpack_codes(tensors))

    def write(self, i: int, step: int, state: LayerState) -> None:
        if self.hold:
            self.held[i] = (step, state)
        else:
            save_tensors(page_file(self.root, i, step), pack_page(*state))

    def flush(self, step: int) -> None:
        """Write every held layer's state at `step` as its page (a no-op
        unless `hold`); a held state of another step is refused, since it
        would commit a torn checkpoint, as would a layer missing."""
        if self.hold and len(self.held) != len(self.layers):
            raise DistillError(f"{len(self.held)} of {len(self.layers)} layers held at "
                               f"step {step}: the checkpoint would be torn")
        for i, (at, _) in sorted(self.held.items()):
            if at != step:
                raise DistillError(f"layer {i} holds step {at}, not {step}: "
                                   f"the checkpoint would be torn")
        for i, (_, state) in sorted(self.held.items()):
            save_tensors(page_file(self.root, i, step), pack_page(*state))


class SnapshotPages:
    """Disk-mode weights (a DiskPages) with no page store: a layer's params
    are always the Pager's initial values at step 0, which `fit distill
    eval` sets to the snapshot it scores. Reads none, writes none."""
    resident = False

    def __init__(self, disk: DiskPages) -> None:
        self.disk = disk

    def weights_in(self, i: int) -> None:
        self.disk.weights_in(i)

    def weights_out(self, i: int) -> None:
        self.disk.weights_out(i)

    def read(self, _i: int, _step: int) -> LayerState | None:
        return None

    def write(self, i: int, step: int, _state: LayerState) -> None:
        raise DistillError(f"snapshot pages are read-only (layer {i}, step {step})")


class Pager:
    """Pages one layer stage in and out of `Pages`: weights, fp32 masters,
    Adam state, a latent module's codes; fresh masters from the run's
    initial values when a layer has no state yet at step 0 (a latent, which
    the initial values never hold, from `latent_start`, module path -> its
    initial latent: the model's own latent unless deferred)."""

    def __init__(self, model: nn.Module, pages: Pages, cfg: TrainConfig,
                 init: dict[str, mx.array], dtypes: dict,
                 latent_start: Callable[[str], mx.array] | None = None) -> None:
        self.model, self.pages, self.cfg, self.step = model, pages, cfg, 0
        self.init, self.dtypes = init, dtypes
        modules = dict(model.named_modules())
        self.latent_start = latent_start or (lambda name: modules[name][vq_train.LATENT])
        # (1-based step the codes serve, code_record) per re-assignment this step
        self.code_log: list[tuple[int, dict]] = []
        self.moved = [0, 0]     # this step's latent elements changed / total
        self.layers = decoder_stack(model).layers
        self.n = len(self.layers)
        if self.n < 2:
            raise DistillError("streaming needs at least two decoder layers")
        self.path = decoder_path(model)
        self.keys = [[k for k in dtypes if self.stage(i).owns(k)]
                     for i in range(self.n)]

    def stage(self, i: int) -> Stage:
        return Stage(i, i + 1, self.n, self.path)

    def state(self, i: int) -> tuple[dict[str, mx.array], optim.Optimizer, dict]:
        """Layer i's (masters, Adam, codes) at this step: its page, or fresh
        from the run's initial values at step 0 (no codes yet); missing
        later is refused. A deferred latent (disk mode) starts from
        `latent_start`, which needs the layer's weights paged in."""
        got = self.pages.read(i, self.step)
        if got is not None:
            params, opt = got[0], self.cfg.adam(got[0])
            opt.state = got[1]
            return params, opt, got[2]
        if self.step:
            raise DistillError(f"layer {i} has no page at step {self.step}; the run "
                               f"dir is not at the step its state.json records")
        params = {k: self.init[k] if k in self.init else self.latent_start(k.rsplit(".", 1)[0])
                  for k in self.keys[i]}
        return params, self.cfg.adam(params), {}

    def latents(self, i: int) -> list[tuple[str, nn.Module]]:
        """(model path, module) of layer i's latent modules."""
        return [(f"{self.path}.layers.{i}.{name}", m)
                for name, m in vq_train.latent_modules(self.layers[i])]

    def _bind(self, i: int, codes: dict[str, mx.array], log: bool) -> dict[str, mx.array]:
        """Layer i's latent modules (masters applied) given the codes their
        forward runs: the page's, else re-chosen now from the masters (step
        0, a checkpoint that kept no codes), logged under this step when `log`."""
        out = {}
        for path, m in self.latents(i):
            if path in codes:
                vq_train.bind_codes(m, codes[path])
            else:
                base = vq_train.unpacked_codes(m.codes, vq_train.module_spec(m))
                vq_train.bind_codes(m, base)
            out[path] = codes.get(path)
        if any(v is None for v in out.values()):
            rec = vq_train.reassign_codes(self.layers[i])
            if log:
                self.code_log.append((self.step + 1, rec))
            out = {path: vq_train.bound_codes(m) for path, m in self.latents(i)}
        return out

    def page_in(self, i: int, log: bool = False
                ) -> tuple[dict[str, mx.array], optim.Optimizer, dict[str, mx.array]]:
        """Layer i's weights in, its masters applied, its latent modules'
        codes bound -> (masters, optimizer, codes). A latent is left
        unevaluated: the forward does not read it."""
        self.pages.weights_in(i)
        params, opt, codes = self.state(i)
        apply_params(self.model, params, self.dtypes)
        mx.eval({k: v for k, v in params.items()
                 if k.rsplit(".", 1)[-1] != vq_train.LATENT})
        return params, opt, self._bind(i, codes, log)

    def page_out(self, i: int, params: dict[str, mx.array], grads: dict[str, mx.array],
                 opt: optim.Optimizer, codes: dict[str, mx.array]) -> None:
        """Adam on layer i's params, the result kept for step+1 with the codes
        step+1 runs (re-chosen from the new masters on a re-assignment
        step, else these), the layer's weights out."""
        new = (optimizer_step(params, grads, opt, self.cfg, self.step + 1, self.moved)
               if params else params)
        if codes and (self.step + 1) % max(1, self.cfg.reassign_every) == 0:
            apply_params(self.model, new, self.dtypes)
            rec = vq_train.reassign_codes(self.layers[i])
            if self.step + 1 < self.cfg.steps:
                self.code_log.append((self.step + 2, rec))
            codes = {path: vq_train.bound_codes(m) for path, m in self.latents(i)}
        self.pages.write(i, self.step + 1, (new, opt.state, codes))
        self.pages.weights_out(i)

    def _coded(self, i: int, params: dict[str, mx.array]) -> dict[str, mx.array]:
        """Layer i's params with each latent as its exportable form
        (vq_train.latents_as_codes)."""
        self.pages.weights_in(i)
        apply_params(self.model, params, self.dtypes)
        out = vq_train.latents_as_codes(self.layers[i], params, f"{self.path}.layers.{i}.")
        mx.eval(out)
        self.pages.weights_out(i)
        return out

    def params(self, coded: bool = False) -> dict[str, mx.array]:
        """Every layer's masters at this step; with `coded`, and always in
        disk mode, a latent is given as its codes (`_coded`), so no more
        than one layer's latents are ever held."""
        out = {}
        for i in range(self.n):
            params = self.state(i)[0]
            latent = any(k.rsplit(".", 1)[-1] == vq_train.LATENT for k in params)
            out.update(self._coded(i, params)
                       if latent and (coded or not self.pages.resident) else params)
        return out

    def forward(self, st: Stage, keys: list[str], *v: mx.array,
                tokens: mx.array | None = None) -> mx.array:
        """Stage `st` on input v[-1] with its params v[:len(keys)] applied
        (the function every grad transform here differentiates); `tokens`
        are the batch's, for an arch whose layers read them."""
        apply_params(self.model, dict(zip(keys, v[:len(keys)], strict=True)),
                     self.dtypes)
        return stage_forward(self.model, st, v[-1], tokens)

    def stage_fn(self, st: Stage, params: dict[str, mx.array], x: mx.array,
                 tokens: mx.array | None = None
                 ) -> tuple[list[str], list[mx.array], Callable[..., mx.array]]:
        """(param keys, the differentiated primals: the params, then x unless
        x is the first stage's tokens, and f(primals, x) -> the stage's
        output). x always rides along as a non-differentiated ARGUMENT of
        the grad transform, never a closure (vq_train.traced_forward says
        why). `tokens` (integer ids, never differentiated, no graph behind
        them) are closed over."""
        keys = list(params)
        prim = [params[k] for k in keys] + ([] if st.first else [x])

        def f(v: list[mx.array], x: mx.array) -> mx.array:
            return self.forward(st, keys, *v[:len(keys)], x if st.first else v[-1],
                                tokens=tokens)
        return keys, prim, f

    def traced(self, st: Stage, params: dict[str, mx.array], x: mx.array,
               tokens: mx.array | None = None) -> mx.array:
        """The stage's output computed under the same grad transform the
        backward recomputes it in (vq_train.traced_forward), so the stored
        boundary is the one the recompute reproduces."""
        _, prim, f = self.stage_fn(st, params, x, tokens)
        return traced_forward(f, prim, x)

    def vjp(self, st: Stage, params: dict[str, mx.array], x: mx.array, ct: mx.array,
            tokens: mx.array | None = None) -> tuple[list[str], list[mx.array]]:
        """Recompute the stage from x and pull `ct` back -> (param keys,
        gradients of the primals). grad of sum(out * ct) is the vjp at ct
        exactly (its cotangent at out is ones * ct), taken in the same
        transform, with x an argument, as `traced`."""
        keys, prim, f = self.stage_fn(st, params, x, tokens)
        if not prim:
            return keys, []
        g = mx.grad(lambda v, x: mx.sum(f(v, x) * ct))(prim, x)
        return keys, g


def _forward_sweep(pager: Pager, tokens: Sequence[mx.array], traced: bool = True
                   ) -> list[list[mx.array]]:
    """Layers 0..n-2 paged through once -> the boundary hiddens: hs[i] is
    layer i's input per batch (hs[0] the tokens). `traced`: each output as
    the backward recomputes it (the training step); else the plain forward
    (a canary)."""
    hs: list[list[mx.array]] = [list(tokens)]
    for i in range(pager.n - 1):
        params, _, _ = pager.page_in(i, log=traced)
        st = pager.stage(i)
        hs.append([pager.traced(st, params, x, t) if traced
                   else stage_forward(pager.model, st, x, t)
                   for x, t in zip(hs[-1], tokens, strict=True)])
        mx.eval(hs[-1])
        pager.pages.weights_out(i)
    return hs


def _last_layer(pager: Pager, hs: list[mx.array], micro: Sequence[Batch],
                objective: Objective, grads_out: dict[str, mx.array] | None
                ) -> tuple[float, list[mx.array]]:
    """The last layer: loss, its own update, and dL/dh at its input ->
    (batch loss, cotangent per microbatch)."""
    i = pager.n - 1
    params, opt, codes = pager.page_in(i, log=True)
    keys = list(params)

    def loss_fn(p: dict[str, mx.array], h: mx.array, t_idx: mx.array, t_lp: mx.array,
                lw: mx.array | None, tokens: mx.array):
        logits = pager.forward(pager.stage(i), keys, *[p[k] for k in keys], h,
                               tokens=tokens)
        return objective(logits, t_idx, t_lp, lw)
    vg = mx.value_and_grad(loss_fn, argnums=(0, 1))
    acc: dict[str, mx.array] = {}
    cts, loss = [], 0.0
    for h, (tokens, t_idx, t_lp, lw), w in zip(hs, micro, shares(micro), strict=True):
        if objective.chunked(h.shape[1]):
            lv, g, dh = _chunked_last_layer(pager, params, h, tokens, t_idx, t_lp, lw,
                                            objective)
        else:
            lv, (g, dh) = vg(params, h, t_idx, t_lp, lw, tokens)
        accumulate(acc, g, w)
        mx.eval(dh)
        cts.append(dh)
        loss += w * float(lv.item())
    _finish(pager, i, params, acc, opt, codes, grads_out)
    return loss, cts


def _chunked_last_layer(pager: Pager, params: dict[str, mx.array], h: mx.array,
                        tokens: mx.array, t_idx: mx.array, t_lp: mx.array, lw: mx.array | None,
                        objective: Objective
                        ) -> tuple[mx.array, dict[str, mx.array], mx.array]:
    """The last layer's microbatch with the head over position chunks
    (distill_train.split_head_grads): the layer without its head as the
    body, the final norm and head (head_stage) per chunk -> (loss, its
    params' gradients, dL/dh at its input)."""
    i = pager.n - 1
    body_st = Stage(i, i + 1, pager.n, pager.path, head=False)
    head_st = head_stage(pager.n, pager.path)
    keys, prim, body = pager.stage_fn(body_st, params, h, tokens)
    hk = [k for k in keys if head_st.owns(k)]

    def head(v: list[mx.array], hc: mx.array) -> mx.array:
        return pager.forward(head_st, hk, *v, hc)
    loss, g, g_head = split_head_grads(body, head, prim, [params[k] for k in hk], h, t_idx,
                                       t_lp, lw, objective)
    grads = dict(zip(keys, g[:len(keys)], strict=True))
    for k, gh in zip(hk, g_head, strict=True):
        grads[k] = grads[k] + gh
    return loss, grads, g[-1] if len(g) > len(keys) else mx.zeros_like(h)


def _reverse_sweep(pager: Pager, hs: list[list[mx.array]], cts: list[mx.array],
                   micro: Sequence[Batch],
                   grads_out: dict[str, mx.array] | None) -> None:
    """Layers n-2..0: recompute each from its stored input, vjp at the
    incoming cotangent, update, page out; the cotangent walks down."""
    weights = shares(micro)
    for i in range(pager.n - 2, -1, -1):
        params, opt, codes = pager.page_in(i)
        st = pager.stage(i)
        acc: dict[str, mx.array] = {}
        nxt = []
        for x, ct, w, tokens in zip(hs[i], cts, weights, hs[0], strict=True):
            keys, g = pager.vjp(st, params, x, ct, tokens)
            if not g:
                continue
            accumulate(acc, dict(zip(keys, g[:len(keys)], strict=True)), w)
            if not st.first:
                nxt.append(g[-1])
        mx.eval(nxt)
        cts = nxt
        hs[i + 1] = []
        _finish(pager, i, params, acc, opt, codes, grads_out)


def _finish(pager: Pager, i: int, params: dict[str, mx.array],
            acc: dict[str, mx.array], opt: optim.Optimizer, codes: dict[str, mx.array],
            grads_out: dict[str, mx.array] | None) -> None:
    """Layer i's gradients (zeros for a param no microbatch reached) through
    its Adam and out to its page, with the codes its step ran."""
    grads = {k: acc.get(k, mx.zeros_like(v)) for k, v in params.items()}
    if grads_out is not None:
        grads_out.update(grads)
    pager.page_out(i, params, grads, opt, codes)


def stream_step(pager: Pager, micro: Sequence[Batch], objective: Objective,
                grads_out: dict[str, mx.array] | None = None) -> float:
    """One streamed step at pager.step: forward sweep, last layer, reverse
    sweep; every layer's state advanced to step+1 (nothing committed) ->
    the batch loss. `grads_out` collects every gradient (the check's
    evidence; a run leaves it None)."""
    hs = _forward_sweep(pager, [m[0] for m in micro])
    loss, cts = _last_layer(pager, hs[-1], micro, objective, grads_out)
    _reverse_sweep(pager, hs, cts, micro, grads_out)
    return loss


# -------------------------------------------------------------- strategy
class Streamed:
    """distill_train's Strategy for the streamed step: each row of a batch is
    its own microbatch (one row's logits alive at a time). Resident mode is
    also Resumable (the per-layer Adam states merge into one whole-model
    state: Adam is elementwise and every layer has taken the same steps)."""

    code_log_ahead = 1      # a page-out chooses (and logs) the next step's codes

    def __init__(self, model: nn.Module, cfg: TrainConfig, pages: Pages,
                 init: dict[str, mx.array], dtypes: dict, run: Path | None = None,
                 latent_start: Callable[[str], mx.array] | None = None) -> None:
        if cfg.anchor:
            raise DistillError("--anchor is not streamed (it sums over every layer's "
                               "params at once); train it in memory")
        self.model, self.cfg, self.run = model, cfg, run
        self.pager = Pager(model, pages, cfg, init, dtypes, latent_start)

    def graph(self) -> contextlib.AbstractContextManager[None]:
        """Each layer stage is already a recompute unit: no layer checkpoints,
        and its gradient transform spans one layer (`layer_vjp`)."""
        return train_graph(self.model, checkpoint_layers=False,
                           attn_chunk=self.cfg.attn_chunk, scan_chunk=self.cfg.scan_chunk,
                           mlp_chunk=self.cfg.mlp_chunk, layer_vjp=True)

    def step(self, batch: Batch) -> float:
        self.pager.code_log, self.pager.moved = [], [0, 0]
        loss = stream_step(self.pager, microbatches(batch, batch[0].shape[0]),
                           self.cfg.objective)
        self.pager.step += 1
        self._log_codes()
        return loss

    def latent_moved(self) -> float | None:
        return moved_fraction(self.pager.moved)

    def _log_codes(self) -> None:
        """The step's re-assignments, summed over layers, one CODE_LOG record
        per step they serve (the in-memory run's records)."""
        if self.run is None or not self.pager.code_log:
            return
        by_step: dict[int, list[int]] = {}
        for step, rec in self.pager.code_log:
            tot = by_step.setdefault(step, [0, 0, 0])
            for j, key in enumerate(("codes", "n_vs_base", "n_vs_prev")):
                tot[j] += rec[key]
        with (Path(self.run) / CODE_LOG).open("a") as f:
            for step, tot in sorted(by_step.items()):
                f.write(json.dumps({**vq_train.code_record(*tot), "step": step}) + "\n")

    def params(self) -> dict[str, mx.array]:
        return self.pager.params()

    def kept(self) -> dict[str, mx.array]:
        return self.pager.params(coded=True)

    def opt_state(self) -> dict:
        flat: dict[str, mx.array] = {}
        for i in range(self.pager.n):
            flat.update(tree_flatten(self.pager.state(i)[1].state))
        return tree_unflatten(list(flat.items()))

    def codes(self) -> dict[str, mx.array]:
        """Every layer's codes for the next step (a resident checkpoint's)."""
        out: dict[str, mx.array] = {}
        for i in range(self.pager.n):
            out.update(self.pager.state(i)[2])
        return out

    def restore(self, params: dict[str, mx.array], opt_state: dict, step: int,
                codes: dict[str, mx.array]) -> None:
        """A whole checkpoint split into per-layer pages, each with its
        layer's codes (none kept: chosen at page-in)."""
        self.pager.step = step
        flat = dict(tree_flatten(opt_state))
        for i, keys in enumerate(self.pager.keys):
            mine = {k: params[k] for k in keys}
            own = [(k, v) for k, v in flat.items()
                   if k in ("step", "learning_rate") or k.rsplit(".", 1)[0] in mine]
            layer = {path: codes[path] for path, _ in self.pager.latents(i) if path in codes}
            self.pager.pages.write(i, self.pager.step, (mine, tree_unflatten(own), layer))

    def evaluate(self, canaries: Sequence[Targets], batch_size: int) -> list[float]:
        if self.pager.pages.resident:
            apply_params(self.model, self.params(), self.pager.dtypes)
            return [canary_kl(self.model, c, batch_size) for c in canaries]
        return [_streamed_canary(self.pager, c, batch_size) for c in canaries]


def _streamed_canary(pager: Pager, t: Targets, batch_size: int) -> float:
    """distill_train.canary_kl with the layers paged through one at a time
    (every batch's boundary hidden kept, as the training forward does)."""
    starts = range(0, len(t), batch_size)
    batches = [t.batch(range(s, min(s + batch_size, len(t)))) for s in starts]
    hs = _forward_sweep(pager, [b[0] for b in batches], traced=False)[-1]
    pager.page_in(pager.n - 1)
    head = functools.partial(stage_forward, pager.model, pager.stage(pager.n - 1))
    kl = mean_kl((topk_cache.topk_scores(head(h), idx, lp)[0], w)
                 for h, (_, idx, lp, w) in zip(hs, batches, strict=True))
    pager.pages.weights_out(pager.n - 1)
    return kl


class PageCheckpointer:
    """Disk mode's checkpoint: the pages under run/pages, committed by
    state.json (`save`; the superseded step's pages are dropped only then).
    Written after every step, or only at a checkpoint step when the pages
    are held (`DiskPages.hold`). Opened without a strategy it only reads
    (`params_at`, for export)."""
    code_log_ahead = 1
    kept_codes = True       # a page has always carried its layer's codes

    def __init__(self, run: Path, strategy: Streamed | None = None) -> None:
        self.run, self.strategy = Path(run), strategy
        rec = self.run / RUN_JSON
        page_dir = (strategy.cfg.page_dir if strategy is not None else
                    read_json(rec).get("config", {}).get("page_dir", "") if rec.exists() else "")
        self.root = page_root(self.run, page_dir)
        pages = strategy.pager.pages if strategy is not None else None
        self.pages = pages if isinstance(pages, DiskPages) else None
        self.every_step = not (self.pages is not None and self.pages.hold)

    def resume(self) -> State:
        """state.json's step; every page of any other step (a torn step past
        the commit, or the superseded step a crash kept) is removed."""
        state = State.read(self.run) or State()
        pager = self.strategy.pager
        if state.step and len(pages_at(self.root, state.step)) != pager.n:
            raise DistillError(f"{self.run}: state.json is at step {state.step} but a "
                               f"layer's page for it is missing; the run cannot resume, "
                               f"give a new --out")
        self._drop_pages_but(state.step)
        pager.step = state.step
        return state

    def _drop_pages_but(self, step: int) -> None:
        """Remove every page file not of `step`."""
        keep = set(pages_at(self.root, step))
        for p in self.root.glob("page_*.safetensors"):
            if p not in keep:
                p.unlink()

    def save(self, state: State) -> None:
        """Commit `state`: flush held pages, write state.json, then drop
        every other step's pages."""
        if self.pages is not None:
            self.pages.flush(state.step)
        state.write(self.run)
        self._drop_pages_but(state.step)

    def params_at(self, step: int) -> dict[str, mx.array] | None:
        """Every layer's params at a committed `step`; None when no page of
        it exists. A partial set (a layer missing) is refused: it would
        export a model whose missing layers silently kept their base values."""
        found = pages_at(self.root, step)
        state = State.read(self.run)
        if not found or state is None or step > state.step:
            return None
        n = read_json(self.run / RUN_JSON).get("n_layers")
        if len(found) != n:
            raise DistillError(f"{self.run}: {len(found)} page(s) at step {step} where the "
                               f"run records {n} layers; that step cannot be exported")
        out: dict[str, mx.array] = {}
        for f in found:
            out.update(unpack_page(dict(mx.load(str(f))))[0])
        return out


def streamed(model: nn.Module, cfg: TrainConfig, run: Path, artifact: Path,
             latent_start: Callable[[str], mx.array] | None = None) -> Build:
    """The Build for `--stream`: cfg.stream picks resident (HeldPages, a
    WholeCheckpointer) or disk (DiskPages over `artifact`'s shards, verified
    before the first step, a PageCheckpointer under run/pages);
    `latent_start` fills deferred vq-latents (disk mode)."""
    if cfg.stream not in STREAM_MODES:
        raise DistillError(f"stream mode {cfg.stream!r} is not one of {STREAM_MODES}")

    def build(init: dict[str, mx.array], dtypes: dict) -> tuple[Strategy, Checkpointer]:
        if cfg.stream == "resident":
            s = Streamed(model, cfg, HeldPages(), init, dtypes, run, latent_start)
            return s, WholeCheckpointer(run, s, cfg.keep_ckpts)
        latent = {k for k in dtypes if k.rsplit(".", 1)[-1] == vq_train.LATENT}
        hold = pages_held(4 * sum(v.size for k, v in init.items() if k not in latent),
                          len(latent))
        pages = DiskPages(model, artifact, page_root(run, cfg.page_dir),
                          cfg.cpu_stream_load, hold)
        pages.verify()
        s = Streamed(model, cfg, pages, init, dtypes, run, latent_start)
        return s, PageCheckpointer(run, s)
    return build
