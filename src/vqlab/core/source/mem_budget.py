"""Per-block eager-eval budget, shared by the streamed probes.

`mx.eval(blk.parameters())` before a layer's forward is how the streamed
scorers bind their weight reads to the CPU stream (quantlab IV.1). It assumes
a layer fits. qwen4_exp breaks that assumption hard: its PLE n-gram tables
live in LAYER 1, and in bf16 they are 96 GiB across 128 shards of
[2500012, 160], against 4.8 GiB for an ordinary layer.

Asking MLX for 100 GiB on a 96 GiB box does not raise. It SPINS inside
eval_impl's memory-limit check -- get_memory_limit / get_active_memory under
a mutex, plainly visible in a `sample` of the process -- so the job holds ~5%
CPU, reads from disk at full speed, prints nothing, and looks exactly like a
slow layer (F115).

A per-TENSOR guard catches none of this: every shard is only 0.75 GiB. The
budget has to be per BLOCK.
"""
import gc
import time
from collections.abc import Callable, Iterable, Iterator

import mlx.core as mx
import mlx.utils

from vqlab.util.fs import GIB


def eval_params_budgeted(module, budget_gb: float,
                         streamed: Callable[[str], bool] | None = None,
                         prefix: str = "") -> tuple[int, int]:
    """Eval a block's weights up to a total budget; leave the rest lazy.

    Largest tensors are skipped first, so the cheap weights still get the
    eager treatment: they are read in this eval of their own, not inside
    the forward's command buffer. Which stream the reads run on was fixed
    when their read ops were created at load: the CPU stream only for a
    family loaded with cpu_stream_load (model_loader wraps the load only
    when asked); qwen4_exp is not, so this eval binds no stream, it only
    moves WHEN the bytes are read. A tensor left lazy is read inside the
    forward's first command buffer that needs it.

    `streamed(prefix + name)`, when given, names tensors the forward never
    reads (stream_score.streamed_tables: the PLE shards --stream-ple
    gathers row by row on the host). They are neither evaluated nor charged
    to the budget, so it covers the bytes the forward reads, the set
    stream_score.memory_need prices. Without it, qwen4_exp's layer 1 (128
    PLE shards of 0.745 GiB beside 4.7 GiB of expert stacks) spent the
    8 GiB budget reading shards the forward never touches and left the
    expert stacks to be read inside the forward's command buffer: a
    watchdog kill from slow (spinning) storage (F200). With it, the unused shards are not
    read and the expert stacks are read in this eval instead. That this
    eval survives the watchdog from slow storage is UNPROVEN: F120's 12.2 GiB
    blocks died inside eval_params_budgeted itself. Which tensors are
    evaluated eagerly changes no arithmetic: the same read ops run either
    way.

    Returns (evaluated_bytes, skipped_bytes).
    """
    budget = int(budget_gb * GIB)
    flat = [(n, a) for n, a in mlx.utils.tree_flatten(module.parameters())
            if isinstance(a, mx.array)
            and not (streamed is not None and streamed(prefix + n))]
    flat.sort(key=lambda t: t[1].nbytes)          # cheapest first
    keep, keep_bytes, skip_bytes = [], 0, 0
    for _, arr in flat:
        if keep_bytes + arr.nbytes > budget:
            skip_bytes += arr.nbytes
            continue
        keep.append(arr)
        keep_bytes += arr.nbytes
    if keep:
        mx.eval(keep)
    return keep_bytes, skip_bytes


def stream_layers(core, caches, h, lazy_over_gb, forward, check=None,
                  streamed: Callable[[str], bool] | None = None):
    """The streamed scorers' layer walk: one block materialised at a time.

    For each layer i: budgeted eval of its weights under the CPU stream,
    `parts = forward(blk, caches[i], h)` (the family's chunk loop, one output
    per chunk), concatenate, eval, then drop the block and its cache so its
    memory is returned before the next one loads. `check`, when given, runs
    after each layer: a core.box.memory.step_watchdog, so a machine at
    critical pressure stops the pass instead of swapping, or a caller's
    per-layer step (reselect's streamed capture writes the layer's Grams).
    `streamed` is eval_params_budgeted's, called on `layers.<i>.<name>`.
    Returns the final h.
    """
    n = len(core.layers)
    for i in range(n):
        blk = core.layers[i]
        with mx.stream(mx.cpu):
            _, skipped = eval_params_budgeted(blk, lazy_over_gb, streamed,
                                              f"layers.{i}.")
        if skipped:
            print(f"  layer {i}: {skipped / GIB:.1f} GiB left lazy",
                  flush=True)
        t0 = time.time()
        parts = forward(blk, caches[i], h)
        h = mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
        mx.eval(h)
        # The model's layer list (and any property over it) holds the only
        # persistent reference to the block; dropping the entry frees it.
        core.layers[i] = None
        caches[i] = None
        del blk, parts
        gc.collect()
        mx.clear_cache()
        print(f"  layer {i}/{n-1} {time.time()-t0:.1f}s "
              f"(peak {mx.get_peak_memory()/GIB:.1f}G)", flush=True)
        if check is not None:
            check()
    return h


def qwen3_5_chunks(blk, cache, h, chunk: int) -> list:
    """One qwen3_5-family decoder layer over h [1, S, H] in `chunk`-token
    pieces -> one output per piece: the mask chosen by the layer's own
    `is_linear` (create_ssm_mask / create_attention_mask), built from
    `cache` as the model's __call__ builds it, then (x, mask=, cache=).
    With a real cache (the streamed scorer) the pieces carry state from one
    to the next; with cache=None (reselect's capture) every piece starts at
    position 0 with zero recurrent state, as a fresh model(ids) call does."""
    from mlx_lm.models.qwen3_5 import create_attention_mask, create_ssm_mask
    S = h.shape[1]
    parts = []
    for s0 in range(0, S, chunk):
        hc = h[:, s0:min(s0 + chunk, S)]
        mask = (create_ssm_mask(hc, cache) if blk.is_linear
                else create_attention_mask(hc, cache))
        parts.append(blk(hc, mask=mask, cache=cache))
    return parts


def stream_rows(core, caches: list[list], hs: list[mx.array], lazy_over_gb: float,
                forward: Callable[[object, object, mx.array, int], list[mx.array]],
                check: Callable[[], None] | None = None,
                streamed: Callable[[str], bool] | None = None) -> list[mx.array]:
    """`stream_layers` over several rows at once: every row passes a layer
    before the next layer loads, so N rows cost one read of the weights.

    `hs` holds each row's activations and `caches[r]` row r's per-layer
    caches (one make_cache() each, built before any layer is dropped).
    Both lists are emptied here, so the walk holds the only references. At
    layer i, row r runs `forward(blk, its layer-i cache, its activations, r)`
    (the family's chunk loop over that row; `r` indexes whatever else the
    family keeps per row, such as qwen4_exp's ids for its PLE lookup), is
    concatenated and evaluated, and then its INPUT activations and its layer
    cache are dropped before the next row starts: between layers the pass
    holds one activation array per row plus the one row in flight, which is
    what stream_score.memory_need prices. Rows never meet in one array, so each
    row's computation is exactly its one-row walk's and N rows change no
    rounding. Returns the final activations, one per row."""
    per_layer = [[c[i] for c in caches] for i in range(len(core.layers))]
    caches.clear()
    rows = list(hs)
    hs.clear()

    def rows_through(blk, layer_caches: list, ins: list) -> list[list[mx.array]]:
        out = []
        for r in range(len(ins)):
            parts = forward(blk, layer_caches[r], ins[r], r)
            out.append(mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0])
            mx.eval(out[-1])
            ins[r] = None                    # this row's input: no longer needed
            layer_caches[r] = None
            del parts
        return [out]
    return stream_layers(core, per_layer, rows, lazy_over_gb, rows_through, check,
                         streamed)


def row_logits(hs: Iterable[mx.array], chunk: int,
               project: Callable[[mx.array], mx.array]) -> Iterator[mx.array]:
    """Each row's fp32 logits [S_r, V] after the stack, yielded in row
    order and computed only when asked for: `project(h)` (the family's
    final norm and head) runs `chunk` positions at a time, the size the
    model is normally run at, since a whole-sequence projection is the
    largest length-scaling op of the pass. A row's activations are released
    as its logits are made (a list passed in is emptied), so at most one
    row's logits exist unless the caller keeps them."""
    rows = list(hs)
    if isinstance(hs, list):
        hs.clear()                           # the walk holds the only references
    for r in range(len(rows)):
        h, rows[r] = rows[r], None
        S = h.shape[1]
        lg = []
        for s0 in range(0, S, chunk):
            lg.append(project(h[:, s0:min(s0 + chunk, S)]).astype(mx.float32)[0])
            mx.eval(lg[-1])
        out = mx.concatenate(lg, axis=0) if len(lg) > 1 else lg[0]
        # nothing but the row's logits may stay in the suspended frame: the
        # chunk list beside them would be a second whole [S, V] fp32 copy
        del h, lg
        yield out
        del out
