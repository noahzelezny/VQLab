"""The teacher top-k cache: its files, its writer and reader, and the
truncated KL every consumer computes over it.

A cache is a directory of three files, byte-compatible with mlx-lm's
dwq_cache_teacher.py (FORMAT): `tokens.safetensors` {tokens int32 [N, S]},
`teacher_topk.safetensors` {indices int32 [N, S, k], logprobs float16
[N, S, k]} and `meta.json`. `vqlab score kl` writes one from a corpus,
`vqlab fit distill targets` from the teacher's own generations; both score
and train through `topk_kl`, so a training loss and a gate number share one
definition of the KL.

THREE KLs, defined side by side so no consumer re-derives any: `topk_kl`
is the gate's number; `topk_kl_tempered` is the default distillation
objective; `topk_kl_rest` adds the mass outside the top-k as one more bucket.

A cache may carry per-position loss weights (`WEIGHTS`, float32 [N, S],
position p weighing the KL of its prediction of token p+1): 0 marks a
position no consumer may score (a prompt, the template's framing, row
padding). `masked_mean` is how every consumer averages under them.

A long teacher pass can be written as it goes (`write_sharded`): each
batch's top-k lands in its own file under a work dir, a killed pass keeps
the batches it finished, and the cache file is assembled from them by
copying bytes, so the whole top-k never sits in memory.

It sits in core (below fit and score) because both stages read and write
it and neither may import the other (tests/test_layering.py).
"""
from __future__ import annotations

import gc
import json
import struct
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from vqlab.core.artifacts.artifact import read_header
from vqlab.util.fs import atomic_path, write_json_atomic

TOKENS = "tokens.safetensors"
TOPK = "teacher_topk.safetensors"
META = "meta.json"
WEIGHTS = "loss_weights.safetensors"   # optional {weights float32 [N, S]}
FORMAT = "dwq_cache_teacher-compatible"
POSITION_SLICE = 512     # positions per full-vocab logprob slice (~0.5 GB at 248k vocab)
REST_FLOOR = 1e-6        # a teacher rest-of-vocab mass below this (fp16 top-k sums) is 0
MASKED_LOGIT = -1e30     # topk_kl_rest's fill for the top-k when summing the rest
BATCH_DIR = "batches"    # write_sharded's per-batch files, inside its work dir
_NP = {"I32": np.int32, "F16": np.float16, "F32": np.float32}
Progress = Callable[[int, int], None]
# a teacher batch's top-k rewritten before it is saved: (first row, indices,
# logprobs) -> (indices, logprobs, per-batch sums the cache meta totals)
Transform = Callable[[int, mx.array, mx.array], tuple[mx.array, mx.array, dict[str, float]]]
# a teacher batch's top-k computed by something other than one resident
# forward (stream-score scores its rows in streamed passes first): (first
# row, the batch's rows, k) -> what _batch_topk returns
BatchTopK = Callable[[int, np.ndarray, int], tuple[mx.array, mx.array, float, int]]


@dataclass(frozen=True)
class TopK:
    """A teacher's top-k over [N, S] token rows."""
    indices: mx.array        # int32 [N, S, k]
    logprobs: mx.array       # float16 [N, S, k]
    captured_mass: float     # mean over positions of the top-k's probability (>0.99: tight)


def forward_logprobs(model, batch) -> mx.array:
    """[B, S] tokens -> [B, S, V] full-vocab logprobs (fp32), all at once:
    a reference for tests and small shapes; scorers use `topk_scores`."""
    logits = model(mx.array(batch)).astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def logprob_slices(logits: mx.array) -> Iterator[tuple[int, mx.array]]:
    """[B, S, V] logits (any dtype) -> (first position, fp32 logprobs of
    POSITION_SLICE positions) in order: full-vocab fp32 logprobs are ~4 GB
    for a 4096-token row of a 248k vocab, so no caller holds all of them.
    Each position's logsumexp is its own, so a slice equals the same
    positions of the whole array."""
    for p in range(0, logits.shape[1], POSITION_SLICE):
        z = logits[:, p:p + POSITION_SLICE].astype(mx.float32)
        yield p, z - mx.logsumexp(z, axis=-1, keepdims=True)


def topk_scores(logits: mx.array, t_idx: mx.array, t_lp: mx.array
                ) -> tuple[mx.array, mx.array]:
    """A student's per-position `topk_kl` and top-1 agreement (its argmax
    is the teacher's) against a cache's top-k, from its logits a position
    slice at a time (`logprob_slices`): what score kl and the canary
    compute, at the price mem_estimate.topk_forward_bytes bills."""
    kls, agree = [], []
    for p, lp in logprob_slices(logits):
        ti = t_idx[:, p:p + POSITION_SLICE]
        tl = t_lp[:, p:p + POSITION_SLICE].astype(mx.float32)
        t_top = mx.take_along_axis(ti, mx.argmax(tl, axis=-1)[..., None], axis=-1)[..., 0]
        kls.append(topk_kl(lp, ti, tl))
        agree.append(mx.argmax(lp, axis=-1) == t_top)
        mx.eval(kls[-1], agree[-1])
        del lp
    return mx.concatenate(kls, axis=1), mx.concatenate(agree, axis=1)


def slice_topk(logprobs: mx.array, top_k: int) -> tuple[mx.array, mx.array]:
    """[..., V] fp32 logprobs -> (int32 indices, fp32 logprobs) of each
    position's top-k, unsorted (argpartition): the one top-k reduction of
    every targets writer."""
    idx = mx.argpartition(-logprobs, kth=top_k - 1, axis=-1)[..., :top_k]
    return idx.astype(mx.int32), mx.take_along_axis(logprobs, idx, axis=-1)


def prompt_cache(model) -> list:
    """The model's own prefill cache: its `make_cache` when it has one,
    else mlx-lm's `make_prompt_cache` (a KVCache per full-attention layer,
    an ArraysCache per linear-attention layer of a hybrid)."""
    if hasattr(model, "make_cache"):
        return model.make_cache()
    from mlx_lm.models.cache import make_prompt_cache
    return make_prompt_cache(model)


def _batch_topk(model, batch: np.ndarray, top_k: int, chunk: int = 0
                ) -> tuple[mx.array, mx.array, float, int]:
    """One forward over `batch` -> (indices, logprobs, sum over positions of
    the top-k's probability, positions). `chunk` > 0 runs it as a prefill:
    `chunk`-token pieces through the model's own cache (`prompt_cache`),
    each piece's top-k taken before the next, so only one piece's logits
    are alive; every position still attends to every earlier one (rows of
    one batch share a length, so no padding mask is needed: the same
    causal forward, in pieces). Only float rounding order differs (F111)."""
    cache = prompt_cache(model) if chunk else None
    x = mx.array(batch)
    step = chunk or x.shape[1]
    parts_idx, parts_lp = [], []
    mass, n_pos = 0.0, 0
    for s in range(0, x.shape[1], step):
        if chunk:
            logits = model(x[:, s:s + step], cache=cache)
            # the cache's state too, as mlx-lm's prefill does: a hybrid's
            # recurrent state is not an input of this piece's logits, and
            # left lazy it would hold the piece's graph into the next
            mx.eval(logits, [c.state for c in cache])
        else:
            logits = model(x)
            mx.eval(logits)
        for _, lp in logprob_slices(logits):
            idx, top = slice_topk(lp, top_k)
            parts_idx.append(idx)
            parts_lp.append(top.astype(mx.float16))
            # every position weighs the same: a short last slice is not a
            # whole slice's worth of the mean
            m = mx.sum(mx.exp(top), axis=-1)
            mx.eval(parts_idx[-1], parts_lp[-1], m)
            mass += float(mx.sum(m).item())
            n_pos += m.size
            del lp, idx, top
        del logits
        if chunk:
            mx.clear_cache()     # one piece's buffers, not a row's worth, kept between pieces
    idx, lp = mx.concatenate(parts_idx, axis=1), mx.concatenate(parts_lp, axis=1)
    mx.eval(idx, lp)
    del parts_idx, parts_lp, cache
    gc.collect()
    mx.clear_cache()
    return idx, lp, mass, n_pos


def teacher_topk(model, rows: np.ndarray, top_k: int, batch_size: int,
                 progress: Progress | None = None, chunk: int = 0) -> TopK:
    """One batched forward of `model` over `rows`, keeping the top-k
    logprobs per position (in `chunk`-token prefill pieces when > 0,
    `_batch_topk`). `progress(done, total)` is called per batch."""
    all_idx, all_lp = [], []
    mass, n_pos = 0.0, 0
    for s in range(0, len(rows), batch_size):
        idx, lp, m, n = _batch_topk(model, rows[s:s + batch_size], top_k, chunk)
        all_idx.append(idx)
        all_lp.append(lp)
        mass, n_pos = mass + m, n_pos + n
        if progress is not None:
            progress(min(s + batch_size, len(rows)), len(rows))
    return TopK(mx.concatenate(all_idx, axis=0), mx.concatenate(all_lp, axis=0),
                mass / n_pos)


def mapped(path: Path, key: str) -> np.ndarray:
    """One tensor of a safetensors file as a read-only memory map."""
    header, base = read_header(path, with_base=True)
    t = header[key]
    start, _ = t["data_offsets"]
    return np.memmap(path, dtype=_NP[t["dtype"]], mode="r", offset=base + start,
                     shape=tuple(t["shape"]))


def save_safetensors_atomic(path: Path, tensors: dict[str, mx.array],
                            metadata: dict[str, str] | None = None) -> None:
    """`tensors` saved to `path` whole or not at all: written beside it as
    <stem>.partial.safetensors and renamed in, the partial removed if the
    save fails. Not util.fs.atomic_path: its temp name ends in .tmp, and
    mx.save_safetensors appends .safetensors to any other suffix, so the
    file it writes is not the one atomic_path renames."""
    path = Path(path)
    tmp = path.with_name(f"{path.stem}.partial.safetensors")
    try:
        mx.save_safetensors(str(tmp), tensors, metadata=metadata or {})
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _batch_file(work: Path, start: int) -> Path:
    return work / BATCH_DIR / f"rows_{start:08d}.safetensors"


def score_batches(model, rows: np.ndarray, top_k: int, batch_size: int, work: Path,
                  progress: Progress | None = None,
                  check: Callable[[], None] | None = None,
                  transform: Transform | None = None, chunk: int = 0,
                  topk: BatchTopK | None = None
                  ) -> tuple[list[Path], float, dict[str, float]]:
    """The teacher pass of `write_sharded`: each batch's top-k (rewritten by
    `transform` when given) saved whole under `work`/batches, a batch
    already there kept (a killed pass resumes); `check()` runs before each
    batch computed (a memory watchdog); `chunk` is `_batch_topk`'s; `topk`,
    when given, computes each batch's top-k instead of the model ->
    (the batch files in row order, captured mass, the transform's sums over every batch)."""
    (Path(work) / BATCH_DIR).mkdir(parents=True, exist_ok=True)
    files, mass, n_pos, sums = [], 0.0, 0, {}
    for s in range(0, len(rows), batch_size):
        f = _batch_file(Path(work), s)
        if not f.exists():
            if check is not None:
                check()
            idx, lp, m, n = (topk(s, rows[s:s + batch_size], top_k) if topk is not None
                             else _batch_topk(model, rows[s:s + batch_size], top_k, chunk))
            got = transform(s, idx, lp) if transform is not None else (idx, lp, {})
            idx, lp = got[0], got[1]
            md = {"mass": repr(m), "positions": str(n),
                  **{f"sum.{k}": repr(v) for k, v in got[2].items()}}
            save_safetensors_atomic(f, {"indices": idx, "logprobs": lp}, md)
            del idx, lp
        md = read_header(f, metadata=True)["__metadata__"]
        mass, n_pos = mass + float(md["mass"]), n_pos + int(md["positions"])
        for k, v in md.items():
            if k.startswith("sum."):
                sums[k[4:]] = sums.get(k[4:], 0.0) + float(v)
        files.append(f)
        if progress is not None:
            progress(min(s + batch_size, len(rows)), len(rows))
    return files, mass / n_pos, sums


def write_sharded(model, rows: np.ndarray, top_k: int, batch_size: int, out: Path,
                  meta: dict, progress: Progress | None = None,
                  check: Callable[[], None] | None = None,
                  transform: Transform | None = None, chunk: int = 0,
                  topk: BatchTopK | None = None) -> dict:
    """`teacher_topk` + `write`, one batch at a time (`score_batches`), the
    cache file then assembled from the batch files by copying bytes and
    the batches removed. `transform` rewrites each batch's top-k before it
    is saved (its sums land in the meta under `batch_sums`); the tokens
    file is `rows` either way, so a transform that moves positions onto
    other rows is paired with a caller that rewrites TOKENS after. Returns
    the meta written. `chunk` > 0 scores each batch as a prefill
    (`_batch_topk`); `topk` is `score_batches`'."""
    out = Path(out)
    files, mass, sums = score_batches(model, rows, top_k, batch_size, out, progress, check,
                                      transform, chunk, topk)
    _concat_safetensors(out / TOPK, files, ("indices", "logprobs"))
    for f in files:
        f.unlink()
    (out / BATCH_DIR).rmdir()
    mx.save_safetensors(str(out / TOKENS), {"tokens": mx.array(rows.astype(np.int32))})
    if transform is not None:
        meta = {**meta, "batch_sums": sums}
    return _write_meta(out, meta, list(mapped(out / TOPK, "indices").shape), mass)


def _concat_safetensors(path: Path, files: list[Path], keys: tuple[str, ...]) -> None:
    """One safetensors file holding each of `keys` concatenated along axis 0
    over `files`, copied byte for byte (rows are contiguous)."""
    heads = [read_header(f) for f in files]
    header, off = {}, 0
    for k in keys:
        first = heads[0][k]
        shape = [sum(h[k]["shape"][0] for h in heads), *first["shape"][1:]]
        size = sum(h[k]["data_offsets"][1] - h[k]["data_offsets"][0] for h in heads)
        header[k] = {"dtype": first["dtype"], "shape": shape, "data_offsets": [off, off + size]}
        off += size
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    with atomic_path(path) as tmp, tmp.open("xb") as dst:
        dst.write(struct.pack("<Q", len(blob)) + blob)
        for k in keys:
            for f in files:
                src = mapped(f, k)
                dst.write(np.ascontiguousarray(src).tobytes())
                del src


def _write_meta(out: Path, meta: dict, shape: list[int], captured_mass: float) -> dict:
    meta = {**meta, "top_k": int(shape[-1]), "shape": shape,
            "captured_mass": round(captured_mass, 6), "format": FORMAT}
    write_json_atomic(out / META, meta)
    return meta


def write(out: Path, rows: np.ndarray, top: TopK, meta: dict) -> dict:
    """Write a cache to `out` (created); `meta` gains the fields every cache
    carries (shape, top_k, captured_mass, format). Returns the meta written."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / TOKENS), {"tokens": mx.array(rows.astype(np.int32))})
    mx.save_safetensors(str(out / TOPK), {"indices": top.indices, "logprobs": top.logprobs})
    return _write_meta(out, meta, list(top.indices.shape), top.captured_mass)


def read(cache: Path) -> tuple[np.ndarray, mx.array, mx.array, dict]:
    """(tokens [N, S] int32 numpy, indices, logprobs, meta) of a cache."""
    cache = Path(cache)
    meta = json.loads((cache / META).read_text())
    toks = np.array(mx.load(str(cache / TOKENS))["tokens"])
    t = mx.load(str(cache / TOPK))
    return toks, t["indices"], t["logprobs"], meta


def write_weights(out: Path, weights: np.ndarray) -> None:
    """A cache's per-position loss weights (float32 [N, S])."""
    mx.save_safetensors(str(Path(out) / WEIGHTS),
                        {"weights": mx.array(weights.astype(np.float32))})


def read_weights(cache: Path) -> np.ndarray | None:
    """A cache's loss weights, or None when it has none (every position 1)."""
    f = Path(cache) / WEIGHTS
    return np.array(mx.load(str(f))["weights"]) if f.exists() else None


def masked_mean(per_position: mx.array, weights: mx.array | None) -> mx.array:
    """The mean of a per-position loss under loss weights (none: the plain
    mean, bit for bit what an unweighted cache always got)."""
    if weights is None:
        return mx.mean(per_position)
    return mx.sum(per_position * weights) / mx.maximum(mx.sum(weights), 1e-12)


def topk_kl(student_logprobs: mx.array, t_idx: mx.array, t_lp: mx.array) -> mx.array:
    """KL(P_teacher || P_student) restricted to the teacher's top-k, per
    position: sum_k p_t (log p_t - log p_s) with the student's FULL-vocab
    logprobs read at the teacher's indices. Omitting the tail underestimates
    true KL by at most the mass the cache reports it did not capture."""
    tl = t_lp.astype(mx.float32)
    sl = mx.take_along_axis(student_logprobs, t_idx, axis=-1)
    return mx.sum(mx.exp(tl) * (tl - sl), axis=-1)


def topk_kl_tempered(student_logits: mx.array, t_idx: mx.array, t_lp: mx.array,
                     temperature: float) -> mx.array:
    """The distillation objective, per position: KL at temperature T with
    BOTH distributions restricted to the teacher's top-k and renormalized
    there (mlx-lm DWQ's loss). The cache holds only the top-k, so tempering
    the teacher needs that renormalization, and tempering the full-vocab
    student against it would bill the student for its whole tail. Not the
    gate's number: `topk_kl` is."""
    # gather the top-k first, then go to fp32: a cast is exact either way, and
    # this order never holds the full vocabulary in fp32
    s = mx.take_along_axis(student_logits, t_idx, axis=-1).astype(mx.float32) / temperature
    t = t_lp.astype(mx.float32) / temperature
    s = s - mx.logsumexp(s, axis=-1, keepdims=True)
    t = t - mx.logsumexp(t, axis=-1, keepdims=True)
    return mx.sum(mx.exp(t) * (t - s), axis=-1)


def topk_kl_rest(student_logits: mx.array, t_idx: mx.array, t_lp: mx.array) -> mx.array:
    """KL over the teacher's top-k PLUS one "rest of the vocabulary" bucket,
    per position, at temperature 1: the teacher's rest is 1 - sum(top-k),
    the student's is its true probability outside the indices the teacher
    gives mass (p_t > 0; one logsumexp over the full vocab). Unlike
    `topk_kl_tempered` it bills the student for mass it puts where the
    teacher put little, and unlike `topk_kl` it is a true KL between two
    distributions, so it is >= 0.
    A training objective; `topk_kl` stays the gate's number."""
    z = student_logits.astype(mx.float32)
    lse = mx.logsumexp(z, axis=-1, keepdims=True)
    picked = mx.take_along_axis(z, t_idx, axis=-1)
    s = picked - lse
    t = t_lp.astype(mx.float32)
    pt = mx.exp(t)
    held = pt > 0
    # only an id the teacher gives mass leaves the student's rest: one at
    # p_t = 0 (an underflowed or -inf entry) is in the teacher's rest, so the
    # student's mass there belongs in the bucket too, or it is billed nowhere.
    # Masked with a finite fill, not -inf: a top-k that is the whole
    # vocabulary leaves nothing outside, and a logsumexp over -inf has a NaN
    # gradient even where the bucket weighs 0
    fill = mx.where(held, mx.array(MASKED_LOGIT, dtype=z.dtype), picked)
    outside = mx.put_along_axis(z, t_idx, fill, axis=-1)
    log_rest_s = mx.logsumexp(outside, axis=-1) - lse[..., 0]
    rest_t = 1.0 - mx.sum(pt, axis=-1)
    head = mx.sum(mx.where(held, pt * (t - s), 0.0), axis=-1)
    has_rest = rest_t > REST_FLOOR
    safe_t = mx.where(has_rest, rest_t, 1.0)
    tail = mx.where(has_rest, safe_t * (mx.log(safe_t) - log_rest_s), 0.0)
    return head + tail
