"""The teacher top-k cache: its files, its writer and reader, and the
truncated KL every consumer computes over it.

A cache is a directory of three files, byte-compatible with mlx-lm's
dwq_cache_teacher.py (FORMAT): `tokens.safetensors` {tokens int32 [N, S]},
`teacher_topk.safetensors` {indices int32 [N, S, k], logprobs float16
[N, S, k]} and `meta.json`. `vqlab score kl` writes one from a corpus,
`vqlab fit distill targets` from the teacher's own generations; both score
and train through `topk_kl`, so a training loss and a gate number share one
definition of the KL.

TWO KLs, defined side by side so no consumer re-derives either: `topk_kl`
is the gate's number; `topk_kl_tempered` is the distillation objective.

It sits in core (below fit and score) because both stages read and write
it and neither may import the other (tests/test_layering.py).
"""
from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

TOKENS = "tokens.safetensors"
TOPK = "teacher_topk.safetensors"
META = "meta.json"
FORMAT = "dwq_cache_teacher-compatible"
POSITION_SLICE = 512     # positions per full-vocab logprob slice (~0.5 GB at 248k vocab)


@dataclass(frozen=True)
class TopK:
    """A teacher's top-k over [N, S] token rows."""
    indices: mx.array        # int32 [N, S, k]
    logprobs: mx.array       # float16 [N, S, k]
    captured_mass: float     # mean over positions of the top-k's probability (>0.99: tight)


def forward_logprobs(model, batch) -> mx.array:
    """[B, S] tokens -> [B, S, V] full-vocab logprobs (fp32)."""
    logits = model(mx.array(batch)).astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def teacher_topk(model, rows: np.ndarray, top_k: int, batch_size: int,
                 progress=None) -> TopK:
    """One batched forward of `model` over `rows`, keeping the top-k
    logprobs per position. `progress(done, total)` is called per batch."""
    all_idx, all_lp = [], []
    mass, n_pos = 0.0, 0
    for s in range(0, len(rows), batch_size):
        logits = model(mx.array(rows[s:s + batch_size]))
        mx.eval(logits)
        parts_idx, parts_lp = [], []
        # full-vocab fp32 logprobs and their partition are ~4 GB each for a
        # 4096-token row of a 248k vocab; slicing the positions bounds them
        for p in range(0, logits.shape[1], POSITION_SLICE):
            z = logits[:, p:p + POSITION_SLICE].astype(mx.float32)
            lp = z - mx.logsumexp(z, axis=-1, keepdims=True)
            idx = mx.argpartition(-lp, kth=top_k - 1, axis=-1)[..., :top_k]
            top = mx.take_along_axis(lp, idx, axis=-1)
            parts_idx.append(idx.astype(mx.int32))
            parts_lp.append(top.astype(mx.float16))
            # every position weighs the same: a short last slice is not a
            # whole slice's worth of the mean
            m = mx.sum(mx.exp(top), axis=-1)
            mx.eval(parts_idx[-1], parts_lp[-1], m)
            mass += float(mx.sum(m).item())
            n_pos += m.size
            del z, lp, idx, top
        all_idx.append(mx.concatenate(parts_idx, axis=1))
        all_lp.append(mx.concatenate(parts_lp, axis=1))
        mx.eval(all_idx[-1], all_lp[-1])
        del logits, parts_idx, parts_lp
        gc.collect()
        mx.clear_cache()
        if progress is not None:
            progress(min(s + batch_size, len(rows)), len(rows))
    return TopK(mx.concatenate(all_idx, axis=0), mx.concatenate(all_lp, axis=0),
                mass / n_pos)


def write(out: Path, rows: np.ndarray, top: TopK, meta: dict) -> dict:
    """Write a cache to `out` (created); `meta` gains the fields every cache
    carries (shape, top_k, captured_mass, format). Returns the meta written."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / TOKENS), {"tokens": mx.array(rows.astype(np.int32))})
    mx.save_safetensors(str(out / TOPK), {"indices": top.indices, "logprobs": top.logprobs})
    meta = {**meta, "top_k": int(top.indices.shape[-1]), "shape": list(top.indices.shape),
            "captured_mass": round(top.captured_mass, 6), "format": FORMAT}
    (out / META).write_text(json.dumps(meta, indent=1))
    return meta


def read(cache: Path) -> tuple[np.ndarray, mx.array, mx.array, dict]:
    """(tokens [N, S] int32 numpy, indices, logprobs, meta) of a cache."""
    cache = Path(cache)
    meta = json.loads((cache / META).read_text())
    toks = np.array(mx.load(str(cache / TOKENS))["tokens"])
    t = mx.load(str(cache / TOPK))
    return toks, t["indices"], t["logprobs"], meta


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
    s = mx.take_along_axis(student_logits.astype(mx.float32), t_idx, axis=-1) / temperature
    t = t_lp.astype(mx.float32) / temperature
    s = s - mx.logsumexp(s, axis=-1, keepdims=True)
    t = t - mx.logsumexp(t, axis=-1, keepdims=True)
    return mx.sum(mx.exp(t) * (t - s), axis=-1)
