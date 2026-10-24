"""Distillation targets: a teacher's top-k over calibration rows, as a run
reads it and as `fit distill targets` writes it.

A targets cache is a `score kl` cache (core/source/topk_cache.py: the file
format, the teacher pass and the KLs) plus the meta fields that say what it
IS: its source (the teacher's own generations, or a scored `generate` file
by content hash), its seeds, its shape, its diversity. `split_identity`
builds that identity in one place and `split_done` reads every key of it
back, so a retried `targets` keeps a finished split and refuses anything
else in its place.

WRITING. `write_split` scores a split into `<split>.partial` (its rows,
then each teacher batch as its own file, topk_cache.write_sharded) and
renames it into place whole: a killed run leaves no half cache where a
reader looks, and its rerun keeps the rows and batches already paid for
when the identity matches (a partial of any other identity is discarded).

READING. `Targets` maps the top-k file and reads only the rows a batch
asks for: a 602 x 4096 x top-256 cache is ~3.8 GB of logprobs and ~7.6 GB
of indices, which a run must not hold resident next to the model.
"""
from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from vqlab.core.source import topk_cache
from vqlab.fit import selfgen
from vqlab.fit.vq_train import DistillError
from vqlab.util.fs import read_json, write_json_atomic

VALID = "valid"          # the held-out split's subdirectory (the canary)
SELFGEN = "teacher_selfgen"
SCORED_TEXT = "teacher_scored_text"
PARTIAL = ".partial"     # a split being written: <split>.partial, renamed when whole
PARTIAL_IDENTITY = "identity.json"
# a partial's resume source, the teacher's rows under their own name: a
# cross-template split rewrites TOKENS with the student's rows before it is
# renamed in, and a resume reading TOKENS would re-score the student's rows
PARTIAL_ROWS = "teacher_rows.safetensors"
# what a split dir may hold before its cache lands: the valid split, and the
# self-generated text (and its record) the split is scored from
KEPT = {VALID, selfgen.SELFGEN_TEXT, selfgen.answer_record_path(Path(selfgen.SELFGEN_TEXT)).name}

# tokens, teacher indices, logprobs, loss weights (None: the cache has none)
Batch = tuple[mx.array, mx.array, mx.array, mx.array | None]


@dataclass(frozen=True)
class Targets:
    """A top-k cache opened for training or a canary. Tokens are in memory
    (small); the top-k is memory-mapped and read per batch."""
    tokens: np.ndarray       # [N, S] int32, S = the prefix
    indices: np.ndarray      # mapped [N, S_cache, k] int32
    logprobs: np.ndarray     # mapped [N, S_cache, k] float16
    meta: dict
    weights: np.ndarray | None = None   # [N, S] float32 loss weights (topk_cache.WEIGHTS)

    @classmethod
    def load(cls, cache: Path, rows: int | None = None, prefix: int = 0) -> Targets:
        """`rows` caps the row count; `prefix` keeps each row's first `prefix`
        positions only (0: all). A prefix is exact: the teacher's top-k at
        position p saw positions 0..p, which the prefix keeps. A window
        starting later would not (the student would see less context than
        the teacher did)."""
        cache = Path(cache)
        meta = read_json(cache / topk_cache.META)
        toks = np.array(mx.load(str(cache / topk_cache.TOKENS))["tokens"])
        n = len(toks) if rows is None else min(rows, len(toks))
        s = toks.shape[1] if not prefix else min(prefix, toks.shape[1])
        top = cache / topk_cache.TOPK
        w = topk_cache.read_weights(cache)
        return cls(toks[:n, :s], topk_cache.mapped(top, "indices")[:n],
                   topk_cache.mapped(top, "logprobs")[:n], meta,
                   None if w is None else w[:n, :s])

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def seq_len(self) -> int:
        return self.tokens.shape[1]

    def batch(self, rows: np.ndarray | range) -> Batch:
        """Rows `rows` (in that order) -> (tokens, indices, logprobs, loss
        weights or None) arrays, read from the map now."""
        r = np.asarray(rows)
        s = self.seq_len
        return (mx.array(self.tokens[r]), mx.array(np.asarray(self.indices[r, :s])),
                mx.array(np.asarray(self.logprobs[r, :s])),
                None if self.weights is None else mx.array(self.weights[r]))

    def max_index(self) -> int:
        """The largest teacher token id in row 0 (a vocabulary check)."""
        return int(np.asarray(self.indices[0, :self.seq_len]).max())


def valid_split(cache: Path) -> list[Path]:
    """The cache's held-out split, if it has one."""
    v = Path(cache) / VALID
    return [v] if (v / topk_cache.META).exists() else []


def distinct_ngrams(ids: list[int], n: int) -> float:
    """Distinct n-gram rate: a narrow, repetitive pool scores low."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


LOGIT_COPIES = 2       # a batch's bf16 logits, and topk_cache's fp32 slice work (~2x)


def memory_estimate(teacher_bytes: int, batch_size: int, seq_len: int, vocab: int) -> int:
    """Bytes the targets pass peaks at: the teacher's weights plus one
    batch's full-vocab logits (bf16) and topk_cache's fp32 position slices
    (POSITION_SLICE x vocab, logprobs and their partition)."""
    logits = batch_size * seq_len * vocab * 2
    slices = batch_size * min(seq_len, topk_cache.POSITION_SLICE) * vocab * 4 * LOGIT_COPIES
    return teacher_bytes + logits + slices


def split_identity(source_fields: dict, split: str, seq_len: int, top_k: int,
                   batch_size: int) -> dict:
    """Everything that decides a split's numbers: the source's fields
    (teacher, seeds or text hash, temp, numerics, ...), which split, its
    row length, the top-k and the teacher's batch size (batch composition
    shifts logits, F87). `split_done` compares every key of it."""
    return {**source_fields, "split": split, "seq_len": seq_len, "top_k": top_k,
            "batch_size": batch_size}


def _unseeded(identity: dict) -> bool:
    return identity.get("gen_seed") == "unseeded" and identity.get("source") == SELFGEN


def split_done(d: Path, identity: dict, n_rows: int) -> bool:
    """A split written by an earlier attempt with this identity and row count
    is kept (a queue retry resumes); any other content in its place is
    refused, naming the keys that differ. An unseeded self-generated split
    cannot be matched and is always refused."""
    if not (d / topk_cache.META).exists():
        if d.exists() and any(f.name not in KEPT for f in d.iterdir()):
            raise DistillError(f"{d} holds files but no cache meta; remove it or give a "
                               f"new --out")
        return False
    m = read_json(d / topk_cache.META)
    want = {**identity, "num_samples": n_rows}
    diff = sorted(k for k, v in want.items() if m.get(k) != v)
    if diff or _unseeded(identity):
        why = f"{', '.join(diff)} differ" if diff else "it is unseeded"
        raise DistillError(f"{d} is a different targets cache ({why}); give a new --out "
                           f"or remove it")
    return True


@dataclass(frozen=True)
class StudentRows:
    """A cross-template split's student side (fit/cross_template.py): the
    rows the student trains on, their loss weights, and the transform that
    moves each teacher batch's top-k onto them."""
    tokens: np.ndarray                  # [N, S] int32
    weights: np.ndarray                 # [N, S] float32
    transform: topk_cache.Transform
    accept: Callable[[dict], object]    # refuses the finished meta before it is renamed in


def write_split(model, d: Path, identity: dict, n_rows: int,
                rows: Callable[[], np.ndarray], progress=None,
                check: Callable[[], None] | None = None,
                record: dict | None = None,
                student: StudentRows | None = None) -> dict | None:
    """Score one split into `d` unless `split_done` keeps it (-> None):
    `rows()` (called only when the partial does not hold them yet) through
    the teacher, batch by batch, into `d`.partial, renamed to `d` when
    whole -> the meta. `check()` runs before every teacher batch (a kill
    or a pause there keeps the batches done); `record` joins the meta
    without being identity (e.g. the memory preflight). With `student`,
    each batch's top-k is moved onto the student's rows as it is scored,
    and the cache holds the student's tokens and loss weights."""
    if split_done(d, identity, n_rows):
        return None
    part = d.with_name(d.name + PARTIAL)
    want = {**identity, "num_samples": n_rows}
    # discarded too: a partial without PARTIAL_ROWS (an older layout, whose
    # TOKENS may already hold the student's rows)
    if part.exists() and (_unseeded(identity) or not (part / PARTIAL_IDENTITY).exists()
                          or not (part / PARTIAL_ROWS).exists()
                          or read_json(part / PARTIAL_IDENTITY) != want):
        shutil.rmtree(part)
    if (part / PARTIAL_IDENTITY).exists():
        toks = np.array(mx.load(str(part / PARTIAL_ROWS))["tokens"])
    else:
        toks = rows()
        part.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(part / PARTIAL_ROWS), {"tokens": mx.array(toks)})
        # last: a partial without its identity (killed before here) is discarded
        write_json_atomic(part / PARTIAL_IDENTITY, want)
    flat = toks.reshape(-1).tolist()
    meta = topk_cache.write_sharded(model, toks, identity["top_k"], identity["batch_size"],
                                    part, {
        **(record or {}), **identity, "num_samples": len(toks),
        "diversity": {"distinct_2": round(distinct_ngrams(flat, 2), 4),
                      "distinct_3": round(distinct_ngrams(flat, 3), 4)}}, progress, check,
        None if student is None else student.transform)
    if student is not None:
        mx.save_safetensors(str(part / topk_cache.TOKENS), {"tokens": mx.array(student.tokens)})
        topk_cache.write_weights(part, student.weights)
        student.accept(meta)
    (part / PARTIAL_IDENTITY).unlink()
    (part / PARTIAL_ROWS).unlink()
    if d.exists():       # split_done allowed only KEPT files here
        for f in part.iterdir():
            f.rename(d / f.name)
        part.rmdir()
    else:
        part.rename(d)
    return meta
