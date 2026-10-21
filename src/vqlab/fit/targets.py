"""Distillation targets: a teacher's top-k over calibration rows, as a run
reads it and as `fit distill targets` writes it.

A targets cache is a `score kl` cache (core/source/topk_cache.py: the file
format, the teacher pass and the KLs) plus the meta fields that say what it
IS: its source (the teacher's own generations, or a scored `generate` file
by content hash), its seeds, its shape, its diversity. `split_done` reads
that identity back, so a retried `targets` keeps a finished split and
refuses anything else in its place.

READING. `Targets` maps the top-k file and reads only the rows a batch
asks for: a 602 x 4096 x top-256 cache is ~3.8 GB of logprobs and ~7.6 GB
of indices, which a run must not hold resident next to the model.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from vqlab.core.artifacts.artifact import read_header
from vqlab.core.source import topk_cache
from vqlab.fit.vq_train import DistillError
from vqlab.util.fs import read_json

VALID = "valid"          # the held-out split's subdirectory (the canary)
SELFGEN = "teacher_selfgen"
SCORED_TEXT = "teacher_scored_text"
_NP = {"I32": np.int32, "F16": np.float16, "F32": np.float32}

Batch = tuple[mx.array, mx.array, mx.array]     # tokens, teacher indices, logprobs


def _mapped(path: Path, key: str) -> np.ndarray:
    """One tensor of a safetensors file as a read-only memory map."""
    header, base = read_header(path, with_base=True)
    t = header[key]
    start, _ = t["data_offsets"]
    return np.memmap(path, dtype=_NP[t["dtype"]], mode="r", offset=base + start,
                     shape=tuple(t["shape"]))


@dataclass(frozen=True)
class Targets:
    """A top-k cache opened for training or a canary. Tokens are in memory
    (small); the top-k is memory-mapped and read per batch."""
    tokens: np.ndarray       # [N, S] int32, S = the prefix
    indices: np.ndarray      # mapped [N, S_cache, k] int32
    logprobs: np.ndarray     # mapped [N, S_cache, k] float16
    meta: dict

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
        return cls(toks[:n, :s], _mapped(top, "indices")[:n],
                   _mapped(top, "logprobs")[:n], meta)

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def seq_len(self) -> int:
        return self.tokens.shape[1]

    def batch(self, rows: np.ndarray | range) -> Batch:
        """Rows `rows` (in that order) -> (tokens, indices, logprobs) arrays,
        read from the map now."""
        r = np.asarray(rows)
        s = self.seq_len
        return (mx.array(self.tokens[r]), mx.array(np.asarray(self.indices[r, :s])),
                mx.array(np.asarray(self.logprobs[r, :s])))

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


def split_done(d: Path, n_rows: int, seq_len: int, top_k: int, gen_seed: int,
               source: str = SELFGEN, text_sha256: str | None = None) -> bool:
    """A split written by an earlier attempt with the same settings is kept
    (a queue retry resumes); any other content in its place is refused. A
    scored-text split must also have scored the same text (its sha256)."""
    if not (d / topk_cache.META).exists():
        if d.exists() and any(f.name != VALID for f in d.iterdir()):
            raise DistillError(f"{d} holds files but no cache meta; give a new --out")
        return False
    m = read_json(d / topk_cache.META)
    want = {"source": source, "num_samples": n_rows, "seq_len": seq_len, "top_k": top_k}
    if source == SELFGEN:
        want["gen_seed"] = gen_seed if gen_seed >= 0 else "unseeded"
    else:
        want["text_sha256"] = text_sha256
    unseeded = source == SELFGEN and gen_seed < 0
    if any(m.get(k) != v for k, v in want.items()) or unseeded:
        raise DistillError(f"{d} is a different (or unseeded) targets cache; give a new "
                           f"--out")
    return True


def score_split(model, rows: np.ndarray, d: Path, top_k: int, batch_size: int,
                identity: dict, progress=None) -> dict:
    """The teacher's top-k over `rows` (topk_cache.teacher_topk) written to
    `d` with `identity` (source, seeds or text hash, split, numerics) plus
    the shape and diversity every targets split records -> the meta."""
    top = topk_cache.teacher_topk(model, rows, top_k, batch_size, progress)
    flat = rows.reshape(-1).tolist()
    return topk_cache.write(d, rows, top, {
        **identity, "num_samples": len(rows), "seq_len": int(rows.shape[1]),
        "batch_size": batch_size,
        "diversity": {"distinct_2": round(distinct_ngrams(flat, 2), 4),
                      "distinct_3": round(distinct_ngrams(flat, 3), 4)}})
