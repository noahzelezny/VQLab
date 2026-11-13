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

LENGTH BUCKETS (`targets --buckets`, one conversation per row). A single
cache pads every row to its longest: F217's answers ran to ~16.4k tokens
while most are ~2k, so one [N, 16384] cache costs ~8x the memory and
compute for nothing. A bucketed split is a directory of ordinary caches,
one per row length (`b<size>/`, each with its own identity carrying the
bucket), each conversation whole in the smallest bucket that holds it, one
longer than the largest dropped and counted, never clipped; `buckets.json`
(BUCKETS, written last) names the buckets, the rule, the counts and each
bucket meta's sha256. The valid split is bucketed the same way under
`valid/`. `open_targets` reads either layout; `Bucketed` is the set.

MERGING (`fit distill targets-merge`). New conversations join a finished
bucketed split without rewriting a byte of top-k: the added split (built
with its own --out, any buckets) is moved inside the main one and the
manifest maps a row length to EVERY cache of it (`caches`: a dir, or a
list of dirs relative to the split). A size's caches open as one
`Targets` (`Targets.join`), so a step samples across them as if they
were one cache. `merge_split` refuses an added split whose teacher,
numerics, top-k, student template, dropped ids or loss weights differ
(`MERGE_KEYS`): a run trains on one objective. The manifest keeps the
main identity (what an export names, and what keeps a rerun of
`targets` into the folder refused) and lists every merged identity
under `sources`.
"""
from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from vqlab.core.source import topk_cache
from vqlab.fit import selfgen
from vqlab.fit.vq_train import DistillError
from vqlab.util.fs import PARTIAL, read_json, write_json_atomic
from vqlab.util.hashing import sha256_file

VALID = "valid"          # the held-out split's subdirectory (the canary)
SELFGEN = "teacher_selfgen"
SCORED_TEXT = "teacher_scored_text"
PARTIAL_IDENTITY = "identity.json"
# a partial's resume source, the teacher's rows under their own name: a
# cross-template split rewrites TOKENS with the student's rows before it is
# renamed in, and a resume reading TOKENS would re-score the student's rows
PARTIAL_ROWS = "teacher_rows.safetensors"
# what a split dir may hold before its cache lands: the valid split, and the
# self-generated text (and its record) the split is scored from
KEPT = {VALID, selfgen.SELFGEN_TEXT, selfgen.answer_record_path(Path(selfgen.SELFGEN_TEXT)).name}

BUCKETS = "buckets.json"     # a bucketed split's manifest
# identity keys every merged split must share: what a run's objective and
# vocabulary depend on (each cache meta's top_k is compared besides). NOT
# score_chunk: a prefill in pieces is the same causal forward (bit-identical
# on the tiny models), so a split scored chunked joins a one-pass one; each
# source's own chunk stays readable under the manifest's `sources`
# streamed: stream-score's layer-streamed teacher (one row at a time through
# each layer, pad-free) is a different harness from targets' resident
# batched forward, so the two never join one split (one harness per number)
MERGE_KEYS = ("teacher", "numerics", "source", "chat_wrapped", "student_template_sha256",
              "loss_weights", "drop_ids", "answer_end", "streamed")
BUCKET_RULE = ("each conversation whole in the smallest bucket whose row holds its "
               "prompt + answer under both templates; longer than the largest: dropped "
               "and counted, never clipped")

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
    def load(cls, cache: Path, rows: int | None = None, prefix: int = 0,
             strict: bool = False) -> Targets:
        """`rows` caps the row count; `prefix` keeps each row's first `prefix`
        positions only (0: all). A prefix is exact: the teacher's top-k at
        position p saw positions 0..p, which the prefix keeps. A window
        starting later would not (the student would see less context than
        the teacher did). The row is as long as the cache's top-k positions
        (a token file one longer would otherwise reach a position the
        teacher never scored). A prefix past it keeps the whole row, or with
        `strict` (a run's training targets) is refused."""
        cache = Path(cache)
        meta = read_json(cache / topk_cache.META)
        toks = np.array(mx.load(str(cache / topk_cache.TOKENS))["tokens"])
        top = cache / topk_cache.TOPK
        idx = topk_cache.mapped(top, "indices")
        row = min(toks.shape[1], idx.shape[1])
        if strict and prefix > row:
            raise DistillError(f"--prefix {prefix} is longer than {cache}'s rows ({row} "
                               f"positions the teacher scored)")
        n = len(toks) if rows is None else min(rows, len(toks))
        s = min(prefix, row) if prefix else row
        w = topk_cache.read_weights(cache)
        return cls(toks[:n, :s], idx[:n], topk_cache.mapped(top, "logprobs")[:n], meta,
                   None if w is None else w[:n, :s])

    @classmethod
    def join(cls, parts: Sequence[Targets]) -> Targets:
        """Caches of one row length as one: tokens and weights concatenated
        (small), the top-k maps read through `RowConcat` (nothing copied).
        The meta is the first part's; `merge_split` refused any part whose
        objective differs."""
        if len(parts) == 1:
            return parts[0]
        if len({p.seq_len for p in parts}) != 1:
            raise DistillError("joined caches must share a row length")
        if len({p.weights is None for p in parts}) != 1:
            raise DistillError("joined caches must all carry loss weights, or none")
        w = None if parts[0].weights is None else np.concatenate([p.weights for p in parts])
        return cls(np.concatenate([p.tokens for p in parts]),
                   RowConcat([p.indices for p in parts]),
                   RowConcat([p.logprobs for p in parts]), parts[0].meta, w)

    def head(self, rows: int) -> Targets:
        """The first `rows` rows (a canary's cap)."""
        return Targets(self.tokens[:rows], self.indices[:rows], self.logprobs[:rows],
                       self.meta, None if self.weights is None else self.weights[:rows])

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

    def positions(self) -> float:
        """The positions a mean over this cache counts: its loss weights'
        sum, or every position (how canaries pool across buckets)."""
        return float(self.weights.sum()) if self.weights is not None else self.tokens.size

    def max_index(self) -> int:
        """The largest teacher token id in row 0 (a vocabulary check)."""
        return int(np.asarray(self.indices[0, :self.seq_len]).max())


class RowConcat:
    """Memory-mapped [N_i, S, k] arrays read as one [sum N_i, S, k] along
    rows, so caches of one size join without a copy. Supports what a run
    indexes with: `[rows]` or `[rows, cols]` (rows an int, a slice or an
    array; a bare row slice stays lazy) and `.shape`."""

    def __init__(self, parts: Sequence[np.ndarray | RowConcat]) -> None:
        self.parts = list(parts)
        self.starts = np.cumsum([0] + [len(p) for p in self.parts])

    @property
    def shape(self) -> tuple[int, ...]:
        return (len(self), *self.parts[0].shape[1:])

    def __len__(self) -> int:
        return int(self.starts[-1])

    def __getitem__(self, key):
        rows, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        if isinstance(rows, slice) and not rest and rows.indices(len(self))[2] == 1:
            lo, hi, _ = rows.indices(len(self))
            return RowConcat([p[max(0, lo - s):max(0, hi - s)]
                              for p, s in zip(self.parts, self.starts, strict=False)])
        picked = np.arange(len(self))[rows]
        flat = np.atleast_1d(picked)
        which = np.searchsorted(self.starts, flat, side="right") - 1
        out = np.stack([np.asarray(self.parts[i][(int(r - self.starts[i]), *rest)])
                        for i, r in zip(which, flat, strict=True)])
        return out[0] if np.ndim(picked) == 0 else out


def parse_buckets(spec: str) -> tuple[int, ...]:
    """`--buckets 4096,8192,16384` -> the row lengths, ascending; refuses a
    repeated, non-positive or unparsable one."""
    try:
        sizes = [int(x) for x in spec.split(",") if x.strip()]
    except ValueError as e:
        raise DistillError(f"--buckets {spec!r}: give row lengths like 4096,8192") from e
    if not sizes or min(sizes) <= 0 or len(set(sizes)) != len(sizes):
        raise DistillError(f"--buckets {spec!r}: give distinct positive row lengths")
    return tuple(sorted(sizes))


def rows_for(batch_size: int, sizes: Sequence[int]) -> list[int]:
    """Rows a batch takes in each bucket of `sizes` (ascending) when
    `batch_size` is its rows at the shortest: max(1, batch x shortest //
    size), about constant padded tokens. One rule for the teacher's
    targets batches, score kl's and a training step's."""
    return [max(1, batch_size * sizes[0] // s) for s in sizes]


def bucket_dir(size: int) -> str:
    """A bucket's cache directory under its split."""
    return f"b{size}"


def is_bucketed(path: Path) -> bool:
    return (Path(path) / BUCKETS).exists()


def meta_file(path: Path) -> Path:
    """The file that says what a targets split IS: a cache's meta, or a
    bucketed split's manifest (which carries every bucket meta's sha256)."""
    return Path(path) / (BUCKETS if is_bucketed(path) else topk_cache.META)


def read_meta(path: Path) -> dict:
    """A split's meta: a cache's own, or a bucketed split's source identity
    with its buckets (what an export's build record names)."""
    if not is_bucketed(path):
        return read_json(Path(path) / topk_cache.META)
    m = read_json(Path(path) / BUCKETS)
    return {**m["identity"], "buckets": m["buckets"],
            **({"sources": m["sources"]} if "sources" in m else {})}


def unvalidated(path: Path) -> bool:
    """Whether a split's teacher top-k came from a streamed scorer that had
    not passed rule 5 (stream_score stamps its source "unvalidated"), in
    its own identity or any merged source's."""
    m = read_meta(path)
    srcs = m.get("sources") or []
    return bool(m.get("unvalidated")) or any(
        isinstance(s, dict) and s.get("unvalidated") for s in srcs)


def size_caches(path: Path) -> dict[int, list[Path]]:
    """A bucketed split's caches by row length, shortest first: a size's
    manifest entry is one dir, or a list of them after `merge_split`."""
    path = Path(path)
    caches = read_json(path / BUCKETS)["caches"]
    # a merged valid/'s entries climb out (`../<name>/valid/b<size>`); they
    # were written lexically, so they are read lexically (normpath), not
    # through whatever a symlinked split dir's parent happens to be
    return {int(b): [Path(os.path.normpath(path / c)) for c in ([v] if isinstance(v, str) else v)]
            for b, v in sorted(caches.items(), key=lambda kv: int(kv[0]))}


def cache_dirs(path: Path) -> list[Path]:
    """The caches a split is made of: itself, or a bucketed split's
    non-empty buckets, shortest first (a merged size's caches in order)."""
    path = Path(path)
    if not is_bucketed(path):
        return [path]
    return [c for cs in size_caches(path).values() for c in cs]


def write_manifest(d: Path, identity: dict, buckets: Sequence[int], rows: Mapping[int, int],
                   dropped: int, longest_dropped: int, refused: Mapping[str, int]) -> dict:
    """A bucketed split's buckets.json, written once every bucket cache is
    in place (`rows`: bucket -> conversations; an empty bucket has no
    cache): the source identity, the rule, the counts, each meta's sha256."""
    caches = {str(b): bucket_dir(b) for b in buckets if rows.get(b)}
    m = {"identity": identity, "buckets": sorted(buckets), "rule": BUCKET_RULE,
         "rows": {str(b): rows.get(b, 0) for b in buckets},
         "dropped_too_long": dropped, "longest_dropped": longest_dropped,
         "refused": dict(refused), "caches": caches,
         "meta_sha256": dict(zip(caches, _meta_shas(d, caches.values()), strict=True))}
    write_json_atomic(Path(d) / BUCKETS, m)
    return m


def _meta_shas(d: Path, caches: Iterable[str]) -> list[str]:
    """Each cache's meta sha256, the caches relative to the split `d`."""
    return [sha256_file(Path(d) / c / topk_cache.META) for c in caches]


def cache_disk_bytes(rows: int, seq_len: int, top_k: int) -> int:
    """What one cache's files hold: its tokens and loss weights (4 bytes a
    position each) and its top-k (int32 indices, fp16 logprobs)."""
    return rows * seq_len * (8 + top_k * 6)


def valid_split(cache: Path) -> list[Path]:
    """The split's held-out split, if it has one (a cache or bucketed)."""
    v = Path(cache) / VALID
    return [v] if (v / topk_cache.META).exists() or is_bucketed(v) else []


@dataclass(frozen=True)
class Bucketed:
    """A bucketed split opened for training or a canary: one `Targets` per
    non-empty bucket, shortest first. A batch is drawn from ONE bucket, so
    its rows share a padded length (distill_train.BucketSchedule)."""
    caches: tuple[Targets, ...]
    manifest: dict

    @classmethod
    def load(cls, path: Path, rows: int | None = None) -> Bucketed:
        """`rows` caps the TOTAL row count (a canary's): shared among the
        buckets in proportion to their rows, at least one each. A size
        with several caches (`merge_split`) opens as one joined cache."""
        sets = [Targets.join([Targets.load(d) for d in ds])
                for ds in size_caches(path).values()]
        if rows is not None:
            n = [len(t) for t in sets]
            sets = [t.head(max(1, rows * k // sum(n))) for t, k in zip(sets, n, strict=True)]
        return cls(tuple(sets), read_json(Path(path) / BUCKETS))

    @property
    def sizes(self) -> list[int]:
        return [t.seq_len for t in self.caches]

    @property
    def seq_len(self) -> int:
        """The longest row (what a step is priced at)."""
        return self.sizes[-1]

    @property
    def meta(self) -> dict:
        return self.caches[0].meta

    def __len__(self) -> int:
        return sum(len(t) for t in self.caches)

    def max_index(self) -> int:
        return max(t.max_index() for t in self.caches)


def open_targets(path: Path, rows: int | None = None, prefix: int = 0,
                 strict: bool = False) -> Targets | Bucketed:
    """A split as a run reads it: one cache, or a bucketed set (`prefix`
    would clip a bucket's rows, so it is refused there)."""
    if not is_bucketed(path):
        return Targets.load(path, rows, prefix, strict)
    if prefix:
        raise DistillError(f"{path} is length-bucketed: --prefix would clip its rows")
    return Bucketed.load(path, rows)


def _merge_refusals(main: Path, added: Path) -> list[str]:
    """Why `added` cannot join `main` (empty: it can): a MERGE_KEYS
    identity key, or the cache metas' top-k, that differs."""
    mi, ai = read_json(main / BUCKETS)["identity"], read_json(added / BUCKETS)["identity"]
    why = [k for k in MERGE_KEYS if mi.get(k) != ai.get(k)]
    # a streamed hybrid's metric is chunk-dependent (its recurrent state
    # carries across chunks, F111/F112), so streamed splits join only at
    # one chunk
    if (mi.get("streamed") or ai.get("streamed")) and \
            mi.get("score_chunk") != ai.get("score_chunk"):
        why.append("score_chunk")
    ks = {read_json(c / topk_cache.META)["top_k"] for c in cache_dirs(main) + cache_dirs(added)}
    return why + (["top_k"] if len(ks) > 1 else [])


def _merged_manifest(d: Path, added: Path) -> dict:
    """`d`'s manifest with `added`'s caches (already inside the folder)
    joined: buckets united, rows, drops and refusals summed (the longest
    drop the larger), cache paths relative to `d`, each cache meta's
    sha256 by path. With no manifest at `d` yet, `added`'s becomes it."""
    a = read_json(added / BUCKETS)
    m = read_json(d / BUCKETS) if (d / BUCKETS).exists() else {
        **a, "buckets": [], "rows": {}, "dropped_too_long": 0, "longest_dropped": 0,
        "refused": {}, "caches": {}, "sources": []}
    sizes = sorted({*m["buckets"], *a["buckets"]})
    caches: dict[str, list[str]] = {}
    for split in ([d] if m["caches"] else []) + [added]:
        for b, ds in size_caches(split).items():
            caches.setdefault(str(b), []).extend(os.path.relpath(c, d) for c in ds)
    flat = [c for cs in caches.values() for c in cs]
    refused = dict(m["refused"])
    for k, v in a["refused"].items():
        refused[k] = refused.get(k, 0) + v
    return {**m, "buckets": sizes,
            "rows": {str(b): m["rows"].get(str(b), 0) + a["rows"].get(str(b), 0)
                     for b in sizes},
            "dropped_too_long": m["dropped_too_long"] + a["dropped_too_long"],
            "longest_dropped": max(m["longest_dropped"], a["longest_dropped"]),
            "refused": refused,
            "sources": [*m.get("sources", [m["identity"]]), a["identity"]],
            "caches": {b: caches[b] for b in sorted(caches, key=int)},
            "meta_sha256": dict(zip(flat, _meta_shas(d, flat), strict=True))}


def _merge_pairs(main: Path, added: Path, dest: Path) -> list[tuple[Path, Path]]:
    """The (split, split joining it) pairs a merge rewrites, checked: the
    main pair and, when `added` has a valid/, the valid pair. Refuses a
    non-bucketed side (or a non-bucketed valid/ on either), `main` itself
    or a folder holding it, a taken `name`, an already merged folder or a
    differing objective (`_merge_refusals`)."""
    for d in (main, added):
        if not is_bucketed(d):
            raise DistillError(f"{d} is not a length-bucketed split (no {BUCKETS})")
    if main.resolve() == added.resolve() or main.resolve().is_relative_to(added.resolve()):
        raise DistillError(f"{added} cannot join {main}: it is {main} or holds it")
    if dest.exists() and added.resolve() != dest.resolve():
        raise DistillError(f"{dest} exists: give another --name")
    if _holds(main, dest):
        raise DistillError(f"{dest} is already merged into {main}")
    pairs = [(main, added)]
    if valid_split(added):
        for v in (added / VALID, *valid_split(main)):
            if not is_bucketed(v):
                raise DistillError(f"{v} is not length-bucketed: the valid splits cannot join")
        pairs.append((main / VALID, added / VALID))
    for d, a in pairs:
        if (d / BUCKETS).exists() and (why := _merge_refusals(d, a)):
            raise DistillError(f"{a} cannot join {d}: {', '.join(why)} differ")
    return pairs


def merge_split(main: Path, added: Path, name: str) -> Path:
    """Fold the bucketed split `added` (and its valid/) into `main`, no
    tensor rewritten: every pair checked first (`_merge_pairs`), `added`
    moved to `main/name` (a rename: same volume, nothing copied), then
    valid/'s manifest and LAST the main one rewritten atomically, so a
    crash before that leaves `main` reading as it was. A rerun after such
    a crash finishes the merge: `added` is gone, and the split already
    under `main/name` is taken as it -> where `added` now lives."""
    main, added = Path(main), Path(added)
    dest = main / name
    if not added.exists() and is_bucketed(dest):
        added = dest                 # moved by a run that died before its manifests
    pairs = _merge_pairs(main, added, dest)
    if added.resolve() != dest.resolve():
        try:
            added.rename(dest)
        except OSError as e:
            raise DistillError(f"cannot move {added} into {main} ({e}): it must be on "
                               f"the same volume, nothing is copied") from e
    for d, a in reversed(pairs):
        if not _holds(d, dest):      # a rerun after a crash: valid/ may be done
            d.mkdir(exist_ok=True)
            write_json_atomic(d / BUCKETS, _merged_manifest(d, dest / a.relative_to(added)))
    return dest


def _holds(d: Path, dest: Path) -> bool:
    """Whether the split `d`'s manifest already names a cache under `dest`."""
    return is_bucketed(d) and any(c.resolve().is_relative_to(dest.resolve())
                                  for c in cache_dirs(d))


def distinct_ngrams(ids: list[int], n: int) -> float:
    """Distinct n-gram rate: a narrow, repetitive pool scores low."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


def split_identity(source_fields: dict, split: str, seq_len: int, top_k: int,
                   batch_size: int) -> dict:
    """Everything that decides a split's numbers: the source's fields
    (teacher, seeds or text hash, temp, numerics, the prefill `score_chunk`
    when the teacher scored in pieces, ...), which split, its row length,
    the top-k and the teacher's batch size (batch composition shifts
    logits, F87). `split_done` compares every key of it."""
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
                student: StudentRows | None = None,
                topk: topk_cache.BatchTopK | None = None) -> dict | None:
    """Score one split into `d` unless `split_done` keeps it (-> None):
    `rows()` (called only when the partial does not hold them yet) through
    the teacher, batch by batch, into `d`.partial, renamed to `d` when
    whole -> the meta. `check()` runs before every teacher batch (a kill
    or a pause there keeps the batches done); `record` joins the meta
    without being identity (e.g. the memory preflight). With `student`,
    each batch's top-k is moved onto the student's rows as it is scored,
    and the cache holds the student's tokens and loss weights. `topk`
    replaces the teacher forward of each batch (topk_cache.BatchTopK)."""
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
        None if student is None else student.transform, identity.get("score_chunk", 0),
        topk)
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
