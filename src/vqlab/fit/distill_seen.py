"""Which target rows earlier distillation runs consumed (`train --skip-seen-from`).

A run's data order is a pure function of its records (distill_train:
`BucketSchedule.at(seed, step)` for a bucketed set, `batch_rows` for one
cache), so the rows a finished or paused run drew are replayed from its
run.json and state.json with the trainer's own order code, never a second
copy of it. A new run named with `--skip-seen-from RUN[:STEP],...` trains
on the complement: per bucket, the rows none of those runs drew in their
first STEP steps (default: every step state.json commits, `state.step`,
including a canary-stopped run's steps past its best_step; pin a smaller
STEP to count fewer).

The new run records `skip_seen` in its run.json: each source run, the steps
counted and the distinct real row ids it consumed per bucket, the bucket
totals, the unseen counts and the subset's sha256. That is enough to rebuild
the subset from the record alone, so a later `--skip-seen-from` of THIS run
replays it too (its draws map through the subset to real cache rows).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vqlab.fit import distill_export, distill_train
from vqlab.fit.targets import Bucketed, Targets, meta_file
from vqlab.fit.vq_train import DistillError
from vqlab.util.fs import read_json
from vqlab.util.hashing import sha256_file


@dataclass(frozen=True)
class Shape:
    """The targets a run draws from: each bucket's row length and row count
    (one cache is one bucket), and its meta's sha256 (the targets identity
    run.json records)."""
    sizes: tuple[int, ...]
    totals: tuple[int, ...]
    meta_sha256: str
    bucketed: bool

    @classmethod
    def of(cls, path: Path, tg: Targets | Bucketed) -> Shape:
        """The shape of the targets opened from `path` as `tg`."""
        if isinstance(tg, Bucketed):
            return cls(tuple(tg.sizes), tuple(len(t) for t in tg.caches),
                       sha256_file(meta_file(path)), True)
        return cls((tg.seq_len,), (len(tg),), sha256_file(meta_file(path)), False)


@dataclass(frozen=True)
class SkipSeen:
    """`--skip-seen-from`'s result: the rows this run may draw (each
    bucket's real ids, ascending) and the run.json record that rebuilds them."""
    subset: list[np.ndarray]
    record: dict


def parse_specs(spec: str) -> list[tuple[Path, int]]:
    """`RUN[:STEP],RUN[:STEP]` -> [(run, step; 0: every committed step)],
    each read as `--tuned` is (distill_export.parse_tuned_spec)."""
    out = [distill_export.parse_tuned_spec(p.strip()) for p in spec.split(",") if p.strip()]
    if not out:
        raise DistillError("--skip-seen-from names no run")
    return out


def recorded_subset(rec: dict, shape: Shape) -> list[np.ndarray] | None:
    """The row subset a run trained on, rebuilt from its `skip_seen` record
    (the complement of every source's consumed rows) and checked against
    the sha256 it recorded; None for a run that drew from every row."""
    skip = rec.get("skip_seen")
    if skip is None:
        return None
    if tuple(skip["rows_total"]) != shape.totals:
        raise DistillError(f"it skipped rows of targets with {skip['rows_total']} rows per "
                           f"bucket; these have {list(shape.totals)}")
    counts = [np.zeros(n, np.int64) for n in shape.totals]
    for src in skip["from"]:
        for c, ids in zip(counts, src["consumed"], strict=True):
            np.add.at(c, np.asarray(ids, np.int64), 1)
    subset = _unseen(counts)
    if distill_train.index_sha256(subset) != skip["index_sha256"]:
        raise DistillError("its skip_seen record does not rebuild the subset it names "
                           "(index_sha256 differs)")
    return subset


def _unseen(counts: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Each bucket's rows drawn zero times (`counts`: draws per row), ascending."""
    return [np.flatnonzero(c == 0) for c in counts]


def _steps_done(run: Path, rec: dict) -> int:
    """The steps a run's state.json commits (a pipelined run's: its first
    stage's, every stage steps together)."""
    where = run / rec["stages"][0] if rec.get("stages") else run
    state = distill_train.State.read(where)
    if state is None:
        raise DistillError(f"no {distill_train.STATE} in {where}: it committed no step")
    return state.step


def draws(rec: dict, steps: int, shape: Shape) -> list[np.ndarray]:
    """Every real row id a run recorded as `rec` drew in its steps 0..steps-1,
    per bucket, repeats kept: replayed with the trainer's own order
    (`BucketSchedule.at`, `batch_rows`), refused when its records do not
    replay under this code."""
    cfg = rec.get("config", {})
    if "seed" not in cfg or "batch_size" not in cfg:
        raise DistillError("its run.json records no seed or batch size")
    seed, bs = int(cfg["seed"]), int(cfg["batch_size"])
    subset = recorded_subset(rec, shape)
    data = rec.get("data")
    if data is None:
        if shape.bucketed:
            raise DistillError("it records no bucket schedule, but the targets are bucketed")
        idx = None if subset is None else subset[0]
        n = shape.totals[0] if idx is None else len(idx)
        return [np.concatenate([distill_train.batch_rows(n, bs, seed, s, idx)
                                for s in range(steps)] or [np.zeros(0, np.int64)])]
    if not shape.bucketed:
        raise DistillError("it trained on a bucketed set; these targets are one cache")
    sched = distill_train.BucketSchedule.plan(shape.sizes, shape.totals, bs, subset)
    if sched.as_json() != data:
        raise DistillError(f"its data schedule does not replay under this code (recorded "
                           f"{data.get('n_rows')} rows, {data.get('rows_per_step')} a step; "
                           f"replayed {list(sched.n_rows)}, {list(sched.rows)})")
    out: list[list[np.ndarray]] = [[] for _ in shape.totals]
    for s in range(steps):
        b, ids = sched.at(seed, s)
        out[b].append(ids)
    return [np.concatenate(o) if o else np.zeros(0, np.int64) for o in out]


def replay(run: Path, step: int, shape: Shape) -> tuple[int, list[np.ndarray]]:
    """(steps counted, draws per bucket) of one named run, refused unless
    it trained on these very targets."""
    rec_file = run / distill_train.RUN_JSON
    if not rec_file.exists():
        raise DistillError(f"--skip-seen-from {run}: no {distill_train.RUN_JSON} in it")
    rec = read_json(rec_file)
    try:
        if rec.get("targets_meta_sha256") != shape.meta_sha256:
            raise DistillError("it trained on other targets (targets_meta_sha256 differs)")
        done = _steps_done(run, rec)
        if step > done:
            raise DistillError(f"it committed {done} steps, not {step}")
        steps = step or done
        return steps, draws(rec, steps, shape)
    except DistillError as e:
        raise DistillError(f"--skip-seen-from {run}: {e}") from e


def skip_seen(spec: str, path: Path, tg: Targets | Bucketed,
              log: Callable[[str], None]) -> SkipSeen:
    """`--skip-seen-from spec` against the targets at `path`: every named
    run replayed, the unseen rows per bucket and the record of them, the
    seen / seen-twice / unseen counts logged."""
    shape = Shape.of(path, tg)
    sources, counts = [], [np.zeros(n, np.int64) for n in shape.totals]
    for run, step in parse_specs(spec):
        steps, got = replay(run, step, shape)
        for c, ids in zip(counts, got, strict=True):
            np.add.at(c, ids, 1)
        sources.append({"run": str(run.resolve()), "steps": steps,
                        "consumed": [sorted(set(map(int, ids))) for ids in got]})
    subset = _unseen(counts)
    for size, c, sub in zip(shape.sizes, counts, subset, strict=True):
        log(f"skip-seen: bucket {size}: {int(np.count_nonzero(c))} seen "
            f"({int(np.count_nonzero(c > 1))} twice or more), {len(sub)} unseen")
    if not sum(map(len, subset)):
        raise DistillError("--skip-seen-from leaves no unseen row to train on")
    return SkipSeen(subset, {"from": sources, "rows_total": list(shape.totals),
                             "unseen": [len(s) for s in subset],
                             "index_sha256": distill_train.index_sha256(subset)})

