"""`fit distill eval`: a run's kept snapshots scored on held-out targets.

The question it answers: does the student keep getting closer to its
teacher on rows it never trained on as training goes on? Each step's
params are loaded onto ONE loaded base (distill_export.prepare_tuned, then
a plain update per step, as `--tuned RUN:STEP` applies them) and scored
with the trainer's own canary (distill_train.Canaries over a
stream_train.Streamed strategy: resident, or disk-paged one layer at a
time for a base larger than RAM, its pages never read or written). Step 0
is the base with no update (LoRA adapters at their zero init). No text is
generated and no artifact is written; the only file is a small JSON record.

What it is NOT: the release gate. The canary's top-k KL over a few held-out
rows is a curve, not a verdict (`score kl-snapshots` is the gate).
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

from vqlab.fit import distill_export, distill_train, stream_train, targets, vq_train
from vqlab.fit.distill_train import Canaries, TrainConfig
from vqlab.fit.vq_train import DistillError

log = logging.getLogger(__name__)

EVAL_JSON = "eval.json"     # the default record, beside the run's own files


class StepKL(NamedTuple):
    """One scored step: its KL per canary (pooled over a bucketed split's
    buckets), and the same against step 0."""
    step: int
    kl: list[float]
    delta: list[float]


def eval_steps(run: Path, spec: str | None) -> list[int]:
    """`--steps 0,50,...` (default: 0 and every kept snapshot) -> the steps
    in order, step 0 always first (the deltas' reference)."""
    steps = ({int(s) for s in spec.split(",") if s} if spec
             else set(distill_train.kept_steps(run)))
    return [0, *sorted(steps - {0})]


def eval_config(rec: dict) -> TrainConfig:
    """The TrainConfig a run's canary forward ran under (its groups and the
    chunk settings `Streamed.graph` takes); nothing here trains."""
    cfg = rec["config"]
    return TrainConfig(groups=frozenset(map(vq_train.Group, cfg["groups"])),
                       attn_chunk=cfg.get("attn_chunk", 0), scan_chunk=cfg.get("scan_chunk", 0),
                       mlp_chunk=cfg.get("mlp_chunk", 0),
                       cpu_stream_load=cfg.get("cpu_stream_load", False))


def snapshot_strategy(model: nn.Module, artifact: Path, cfg: TrainConfig, dtypes: dict,
                      stream: str) -> tuple[stream_train.Streamed, dict[str, mx.array]]:
    """A Streamed canary over `model` (its run's adapters already added:
    prepare_tuned) whose every layer's params are the pager's initial
    values -> (strategy, the base's own values of the trainable keys: step
    0's params). `stream` "disk" pages the layers from `artifact`'s shards
    (the model loaded lazy); anything else keeps them resident. Refuses a
    trainable key no layer stage owns: it would go unscored silently."""
    flat = dict(tree_flatten(model.parameters()))
    if missing := sorted(set(dtypes) - set(flat)):
        raise DistillError(f"the run trained tensors this model does not hold "
                           f"({missing[:3]} ...)")
    base = {k: flat[k] for k in dtypes}
    if stream == "disk":
        # the page root is never read or written (SnapshotPages): the
        # artifact dir itself, which exists, so nothing is created
        disk = stream_train.DiskPages(model, artifact, artifact, cfg.cpu_stream_load)
        disk.verify()
        pages: stream_train.Pages = stream_train.SnapshotPages(disk)
    else:
        pages = stream_train.HeldPages()
    strategy = stream_train.Streamed(model, cfg, pages, base, dtypes)
    owned = {k for keys in strategy.pager.keys for k in keys}
    if stray := sorted(set(dtypes) - owned):
        raise DistillError(f"trained tensors outside every decoder layer stage "
                           f"({stray[:3]} ...): the layer-wise canary cannot apply them")
    return strategy, base


def score_steps(strategy: stream_train.Streamed, canary: Canaries,
                params_at: Callable[[int], dict[str, mx.array]], steps: Sequence[int]
                ) -> list[StepKL]:
    """Each step's params (`params_at`, storage dtype) set as the pager's
    initial values and the canary evaluated -> one StepKL per step, deltas
    against the first (step 0)."""
    out: list[StepKL] = []
    for step in steps:
        strategy.pager.init = params_at(step)
        kl = canary.evaluate()[0]
        ref = out[0].kl if out else kl
        out.append(StepKL(step, kl, [k - r for k, r in zip(kl, ref, strict=True)]))
        log.info("step %d: %s mnats", step, ", ".join(f"{1000 * k:.3f}" for k in kl))
    return out


def snapshot_loader(run: Path, dtypes: dict, base: dict[str, mx.array]
                    ) -> Callable[[int], dict[str, mx.array]]:
    """step -> its params cast as `apply_tuned` casts them (step 0: `base`)."""
    ckpt = distill_export.checkpointer(run)

    def params_at(step: int) -> dict[str, mx.array]:
        if not step:
            return base
        return distill_train.storage_cast(distill_train.tuned_params(run, step, ckpt), dtypes)
    return params_at


def open_canaries(caches: Sequence[Path], rows: int, prefix: int) -> list:
    """Each cache opened as the trainer opens a canary (a bucketed split is
    one canary, pooled over its buckets)."""
    return [targets.open_targets(c, rows, prefix) for c in caches]


def default_caches(rec: dict) -> list[Path]:
    """The run's targets' held-out split; refused when it has none."""
    found = targets.valid_split(Path(rec["targets"]))
    if not found:
        raise DistillError(f"{rec['targets']} has no held-out valid/ split: pass --cache")
    return found


def format_table(rows: Sequence[StepKL], names: Sequence[str]) -> str:
    """One line per step: KL and delta vs step 0 per canary, in mnats."""
    head = "step".rjust(7) + "".join(f"  {n[-24:]:>24} {'d vs 0':>9}" for n in names)
    lines = [head] + [
        f"{r.step:7d}" + "".join(f"  {1000 * k:24.3f} {1000 * d:+9.3f}"
                                 for k, d in zip(r.kl, r.delta, strict=True))
        for r in rows]
    return "\n".join(lines) + "\n(mean top-k KL to the teacher, mnats)"


def record(rows: Sequence[StepKL], rec: dict, run: Path, caches: Sequence[Path],
           settings: dict) -> dict:
    """The JSON record: what was scored (the run by identity, its base's
    fingerprint, the caches, rows, batch and mode) and each step's KL."""
    ident = distill_export.tuned_record(rec, run, 0, len(rec["dtypes"]))
    return {"run": ident["run"], "run_identity": ident["run_identity"],
            "groups": ident["groups"], "artifact_fingerprint": ident["artifact_fingerprint"],
            "caches": [str(Path(c).resolve()) for c in caches], **settings,
            "unit": "nats (mean top-k KL, topk_cache.topk_kl)",
            "steps": [r._asdict() for r in rows]}
