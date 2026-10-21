"""`fit distill export`: a run's tuned params as a NEW artifact.

The params (distill_train.tuned_params: final, or the snapshot or committed
checkpoint at --step) are cast to their storage dtypes and written beside
the base's other files (core.artifacts.write_with_tensors), with a build
record naming the calibration and the groups. Codes, geometry and runtime
are the base's.

WHOLE OR NOT AT ALL. The artifact is built in `<out>.partial` and renamed
to `<out>` only after its build record is written: a reader never finds a
dir without one, and a rerun after a kill removes the stale partial and
starts over (an export is minutes of CPU, not worth resuming).
"""
from __future__ import annotations

import argparse
import shutil
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx

from vqlab import config
from vqlab.core.artifacts.artifact import Artifact, write_with_tensors
from vqlab.core.source import topk_cache
from vqlab.fit import distill_train, stream_train
from vqlab.fit.vq_train import DistillError
from vqlab.records import provenance
from vqlab.util.fs import read_json

PARTIAL = ".partial"


def checkpointer(run: Path) -> distill_train.Checkpointer:
    """The read-only checkpointer that recorded `run` (by its run record)."""
    rec = read_json(Path(run) / distill_train.RUN_JSON)
    if rec.get("config", {}).get("stream") == "disk":
        return stream_train.PageCheckpointer(run)
    return distill_train.WholeCheckpointer(run)


def _method(rec: dict, state: distill_train.State, step: int, unchanged: list[str]) -> dict:
    """The build record's method block."""
    tmeta = read_json(Path(rec["targets"]) / topk_cache.META)
    return {"recipe": "output-level distillation (DWQ-style): whole-model top-k KL "
                      "against the teacher, codes and geometry frozen",
            "calibration": "text scored by the teacher (fit distill targets): its own "
                           "generations or a prompt file's answers; house corpora held out",
            "calibration_source": tmeta.get("source"),
            "calibration_teacher": tmeta.get("teacher"),
            "calibration_seeds": tmeta.get("seeds"),
            "calibration_gen_seed": tmeta.get("gen_seed"),
            "exported_step": step or state.step,
            "calibration_temp": tmeta.get("temp"),
            "targets_meta_sha256": rec["targets_meta_sha256"],
            "trainable_groups": rec["config"]["groups"],
            "train_config": rec["config"],
            "steps_run": state.step, "stopped": state.stopped,
            "kept_step": state.best_step if state.stopped else state.step,
            "parity": rec.get("parity"),
            "unchanged_after_rounding": sorted(unchanged),
            "runtime_profile": "unchanged: the base's config and runtime",
            "naming": "v3 is a build/release name only, never a runtime profile value"}


def export(run: Path, out: Path, step: int, ap: argparse.ArgumentParser,
           args: argparse.Namespace, log: Callable[[str], None]) -> Path:
    """Write the run's params at `step` (0: final) into the NEW dir `out`;
    `ap`/`args` are the command line the build record keeps. Raises
    DistillError when the run, the base or `out` forbids it."""
    run, out = Path(run), Path(out)
    rec = read_json(run / distill_train.RUN_JSON)
    state = distill_train.State.read(run) or distill_train.State()
    final = distill_train.tuned_params(run, step, checkpointer(run))
    base = Path(rec["artifact"])
    if provenance.shard_fingerprint(base) != rec["artifact_fingerprint"]:
        raise DistillError(f"{base} changed since training (shard fingerprint); the "
                           f"tuned params describe the artifact as it was")
    if out.exists() or out.resolve() == base.resolve():
        raise DistillError(f"{out} exists; export always writes a NEW dir (give another "
                           f"--out)")
    config.require_storage(out.parent)
    dtypes = {k: getattr(mx, v) for k, v in rec["dtypes"].items()}
    init = dict(mx.load(str(run / distill_train.INIT)))
    new = distill_train.storage_cast(final, dtypes)
    drift = distill_train.rel_delta(final, init)
    modules = {k: {"rel_delta": drift[k], "dtype": rec["dtypes"][k],
                   "max_abs_init": float(mx.max(mx.abs(init[k])).item()),
                   "max_abs_tuned": float(mx.max(mx.abs(new[k].astype(mx.float32))).item())}
               for k in sorted(new)}
    unchanged = [k for k in new if mx.array_equal(new[k], init[k].astype(dtypes[k])).item()]
    if len(unchanged) == len(new):
        raise DistillError("after rounding to the storage dtype no tuned tensor differs "
                           "from the base; nothing to write")
    part = out.with_name(out.name + PARTIAL)
    if part.exists():
        log(f"removing a stale {part.name} (an earlier export was interrupted)")
        shutil.rmtree(part)
    write_with_tensors(Artifact.open(base), part, new)
    try:
        provenance.write_build_record(
            part, tool="distill", script=__file__, ap=ap, args=args,
            method=_method(rec, state, step, unchanged),
            inputs=[("base", base), ("targets", Path(rec["targets"])), ("run", run)],
            modules=modules)
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    part.rename(out)
    worst = max(drift, key=drift.get)
    log(f"EXPORT-DONE: {len(new)} tensors ({len(unchanged)} unchanged after rounding), "
        f"max rel delta {drift[worst]:.2e} ({worst}) -> {out}")
    return out
