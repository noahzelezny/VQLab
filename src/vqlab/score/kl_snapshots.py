"""kl-snapshots: a distillation run's snapshots on the KL gate, one command.

    vqlab score kl-snapshots --run R --cache code=C1 --cache lit=C2 \\
        --cache prose=C3 --ref-per-pos DIR:NAME [--steps 50,100] [--split copy] \\
        [--export 100]

Each kept step is scored IN PLACE: its rung is the run's base with the
snapshot's params loaded (`kl-ladder --tuned`, `distill_export.apply_tuned`:
exactly what its export would hold), so nothing is written but the
per-position arrays. Every step goes to ONE `kl-ladder` invocation with its
arrays kept under `<run>/kl_per_position` (kl-ladder resumes cell by cell),
then each step is paired against the base's saved arrays
(`DIR/NAME__<corpus>.safetensors`, linked in beside them) with `kl-pair`'s
`pair_one`. It prints one table, step x corpus: delta % and t (and the
copy / first-occurrence subsets with `--split copy`), and keeps it in
`<run>/kl_snapshots_pairs.json` with what made it: the reference, caches,
arguments, the export write record and the base's scorer record.

EXPORTS ARE OPT-IN. `--export STEPS` keeps a real artifact for the steps
that may ship (`distill_export.export`, into `<run>/exports/step_NNNNNN`,
reused when there) and scores those from it. A run whose export is not the
base's tensors re-valued (a probe group, vq-latent codes) cannot score in
place, so every step exports. Each export rewrites every shard it touches
(~36 GB a snapshot on the 35B), so the new ones are priced first
(`distill_export.export_write_bytes`) and refused over `--max-write-gb`
unless `--allow-heavy-writes`: the write guard `fit distill train` uses
(`distill_train.check_writes`). `--base DIR` (a pin of the base) is the base for
both: the in-place steps score on it and the exports read it, so one
invocation never measures two copies. `vqlab lab scratch reclaimable` and `vqlab
lab doctor` list `<run>/exports` once the finding is written.

WHY. The canary is the training distribution and does not track the gate
(fit/distill_train.py); the gate on the snapshots is the training curve
that counts, and scoring it by hand was export + kl-ladder + kl-pair per
step. The base is never re-scored: its arrays were scored on the same
caches already (AGENTS.md: kl-pair over saved arrays costs no GPU).

It lives in score/ because it runs the scorers, and fit may not import
score; it calls distill_export, kl_ladder and kl_pair and reimplements none.
"""
from __future__ import annotations

import argparse
import logging
import re
import subprocess
import sys
from pathlib import Path

from vqlab.core.box import memory
from vqlab.family import version_stamp
from vqlab.fit import distill_export, distill_train
from vqlab.fit.vq_train import DistillError
from vqlab.records import provenance
from vqlab.score import kl_ladder, kl_pair
from vqlab.util.fs import read_json, write_json_atomic

log = logging.getLogger(__name__)

EXPORTS = "exports"                 # <run>/exports/step_NNNNNN
PER_POS = "kl_per_position"         # <run>/kl_per_position/<rung>__<corpus>.safetensors
LADDER_JSON = "kl_snapshots.json"   # kl-ladder's --out
PAIRS_JSON = "kl_snapshots_pairs.json"   # the step x corpus table and how it was made
_SNAPSHOT = re.compile(r"step_(\d+)\.safetensors")   # distill_train.snapshot's name
_EXPORT = re.compile(r"step_(\d+)")                  # export_dir's name


def rung(step: int) -> str:
    """A snapshot's rung name in kl-ladder and kl-pair."""
    return f"step{step}"


def kept_steps(run: Path) -> list[int]:
    """The steps `run` kept snapshots of, in order (a pipelined run's stages
    keep the same steps: its first stage's)."""
    d = distill_train.stage_runs(run)[0] / distill_train.SNAPSHOT_DIR
    found = (_SNAPSHOT.fullmatch(f.name) for f in d.iterdir()) if d.is_dir() else ()
    return sorted(int(m.group(1)) for m in found if m)


def export_dir(run: Path, step: int) -> Path:
    """Where the export of `step` lives (and is reused from)."""
    return run / EXPORTS / f"step_{step:06d}"


def exported_steps(run: Path) -> dict[int, Path]:
    """The exports under `run` (step -> dir), as export_dir names them."""
    d = run / EXPORTS
    found = ((_EXPORT.fullmatch(f.name), f) for f in d.iterdir()) if d.is_dir() else ()
    return {int(m.group(1)): f for m, f in found if m and f.is_dir()}


def ensure_export(run: Path, step: int, ap: argparse.ArgumentParser,
                  args: argparse.Namespace, base: Path) -> Path:
    """The export of `step`, written by distill_export from `base` (the
    --base copy when given, so in-place and exported steps read the same
    bytes) unless already there (an export is renamed into place whole, so
    one that exists is complete)."""
    out = export_dir(run, step)
    if out.exists():
        log.info("step %d: reusing %s", step, out)
        return out
    out.parent.mkdir(exist_ok=True)
    return distill_export.export(run, out, step, ap, args, log.info, base=base)


def link_reference(ref_dir: Path, name: str, corpora: list[str], per_pos: Path) -> None:
    """Link the base's arrays (and their sidecars) into `per_pos` under
    `name`, so kl-pair finds both arms in one dir."""
    for c in corpora:
        for suffix in (".safetensors", ".safetensors.json"):
            src, dst = ref_dir / f"{name}__{c}{suffix}", per_pos / f"{name}__{c}{suffix}"
            if not src.exists():
                raise SystemExit(f"FAIL: missing reference array {src}")
            if dst.is_symlink() or dst.exists():
                if dst.resolve() != src.resolve():
                    raise SystemExit(f"FAIL: {dst} exists and is not {src}")
                continue
            dst.symlink_to(src.resolve())


def run_ladder(caches: list[str], rungs: dict[str, Path], per_pos: Path, out: Path,
               tuned: dict[str, str], force_memory: bool = False,
               allow_unvalidated: bool = False) -> None:
    """One kl-ladder invocation over every rung (its own process: it holds
    the GPU and resumes finished cells); `tuned` maps a rung to the
    RUN:STEP kl-ladder loads onto its dir."""
    cmd = [sys.executable, "-m", "vqlab.score.kl_ladder", "--per-pos-dir", str(per_pos),
           "--out", str(out)]
    for c in caches:
        cmd += ["--cache", c]
    for name, d in rungs.items():
        cmd += ["--rung", f"{name}={d}"]
    for name, spec in tuned.items():
        cmd += ["--tuned", f"{name}={spec}"]
    if force_memory:
        cmd.append("--force-memory")
    if allow_unvalidated:
        cmd.append("--allow-unvalidated")
    rc = subprocess.run(cmd, check=False).returncode
    if rc == memory.PAUSED_EXIT:
        # a memory pause, not a failure: a queue reruns kl-snapshots and the
        # ladder resumes from the cells already saved (kl_ladder.score_one)
        raise SystemExit(memory.PAUSED_EXIT)
    if rc:
        raise SystemExit(f"FAIL: kl-ladder exited {rc}")


def exports_needed(rec: dict, steps: list[int], keep: set[int]) -> list[int]:
    """The steps that must be exported: the ones asked for with --export,
    or every step when the run (its run.json `rec`) cannot score in place."""
    in_place = distill_export.scores_in_place(rec)
    return [s for s in steps if s in keep or not in_place]


def check_export_writes(run: Path, steps: list[int], max_gb: float, allow: bool,
                        base: Path | None = None) -> dict:
    """distill_export's write guard on the exports not already on disk ->
    its record."""
    new = [s for s in steps if not export_dir(run, s).exists()]
    return distill_export.check_export_writes(
        run, len(new), max_gb, allow,
        advice="Score in place (drop --export, or export fewer --steps)", base=base)


def table(steps: list[int], ref: str, corpora: list[str], per_pos: Path,
          split: str | None) -> dict[int, dict[str, dict]]:
    """kl-pair's pair_one for every step x corpus."""
    return {s: {c: kl_pair.pair_one(str(per_pos), rung(s), ref, c, split=split)
                for c in corpora} for s in steps}


def format_table(rows: dict[int, dict[str, dict]], ref: str, corpora: list[str],
                 unvalidated: list[str] = ()) -> str:
    """step x corpus: delta % and t against the base (negative = better);
    a split's subsets on their own lines; kl-ladder's unvalidated-scorer
    header first when any cell was scored --allow-unvalidated."""
    width = 22
    lines = [*([f"{kl_ladder.UNVALIDATED_HEADER}: {', '.join(unvalidated)}"] if unvalidated
               else []),
             f"paired KL: snapshot minus {ref}, delta % of {ref}'s KL and t "
             f"(negative = better)",
             "step".ljust(14) + "".join(c.rjust(width) for c in corpora)]

    def cell(r: dict) -> str:
        tag = " [U]" if r.get("unvalidated") else ""
        return f"{r['pct']:+7.2f}% t={r['t']:+7.2f}{tag}".rjust(width)
    for step, by_corpus in rows.items():
        lines.append(str(step).ljust(14) + "".join(cell(by_corpus[c]) for c in corpora))
        subsets = next(iter(by_corpus.values())).get("split", {})
        lines.extend(f"  {name}".ljust(14)
                     + "".join(cell(by_corpus[c]["split"][name]) for c in corpora)
                     for name in subsets)
    return "\n".join(lines)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vqlab score kl-snapshots",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="a `fit distill train` run dir")
    ap.add_argument("--cache", action="append", required=True,
                    help="name=dir, repeatable: kl-ladder's caches (the ones the base's "
                         "arrays were scored on)")
    ap.add_argument("--ref-per-pos", required=True, metavar="DIR:NAME",
                    help="the base's per-position arrays: DIR/NAME__<corpus>.safetensors")
    ap.add_argument("--steps", default=None,
                    help="comma-separated steps (default: every kept snapshot)")
    ap.add_argument("--split", choices=kl_pair.SPLITS, default=None,
                    help="also report kl-pair's copy / first-occurrence subsets")
    ap.add_argument("--export", default="",
                    help="comma-separated steps to keep as real artifacts under "
                         "<run>/exports (scored from them); the rest score in place")
    ap.add_argument("--max-write-gb", type=float, default=distill_train.MAX_WRITE_GB,
                    help="refuse exports estimated to write more than this many GB")
    ap.add_argument("--allow-heavy-writes", action="store_true",
                    help="export past --max-write-gb anyway")
    ap.add_argument("--force-memory", action="store_true",
                    help="kl-ladder's cells skip their memory preflight (recorded)")
    ap.add_argument("--allow-unvalidated", action="store_true",
                    help="kl-ladder's cells score through a scorer that has not passed "
                         "rule 5 (stamped in every cell and in the pairs record)")
    ap.add_argument("--base", metavar="DIR",
                    help="this copy of the run's base (a `vqlab pin`; default: the "
                         "artifact run.json names) for every step: the in-place steps "
                         "score on it and --export reads it; it must hold the bytes the "
                         "run trained on")
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = parser()
    a = ap.parse_args(argv)
    run = Path(a.run)
    try:
        distill_train.require_saved(run)
    except DistillError as e:
        raise SystemExit(f"FAIL: {e}") from e
    ref_dir, _, ref = a.ref_per_pos.rpartition(":")
    if not ref_dir or not ref:
        ap.error("--ref-per-pos is DIR:NAME")
    steps = [int(s) for s in a.steps.split(",")] if a.steps else kept_steps(run)
    if not steps:
        raise SystemExit(f"FAIL: {run} kept no snapshots (train with --snapshot-every), "
                         f"and no --steps were given")
    if ref in {rung(s) for s in steps}:
        raise SystemExit(f"FAIL: the reference name {ref!r} is a snapshot's rung name")
    corpora = [c.split("=", 1)[0] for c in a.cache]
    per_pos = run / PER_POS
    per_pos.mkdir(parents=True, exist_ok=True)
    link_reference(Path(ref_dir), ref, corpora, per_pos)
    rec = read_json(run / distill_train.RUN_JSON)
    keep = {int(x) for x in a.export.split(",") if x}
    if stray := sorted(keep - set(steps)):
        raise SystemExit(f"FAIL: --export {','.join(map(str, stray))} not among the steps "
                         f"scored ({','.join(map(str, steps))})")
    exported = exports_needed(rec, steps, keep)
    # --base is the run's base for every step: the in-place cells score on it
    # and the exports read it. Checked before any export or GPU minute.
    base = Path(a.base or rec["artifact"])
    if not distill_export.trained_on(base, rec, run):
        raise SystemExit(f"REFUSED: {base} does not hold the bytes {run} trained on "
                         f"(shard fingerprint)")
    try:
        writes = check_export_writes(run, exported, a.max_write_gb, a.allow_heavy_writes, base)
    except DistillError as e:
        raise SystemExit(f"REFUSED: {e}") from e
    if writes["total_bytes"]:
        log.info("exports: %d new, ~%.1f GB (budget %g GB)", writes["exports"],
                 writes["total_bytes"] / 1e9, a.max_write_gb)
    rungs = {rung(s): ensure_export(run, s, ap, a, base) if s in exported else base for s in steps}
    tuned = {rung(s): f"{run.resolve()}:{s}" for s in steps if s not in exported}
    run_ladder(a.cache, rungs, per_pos, run / LADDER_JSON, tuned, a.force_memory,
               a.allow_unvalidated)
    rows = table(steps, ref, corpora, per_pos, a.split)
    unvalidated = read_json(run / LADDER_JSON).get("unvalidated_cells", [])
    write_json_atomic(run / PAIRS_JSON, {
        "rows": rows, "reference": {"name": ref, "dir": str(Path(ref_dir).resolve())},
        "caches": a.cache, "args": vars(a), "writes": writes,
        "rungs": {k: str(v) for k, v in rungs.items()}, "tuned": tuned,
        "ladder_out": str(run / LADDER_JSON), "unvalidated_cells": unvalidated,
        **provenance.scorer_record(base, version_stamp.build(model_dir=base))})
    print(format_table(rows, ref, corpora, unvalidated))
    log.info("-> %s", run / PAIRS_JSON)
    return 0


if __name__ == "__main__":
    sys.exit(main())
