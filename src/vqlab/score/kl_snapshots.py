"""kl-snapshots: a distillation run's snapshots on the KL gate, one command.

    vqlab score kl-snapshots --run R --cache code=C1 --cache lit=C2 \\
        --cache prose=C3 --ref-per-pos DIR:NAME [--steps 50,100] [--split copy]

For each kept step it exports the snapshot (`fit distill export`'s
`distill_export.export`, into `<run>/exports/step_NNNNNN`, reused when
already there), scores every export in ONE `kl-ladder` invocation with its
per-position arrays kept under `<run>/kl_per_position` (kl-ladder resumes
cell by cell), then pairs each step against the base's saved arrays
(`DIR/NAME__<corpus>.safetensors`, linked in beside them) with `kl-pair`'s
`pair_one`. It prints one table, step x corpus: delta % and t (and the
copy / first-occurrence subsets with `--split copy`).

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

from vqlab.fit import distill_export, distill_train
from vqlab.score import kl_pair

log = logging.getLogger(__name__)

EXPORTS = "exports"                 # <run>/exports/step_NNNNNN
PER_POS = "kl_per_position"         # <run>/kl_per_position/<rung>__<corpus>.safetensors
LADDER_JSON = "kl_snapshots.json"   # kl-ladder's --out
_SNAPSHOT = re.compile(r"step_(\d+)\.safetensors")   # distill_train.snapshot's name


def rung(step: int) -> str:
    """A snapshot's rung name in kl-ladder and kl-pair."""
    return f"step{step}"


def kept_steps(run: Path) -> list[int]:
    """The steps `run` kept snapshots of, in order."""
    d = run / distill_train.SNAPSHOT_DIR
    found = (_SNAPSHOT.fullmatch(f.name) for f in d.iterdir()) if d.is_dir() else ()
    return sorted(int(m.group(1)) for m in found if m)


def export_dir(run: Path, step: int) -> Path:
    """Where the export of `step` lives (and is reused from)."""
    return run / EXPORTS / f"step_{step:06d}"


def ensure_export(run: Path, step: int, ap: argparse.ArgumentParser,
                  args: argparse.Namespace) -> Path:
    """The export of `step`, written by distill_export unless already there
    (an export is renamed into place whole, so one that exists is complete)."""
    out = export_dir(run, step)
    if out.exists():
        log.info("step %d: reusing %s", step, out)
        return out
    out.parent.mkdir(exist_ok=True)
    return distill_export.export(run, out, step, ap, args, log.info)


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


def run_ladder(caches: list[str], rungs: dict[str, Path], per_pos: Path, out: Path) -> None:
    """One kl-ladder invocation over every rung (its own process: it holds
    the GPU and resumes finished cells)."""
    cmd = [sys.executable, "-m", "vqlab.score.kl_ladder", "--per-pos-dir", str(per_pos),
           "--out", str(out)]
    for c in caches:
        cmd += ["--cache", c]
    for name, d in rungs.items():
        cmd += ["--rung", f"{name}={d}"]
    subprocess.run(cmd, check=True)


def table(steps: list[int], ref: str, corpora: list[str], per_pos: Path,
          split: str | None) -> dict[int, dict[str, dict]]:
    """kl-pair's pair_one for every step x corpus."""
    return {s: {c: kl_pair.pair_one(str(per_pos), rung(s), ref, c, split=split)
                for c in corpora} for s in steps}


def format_table(rows: dict[int, dict[str, dict]], ref: str, corpora: list[str]) -> str:
    """step x corpus: delta % and t against the base (negative = better);
    a split's subsets on their own lines."""
    width = 22
    lines = [f"paired KL: snapshot minus {ref}, delta % of {ref}'s KL and t "
             f"(negative = better)",
             "step".ljust(14) + "".join(c.rjust(width) for c in corpora)]

    def cell(r: dict) -> str:
        return f"{r['pct']:+7.2f}% t={r['t']:+7.2f}".rjust(width)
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
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = parser()
    a = ap.parse_args(argv)
    run = Path(a.run)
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
    rungs = {rung(s): ensure_export(run, s, ap, a) for s in steps}
    run_ladder(a.cache, rungs, per_pos, run / LADDER_JSON)
    print(format_table(table(steps, ref, corpora, per_pos, a.split), ref, corpora))
    return 0


if __name__ == "__main__":
    sys.exit(main())
