#!/usr/bin/env python
"""kl-pair — paired KL comparison between two arms scored in SEPARATE runs.

`kl-ladder` pairs rungs WITHIN one invocation, against the first --rung as
reference. That cannot express an arm that is an ENVIRONMENT VARIABLE rather
than a directory: VQ_DENSE_SS, VQ_D4_WALK, the DEVX twins all change the same
artifact in place, and score_one inherits the parent environment, so the two
arms must be two invocations. This pairs their per-position arrays after the
fact, using kl_ladder's own formula so the test is the same test.

WHY PAIRED. Both arms saw the SAME positions and the SAME teacher, so
differencing per position removes the position-to-position variance that
dominates each arm's own SEM (typically 6 mnats here against a paired SEM
near 0.01). Comparing two overlapping 95% intervals is NOT this test and is
far more conservative -- an overlap there does not mean "no difference".

READ THE MAGNITUDE, NOT ONLY THE SIGNIFICANCE. At n=12288 with a
deterministic difference, |t| will exceed 2 for an arbitrarily small real
shift. A significant delta of 0.1 mnats against a rung sitting at 140 is not
a quality event. This prints the delta as a PERCENTAGE of the reference arm's
own KL for exactly that reason.

COPY VS FIRST OCCURRENCE (`--split copy`). A position is "copy" when its
(input token, next token) bigram already occurred earlier in the same
sequence, else "first". A change that only helps the model copy what it
has already seen (code repeats identifiers) and one that helps it predict
new text look the same in the corpus mean; the split reports the delta, %
and t on each subset. The token ids are the cache's own: the sidecar names
the cache the array was scored on, and its tokens.safetensors holds them.
A length-bucketed targets split (score kl over `fit distill targets --buckets`)
has one tokens file per bucket, so `--split copy` cannot place its arrays.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from vqlab.util.fs import read_json

SPLITS = ("copy",)          # --split choices


def _per_pos(f: str) -> np.ndarray:
    """A saved per-position KL array, in mnats, as float64."""
    return load_file(f)["kl_millinats"].astype(np.float64)


def _stats(x: np.ndarray, y: np.ndarray) -> dict:
    """The paired test of arm `x` minus reference `y` over the same
    positions, with the delta as a % of the reference's own KL."""
    d = x - y
    n = d.size
    sem = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    m = float(d.mean()) if n else 0.0
    ref = float(y.mean()) if n else 0.0
    return {"delta": m, "sem": sem, "t": (m / sem) if sem else 0.0, "n": n,
            "ref_mean": ref, "arm_mean": float(x.mean()) if n else 0.0,
            "pct": m / ref * 100 if ref else 0.0}


def _same_positions(x: np.ndarray, y: np.ndarray) -> None:
    """Refuse two arrays that did not see the same positions."""
    if x.shape != y.shape:
        raise SystemExit(f"FAIL: shape mismatch {x.shape} vs {y.shape} — "
                         "these arms did not see the same positions, so they "
                         "cannot be paired.")


def paired(fa: str, fb: str) -> dict:
    """kl_ladder.paired(), applied across invocations. arm minus reference."""
    x, y = _per_pos(fa), _per_pos(fb)
    _same_positions(x, y)
    return _stats(x, y)


def copy_mask(ids: np.ndarray) -> np.ndarray:
    """For each scored position p of the token sequence `ids` (p predicts
    ids[p+1] from ids[:p+1]; len(ids)-1 positions): True when the bigram
    (ids[p], ids[p+1]) already occurred at an earlier position."""
    seen: set[tuple[int, int]] = set()
    out = np.zeros(len(ids) - 1, dtype=bool)
    for p, bigram in enumerate(zip(ids[:-1].tolist(), ids[1:].tolist(), strict=True)):
        out[p] = bigram in seen
        seen.add(bigram)
    return out


def cache_tokens(per_pos_file: str) -> np.ndarray:
    """The token ids a per-position array was scored on: the cache its
    sidecar names (kl_cache.dir, or kl-ladder's _cache_dir), first row of
    its tokens.safetensors."""
    try:
        side = read_json(per_pos_file + ".json")
    except (OSError, ValueError):
        raise SystemExit(f"FAIL: {per_pos_file} has no readable .json sidecar; the "
                         f"copy split needs the cache it was scored on") from None
    cache = (side.get("kl_cache") or {}).get("dir") or side.get("_cache_dir")
    if not cache:
        raise SystemExit(f"FAIL: the sidecar of {per_pos_file} names no cache")
    tokens = Path(cache) / "tokens.safetensors"
    if not tokens.exists():
        raise SystemExit(f"FAIL: {tokens} (the cache {per_pos_file} was scored on) "
                         f"is not here")
    return load_file(str(tokens))["tokens"].reshape(-1)


def split_copy(x: np.ndarray, y: np.ndarray, ids: np.ndarray) -> dict:
    """The paired test of `x` minus `y` on the copy and first-occurrence
    positions of the scored sequence `ids` apart."""
    mask = copy_mask(ids)
    if mask.shape != y.shape:
        raise SystemExit(f"FAIL: {len(mask)} cache positions vs a per-position array "
                         f"of {y.shape}; the split cannot place them")
    return {"copy": _stats(x[mask], y[mask]), "first": _stats(x[~mask], y[~mask])}


def sidecar(per_pos_file: str) -> dict | None:
    """The .json record stream_score / kl-ladder write beside an array, or None."""
    try:
        return read_json(per_pos_file + ".json")
    except (OSError, ValueError):
        return None


def unvalidated_array(per_pos_file: str) -> bool:
    """An array stamped by an unvalidated scorer, or scored on a model dir
    (its sidecar's `model`, when readable) whose scorer is unvalidated now."""
    from vqlab.score.kl_ladder import scorer_unvalidated
    side = sidecar(per_pos_file) or {}
    return bool(side.get("unvalidated")) or (
        bool(side.get("model")) and scorer_unvalidated(side["model"]))


def verify(fa: str, fb: str, allow: bool = False) -> list:
    """Refuse a pairing the sidecars cannot vouch for; return the problems.

    Two arrays pair only if they hold the SAME positions against the SAME
    teacher, computed by the SAME numerics build. File names say none of
    that; the .json sidecar stream_score / kl-ladder write beside every array
    does (cache identity, build stamp, position count)."""
    from vqlab.family.version_stamp import pairing_problems
    probs = pairing_problems(sidecar(fa), sidecar(fb))
    if probs and not allow:
        raise SystemExit(f"FAIL: cannot verify that {Path(fa).name} and "
                         f"{Path(fb).name} are pairable: " + "; ".join(probs)
                         + ". Pass --allow-unverified-pair to pair them anyway "
                         "(the output says so).")
    return probs


def pair_one(per_pos_dir: str, arm: str, ref: str, corpus: str,
             allow: bool = False, split: str | None = None) -> dict:
    """One corpus's paired comparison of rung `arm` against rung `ref` from
    their saved per-position arrays: paired() plus the sidecar problems
    (empty when verified), the delta as a % of the reference's own KL, and
    `unvalidated`: either array was stamped by an unvalidated scorer (a mix
    reaches here only under --allow-unverified-pair), or its sidecar's model
    dir belongs to a family whose scorer has not passed rule 5 NOW (an
    old-head deepseek_v4 array carries no stamp); with `split` "copy", also
    each subset's (`split_copy`) under "split".
    Raises SystemExit on a missing array or an unverifiable pairing."""
    fa = str(Path(per_pos_dir) / f"{arm}__{corpus}.safetensors")
    fb = str(Path(per_pos_dir) / f"{ref}__{corpus}.safetensors")
    for f in (fa, fb):
        if not Path(f).exists():
            raise SystemExit(f"FAIL: missing {f}")
    probs = verify(fa, fb, allow)
    x, y = _per_pos(fa), _per_pos(fb)
    _same_positions(x, y)
    out = {"corpus": corpus, **_stats(x, y), "problems": probs,
           "unvalidated": any(unvalidated_array(f) for f in (fa, fb))}
    if split == "copy":
        out["split"] = split_copy(x, y, cache_tokens(fb))
    return out


def format_row(label: str, r: dict) -> str:
    """One printed row: reference KL, arm KL, delta, %, sem, t; [U] when
    both arrays came from an unvalidated scorer."""
    return (f"  {label:<10} {r['ref_mean']:>10.3f} {r['arm_mean']:>10.3f} "
            f"{r['delta']:>+9.3f} {r['pct']:>+6.2f}% {r['sem']:>8.4f} {r['t']:>+8.2f}"
            + (" [U]" if r.get("unvalidated") else ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--per-pos-dir", required=True)
    ap.add_argument("--arm", required=True, help="rung name of the ARM")
    ap.add_argument("--ref", required=True, help="rung name of the REFERENCE")
    ap.add_argument("--corpus", action="append", required=True,
                    help="corpus name, repeatable (must match kl-ladder's)")
    ap.add_argument("--allow-unverified-pair", action="store_true",
                    help="pair arrays whose sidecars do not prove the same cache and "
                         "numerics build (old arrays, or a deliberate cross-build "
                         "comparison); every such corpus is flagged UNVERIFIED")
    ap.add_argument("--split", choices=SPLITS, default=None,
                    help="copy: also report the positions whose (token, next token) "
                         "bigram occurred earlier in the sequence (copy) apart from "
                         "the rest (first); the ids come from the scored cache")
    a = ap.parse_args(argv)

    print(f"\npaired KL: {a.arm} minus {a.ref}   (negative = arm is BETTER)\n")
    print(f"  {'corpus':<10} {'ref KL':>10} {'arm KL':>10} {'delta':>9} "
          f"{'%':>7} {'sem':>8} {'t':>8}")
    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*9} {'-'*7} {'-'*8} {'-'*8}")
    worst = 0.0
    unverified = []
    rows = [pair_one(a.per_pos_dir, a.arm, a.ref, c, a.allow_unverified_pair, a.split)
            for c in a.corpus]
    if unval := [r["corpus"] for r in rows if r["unvalidated"]]:
        from vqlab.score.kl_ladder import UNVALIDATED_HEADER
        print(f"  {UNVALIDATED_HEADER}: {', '.join(unval)}\n")
    for c, r in zip(a.corpus, rows, strict=True):
        if r["problems"]:
            unverified.append((c, r["problems"]))
        worst = max(worst, abs(r["pct"]))
        print(format_row(c, r))
        for name, sub in r.get("split", {}).items():
            print(f"{format_row('  ' + name, sub)}  n={sub['n']}")
    print(f"\n  n = {r['n']} positions per corpus. |t|>2 is the F118 gate, but "
          f"at this n\n  it fires on trivial shifts -- the worst magnitude here "
          f"is {worst:.2f}% of\n  the reference arm's own KL.\n")
    if unverified:
        print("  UNVERIFIED PAIRING (--allow-unverified-pair):")
        for c, probs in unverified:
            print(f"    {c}: " + "; ".join(probs))
    else:
        print("  pairing verified from sidecars: same cache, same numerics build.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
