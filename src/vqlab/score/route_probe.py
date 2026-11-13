"""vqlab route-probe — does the student lose its KL by routing to different experts?

Scores a top-k MoE student on the KL gate's own caches four ways, through
the gate's own scorer (stream_score, at each cache's tokens and chunk):

  normal       the student as it ships (its routing recorded on the way)
  self         the student replaying its OWN record: must equal `normal`
               bit for bit, or the forced-routing path is not the runtime's
               path and no other arm means anything (checked, and refused)
  teacher_idx  the teacher's top-k indices, the student's own gate weights
               renormalized over them
  teacher_rt   the teacher's top-k indices AND the teacher's probabilities

after one teacher pass that records the teacher's routing per layer and
position (scored against its own cache, which it should match near zero).
Each arm's per-position array lands in --out/per-pos under the kl-ladder
naming, so `kl-pair` pairs any two of them; this prints each arm against
`normal`, split copy / first occurrence, and the per-layer fraction of
positions whose top-k expert SET differs between teacher and student.
Resumes: an arm whose array and record exist is not scored again.

    vqlab route-probe --teacher <bf16 dir> --student <dir> \\
        --cache prose=<dir> --cache code=<dir> --cache lit=<dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from safetensors.numpy import load_file

from vqlab.score import kl_ladder, kl_pair, routing
from vqlab.util.fs import read_json


class Arm(NamedTuple):
    name: str
    teacher: bool               # scores the teacher (else the student)
    record: bool                # records its routing
    replay: str | None          # the arm whose record it replays
    weights: routing.Weights


ARMS = (       # in run order: the self-check is settled before the teacher pass
    Arm("normal", False, True, None, routing.Weights.OWN),
    Arm("self", False, False, "normal", routing.Weights.OWN),
    Arm("teacher", True, True, None, routing.Weights.OWN),
    Arm("teacher_idx", False, False, "teacher", routing.Weights.OWN),
    Arm("teacher_rt", False, False, "teacher", routing.Weights.RECORDED),
)
COMPARED = ("teacher_idx", "teacher_rt")


def route_file(out: Path, arm: str, corpus: str) -> Path:
    return out / "routes" / f"{arm}__{corpus}.safetensors"


def per_pos_file(out: Path, arm: str, corpus: str) -> Path:
    return out / "per-pos" / f"{arm}__{corpus}.safetensors"


def arm_args(arm: Arm, out: Path, corpus: str) -> list[str]:
    """The stream_score arguments that make `arm` on `corpus`."""
    if arm.record:
        return ["--route-record", str(route_file(out, arm.name, corpus))]
    return ["--route-replay", str(route_file(out, arm.replay, corpus)),
            "--route-weights", arm.weights.value]


def score_arm(a: argparse.Namespace, arm: Arm, corpus: str, cm: dict) -> dict:
    """Score one arm on one cache, or read the record a previous run left."""
    out = Path(a.out)
    pp = per_pos_file(out, arm.name, corpus)
    rj = Path(f"{pp}.json")
    done = not arm.record or route_file(out, arm.name, corpus).exists()
    model = a.teacher if arm.teacher else a.student
    if pp.exists() and rj.exists() and done:
        old = read_json(rj)
        why = kl_ladder.resume_mismatch(old, model, cm["dir"], None, None,
                                        kl_ladder.limit_applied(old),
                                        kl_ladder.scorer_unvalidated(model))
        if not why:
            print(f"[route-probe] {arm.name} x {corpus}: resumed", flush=True)
            return old
        print(f"[route-probe] {arm.name} x {corpus}: saved record not resumed: {why}",
              flush=True)
    print(f"[route-probe] {arm.name} x {corpus}", flush=True)
    rec = kl_ladder.score_one(a.python, model,
                              cm["dir"], cm["corpus"], cm["tokens"], cm["chunk"],
                              False, a.lazy_over_gb, per_pos=str(pp),
                              extra=[*arm_args(arm, out, corpus),
                                     *kl_ladder.rung_args(None, a.force_memory,
                                                          a.allow_unvalidated)])
    rec["_cache_dir"], rec["_tuned"] = cm["dir"], None
    rj.write_text(json.dumps(rec))
    return rec


def self_check(out: Path, corpus: str) -> bool:
    """Replaying the student's own routing reproduced normal scoring exactly."""
    x = load_file(str(per_pos_file(out, "normal", corpus)))["kl_millinats"]
    y = load_file(str(per_pos_file(out, "self", corpus)))["kl_millinats"]
    return x.shape == y.shape and bool(np.array_equal(x, y))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--teacher", required=True,
                    help="the bf16 teacher the caches came from")
    ap.add_argument("--student", required=True)
    ap.add_argument("--cache", action="append", required=True,
                    help="name=dir, repeatable")
    ap.add_argument("--out", required=True,
                    help="routes/, per-pos/ and route_probe.json go here")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--lazy-over-gb", type=float, default=8.0)
    ap.add_argument("--force-memory", action="store_true",
                    help="each arm skips its memory preflight and watchdog (recorded)")
    ap.add_argument("--allow-unvalidated", action="store_true",
                    help="score through a streamed scorer that has not passed rule 5 "
                         "(every arm's record stamped, the report headed so)")
    a = ap.parse_args(argv)

    from vqlab.core.artifacts.pin_record import check_pin
    ok, msg = check_pin(a.student)
    if not ok:
        raise SystemExit(f"FAIL: refusing an unsmoked or changed pin: {msg}")
    out = Path(a.out)
    for sub in ("routes", "per-pos"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    meta = kl_ladder.read_caches(kl_ladder._kv(a.cache, "cache"))

    result: dict = {"teacher": a.teacher, "student": a.student, "caches": meta,
                    "allow_unvalidated": bool(a.allow_unvalidated), "corpora": {}}
    for corpus, cm in meta.items():
        recs = {arm.name: score_arm(a, arm, corpus, cm) for arm in ARMS[:2]}
        if not self_check(out, corpus):
            raise SystemExit(f"FAIL: on {corpus}, replaying the student's own "
                             "routing does not reproduce normal scoring; the "
                             "forced-routing path is not the runtime's, so no "
                             "replay arm is believed")
        recs.update({arm.name: score_arm(a, arm, corpus, cm) for arm in ARMS[2:]})
        ppdir = str(out / "per-pos")
        result["corpora"][corpus] = {
            "kl": {k: r["mean_kl_millinats"] for k, r in recs.items()},
            "unvalidated": sorted(k for k, r in recs.items() if r.get("unvalidated")),
            "self_check": "exact",
            "paired": {arm: kl_pair.pair_one(ppdir, arm, "normal", corpus, split="copy")
                       for arm in COMPARED},
            "disagreement": routing.disagreement(route_file(out, "teacher", corpus),
                                                 route_file(out, "normal", corpus)),
        }
    (out / "route_probe.json").write_text(json.dumps(result, indent=1))
    report(result)
    print(f"\n-> {out / 'route_probe.json'}")
    return 0


def report(result: dict) -> None:
    """The printed table: each forced arm against normal routing, then the
    per-layer set disagreement."""
    unval = [f"{arm} x {c}" for c, r in result["corpora"].items()
             for arm in r.get("unvalidated", [])]
    if unval:
        print(f"\n{kl_ladder.UNVALIDATED_HEADER}: {', '.join(unval)}")
    print("\nKL to teacher (mnats); delta = arm minus normal, paired; "
          "self-check = replaying the student's own routing")
    for corpus, r in result["corpora"].items():
        print(f"\n{corpus}: teacher-on-own-cache {r['kl']['teacher']:.3f}  "
              f"normal {r['kl']['normal']:.3f}  self-check {r['self_check']}")
        for arm, p in r["paired"].items():
            print(kl_pair.format_row(arm, p))
            for name, sub in p["split"].items():
                print(f"{kl_pair.format_row('  ' + name, sub)}  n={sub['n']}")
        dis = r["disagreement"]
        print("  top-k set differs, per layer: "
              + " ".join(f"{layer}:{f:.2f}" for layer, f in dis.items())
              + f"   mean {np.mean(list(dis.values())):.3f}")


if __name__ == "__main__":
    sys.exit(main())
