"""vqlab kl-ladder — rank a set of rungs by KL against per-corpus teacher caches.

THE INSTRUMENT THE 2026-09-16 FLASH-3.2 SWEEP DID NOT HAVE. That sweep
scored ppl on three corpora and KL on one, and the three ppl columns
disagreed with each other while the single KL column disagreed with all of
them: the arm with the best prose ppl was the arm KL said was worth nothing
(F116). Ppl is the release GATE; KL is the ranking instrument (quantlab III),
and a ranking instrument that only sees one corpus is not much of one.

    vqlab kl-ladder --cache prose=<dir> --cache code=<dir> --cache lit=<dir> \
        --rung shipped=<dir> --rung cand=<dir> [--out table.json]

Every rung is scored through `vqlab.score.stream_score` -- the SAME layer-streamed
path that carries the rule-5 validation -- once per cache, at the tokens and
chunk the cache itself records. One harness, no exceptions: a cache built at
chunk 512 scores students at chunk 512, because this family carries recurrent
state and the metric is not chunk-invariant (F111).

Output carries mean KL, its standard error over positions, and a pairwise
verdict against the first rung: SAME when the 95% intervals overlap. The
interval is a LOWER bound on uncertainty (positions are correlated), so an
overlap is a strong claim of no difference and a separation is a weak one.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

from vqlab import _layout
from vqlab.core.box import memory
from vqlab.util.fs import read_json

HERE = os.path.dirname(os.path.abspath(__file__))


def _kv(pairs, what):
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"FAIL: --{what} wants name=path, got {p!r}")
        k, v = p.split("=", 1)
        out[k] = v
    return out


def cache_corpus(meta: dict, cache_dir: str) -> str:
    """The corpus file a teacher cache was built from, resolved to a path: a
    house corpus name, a repo-relative path, or the one-element list that
    `kl cache` records for its --corpus."""
    corpus = meta["corpus"]
    if isinstance(corpus, list):
        if len(corpus) != 1:
            raise SystemExit(f"kl-ladder: cache {cache_dir} was built from {len(corpus)} "
                             "corpora; it scores one corpus per cache")
        corpus = corpus[0]
    if "/" not in corpus:                    # a house corpus NAME (prose / code / lit)
        corpus = str(_layout.corpus(corpus))
    elif not os.path.isabs(corpus):
        corpus = os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(HERE))), corpus)     # repo root
    return _layout.legacy_path(corpus)    # pre-split caches


def read_caches(caches: dict[str, str]) -> dict[str, dict]:
    """Each named cache's dir, corpus file, token count and chunk, read from
    its meta.json: the positions and chunking every arm scored on it uses."""
    meta = {}
    for name, d in caches.items():
        m = read_json(os.path.join(d, "meta.json"))
        if m.get("gate_cache") is False:
            raise SystemExit(f"FAIL: cache {name} ({d}) is marked gate_cache false: "
                             "`vqlab score kl cache` wrote it (a resident cache for "
                             "`score kl` or onboarding's determinism check). The KL gate "
                             "scores only against stream-score caches; build one with "
                             "`vqlab score stream-score --save-topk`")
        corpus = cache_corpus(m, d)
        meta[name] = {"dir": d, "corpus": corpus,
                      "tokens": m.get("seq_len") or (m["tokens"] - 1),
                      "chunk": m.get("chunk", 512)}
        if not os.path.exists(corpus):
            raise SystemExit(f"FAIL: cache {name} names a corpus that is not "
                             f"here: {corpus}")
    return meta


def score_one(python, model, cache_dir, corpus, tokens, chunk, stream_ple,
              lazy_over_gb, per_pos=None, allow_build_mismatch=False, extra=()):
    """One stream_score cell; `extra` is appended to its arguments."""
    cmd = [python, "-m", "vqlab.score.stream_score", "--model", model,
           "--corpus", corpus, "--tokens", str(tokens), "--chunk", str(chunk),
           "--kl-cache", cache_dir, "--lazy-over-gb", str(lazy_over_gb), *extra]
    if per_pos:
        cmd += ["--kl-per-position", per_pos]
    if stream_ple:
        cmd.append("--stream-ple")
    if allow_build_mismatch:
        cmd.append("--allow-build-mismatch")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == memory.PAUSED_EXIT:
        # a memory pause, not a failure: pass it on so a queue reruns the
        # ladder, which resumes from the cells already saved
        print(r.stderr.strip(), file=sys.stderr, flush=True)
        raise SystemExit(memory.PAUSED_EXIT)
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if not line:
        tail = (r.stderr or r.stdout or "").strip().splitlines()
        # LOUD, never a silent None: a rung that failed to score is not a
        # data point, and a table full of nulls looks exactly like a table.
        raise SystemExit(f"FAIL scoring {model} on {cache_dir} "
                         f"(rc={r.returncode}): "
                         + (tail[-1] if tail else "no output"))
    return json.loads(line[-1])


def interpreter_build(python, model_dir):
    """family.version_stamp.build as the SCORING interpreter resolves it (it may not
    be this one). Reads files and metadata only; None if it cannot run."""
    r = subprocess.run([python, "-m", "vqlab.family.version_stamp", "--model", model_dir],
                       capture_output=True, text=True)
    line = [x for x in r.stdout.splitlines() if x.startswith("{")]
    return json.loads(line[-1]) if r.returncode == 0 and line else None


# Preflight compares what does not depend on how a family resolves its
# runtime; the arch file is compared per cell by stream_score itself.
PREFLIGHT_FIELDS = ("mlx", "mlx_lm", "scorer_variant")


def _preflight_builds(python, rungs, meta, caches, allow):
    run = interpreter_build(python, next(iter(rungs.values())))
    if run is None:
        print("[kl-ladder] WARNING: could not read the scoring interpreter's numerics "
              "build; each cell is still checked by stream_score", flush=True)
        return None
    bad = []
    for name, d in caches.items():
        m = read_json(os.path.join(d, "meta.json"))
        cb = m.get("numerics")
        if cb is None:
            print(f"[kl-ladder] WARNING: cache {name} carries NO numerics build stamp "
                  f"(written before 2026-10-03); mlx/mlx-lm/arch cannot be checked", flush=True)
            cb = {"scorer_variant": m.get("scorer_variant")}
            fields = ("scorer_variant",)
        else:
            fields = PREFLIGHT_FIELDS
        bad += [f"{name}: {k} cache {cb.get(k)!r} vs run {run.get(k)!r}"
                for k in fields if cb.get(k) != run.get(k)]
    if bad and not allow:
        raise SystemExit("FAIL: cache(s) built with different numerics than the scoring "
                         "interpreter -- " + "; ".join(bad) + ". Rebuild them here, or pass "
                         "--allow-build-mismatch (recorded).")
    for b in bad:
        print(f"[kl-ladder] WARNING: build mismatch ALLOWED: {b}", flush=True)
    return run


def rung_args(tuned: str | None, force_memory: bool,
              allow_unvalidated: bool = False) -> list[str]:
    """The stream_score arguments a rung adds: its --tuned snapshot (the
    base's dir with a distill run's params loaded, no export written),
    --force-memory, and --allow-unvalidated (a scorer that has not passed
    rule 5 runs, and stream_score stamps every record it writes)."""
    return [*(["--tuned", tuned] if tuned else []),
            *(["--force-memory"] if force_memory else []),
            *(["--allow-unvalidated"] if allow_unvalidated else [])]


UNVALIDATED_HEADER = ("UNVALIDATED SCORER: cells marked [U] were scored by a streamed "
                      "scorer that has not passed rule 5 (`vqlab score validate-scorer`); "
                      "they pair only with [U] cells and are not a release gate")


def unvalidated_cells(table: dict) -> list[str]:
    """"rung x corpus" for every cell stamped unvalidated."""
    return [f"{r} x {c}" for r, cells in table.items() for c, rec in cells.items()
            if rec.get("unvalidated")]


def limit_applied(rec: dict) -> bool:
    """Whether a cell was scored under memory.guard's MLX limit (its
    `memory` record names one; a cell from before the guard has none)."""
    return (rec.get("memory") or {}).get("limit_gib") is not None


def scorer_unvalidated(rdir: str) -> bool:
    """Whether the rung's family scorer has NOT passed rule 5 right now
    (family.scorer_validated over its config's model_type), i.e. whether a
    fresh cell of it would be stamped "unvalidated"."""
    from vqlab.family import scorer_validated
    try:
        cfg = read_json(pathlib.Path(rdir) / "config.json")
    except (OSError, ValueError):
        return False
    mt = cfg.get("model_type") or (cfg.get("text_config") or {}).get("model_type")
    return scorer_validated(mt) is False


def resume_mismatch(old_rec: dict, rdir: str, cache_dir: str, tuned: str | None,
                    run_build: dict | None, limited: bool,
                    unvalidated_now: bool | None = None) -> str:
    """Why a saved cell record is NOT this rung's, or "" when a rerun keeps
    it (same dir, cache, tuned snapshot and numerics build, and scored under
    an MLX limit exactly when this run applies one: `limited`). The limit is
    an instrument change until its A/B is measured (score/CONTEXT.md), so a
    ladder never pairs a limited cell with an unlimited one. The reason is
    printed for every saved cell rescored, so a rerun never re-pays one
    silently. `unvalidated_now` (scorer_unvalidated): a saved cell whose
    "unvalidated" stamp disagrees with the scorer's state now (validated
    since, or un-validated since) is rescored too."""
    ob = old_rec.get("numerics")
    for key, want in (("model", rdir), ("_cache_dir", cache_dir), ("_tuned", tuned)):
        if old_rec.get(key) != want:
            name = {"model": "model", "_cache_dir": "cache", "_tuned": "tuned"}[key]
            return f"{name} mismatch: {old_rec.get(key)!r} vs {want!r}"
    diff = [k for k in PREFLIGHT_FIELDS if ob and run_build and ob.get(k) != run_build.get(k)]
    if diff:
        return "build mismatch: " + ", ".join(diff)
    stamped = bool(old_rec.get("unvalidated"))
    if unvalidated_now is not None and stamped != unvalidated_now:
        return (f"validation mismatch: saved cell unvalidated={stamped}, "
                f"the scorer now unvalidated={unvalidated_now}")
    if limit_applied(old_rec) != limited:
        return (f"limit mismatch: saved cell limited={limit_applied(old_rec)}, "
                f"this run limited={limited}")
    return ""


def index_cells(table, before, changed, meta) -> None:
    """Every cell of every rung that did not change during the run goes to
    the scores index, resumed ones included (a crashed campaign's cells were
    scored, just not by this process); a cell already indexed with the same
    bytes, runtime, cache and number is not written again. A cell stamped
    "unvalidated" is never indexed: the index is what the GUI Library shows
    as measured, and its latest() would let it replace a validated line."""
    from vqlab.records import scores
    try:
        seen = {scores.key(r) for r in scores.read()}
    except (OSError, ValueError) as exc:
        print(f"[kl-ladder] WARNING: cannot read the scores index ({exc}); not recording", flush=True)
        return
    for rname, cells in table.items():
        if rname in changed:
            continue
        for cname, rec in cells.items():
            if rec.get("unvalidated"):
                print(f"[kl-ladder] {rname} x {cname}: scored by an UNVALIDATED scorer; "
                      "not recorded in the scores index", flush=True)
                continue
            try:
                scores.append(before[rname], cname, meta[cname], rec, seen)
            except Exception as exc:  # the index is a convenience; the campaign's numbers are not
                print(f"[kl-ladder] WARNING: could not record {rname} x {cname} in the scores "
                      f"index: {type(exc).__name__}: {exc}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="append", required=True,
                    help="name=dir, repeatable (one per corpus)")
    ap.add_argument("--rung", action="append", required=True,
                    help="name=dir, repeatable; the FIRST is the reference")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--stream-ple", action="store_true")
    ap.add_argument("--lazy-over-gb", type=float, default=8.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--per-pos-dir", default=None,
                    help="where per-position KL arrays are kept (they are what "
                         "makes the PAIRED comparison possible)")
    ap.add_argument("--preflight", action="store_true",
                    help="first --cache x first --rung only (a small real run for "
                         "`vqlab queue --preflight`); not a result")
    ap.add_argument("--allow-build-mismatch", action="store_true",
                    help="score against caches built with different numerics (mlx, "
                         "mlx-lm, arch file, scorer variant). REFUSED by default; "
                         "recorded in every cell and in --out when allowed.")
    ap.add_argument("--tuned", action="append", default=[], metavar="RUNG=RUN[:STEP]",
                    help="repeatable: score rung RUNG (its dir the run's base) with a "
                         "`fit distill train` run's params at STEP loaded, as its export "
                         "would hold them, without writing the export. Not indexed as "
                         "the base's score.")
    ap.add_argument("--force-memory", action="store_true",
                    help="each cell skips its memory preflight and watchdog (recorded)")
    ap.add_argument("--allow-unvalidated", action="store_true",
                    help="score through a streamed scorer that has not passed rule 5; "
                         "every such cell is stamped \"unvalidated\", marked [U] in "
                         "the table, and pairs only with other [U] cells")
    a = ap.parse_args(argv)
    rungs, tuned = _kv(a.rung, "rung"), _kv(a.tuned, "tuned")
    if unknown := sorted(set(tuned) - set(rungs)):
        raise SystemExit(f"FAIL: --tuned names no --rung: {', '.join(unknown)}")
    if a.preflight:      # checked whole above; the later rungs' --tuned go with them
        a.cache, a.rung = a.cache[:1], a.rung[:1]
        rungs = _kv(a.rung, "rung")
        tuned = {k: v for k, v in tuned.items() if k in rungs}
        print(f"PREFLIGHT: {a.cache[0]} x {a.rung[0]} only", flush=True)
    caches = _kv(a.cache, "cache")
    meta = read_caches(caches)

    # A pinned rung (vqlab pin) must have passed its smoke; checked for EVERY
    # rung before the first GPU minute is spent. Unpinned dirs pass unchanged.
    from vqlab.core.artifacts.pin_record import check_pin
    refused = []
    for rname, rdir in rungs.items():
        ok, msg = check_pin(rdir)
        if msg:
            print(f"[kl-ladder] {rname}: {msg}", flush=True)
        if not ok:
            refused.append(rname)
    if refused:
        raise SystemExit(f"FAIL: refusing to score unsmoked or changed pins: {', '.join(refused)}")

    # THE NUMERICS BUILD, checked before the first GPU minute: the scoring
    # interpreter's mlx / mlx-lm / scorer variant against every cache's stamp
    # (F194). stream_score re-checks each cell, arch file included, after its
    # (lazy) load; this catches the common case, a cache from the other env,
    # before any model is touched.
    run_build = _preflight_builds(a.python, rungs, meta, caches, a.allow_build_mismatch)

    # What each rung IS, stamped before the first GPU minute and re-checked
    # after the last: another session rebundling a rung mid-campaign (F151)
    # is a filesystem write no power gate can see.
    from vqlab.records.provenance import measured
    before = {r: measured(d) for r, d in rungs.items()}

    ppdir = a.per_pos_dir or os.path.join(
        os.path.dirname(a.out) if a.out else ".", "kl_per_position")
    os.makedirs(ppdir, exist_ok=True)

    table = {}
    for rname, rdir in rungs.items():
        table[rname] = {}
        for cname, cm in meta.items():
            print(f"[kl-ladder] {rname} x {cname}", flush=True)
            pp = os.path.join(ppdir, f"{rname}__{cname}.safetensors")
            # RESUME. Each rung x corpus record is saved beside its per-position
            # array the moment it finishes, and reused on a rerun if the cache,
            # model and array still match -- a crash late in a ladder no longer
            # throws away every rung scored before it (2026-09-24).
            rj = pp + ".json"
            rec = None
            old_rec = read_json(rj) if os.path.exists(pp) and os.path.exists(rj) else None
            why = old_rec and resume_mismatch(old_rec, rdir, cm["dir"], tuned.get(rname),
                                              run_build, not a.force_memory,
                                              scorer_unvalidated(rdir))
            if old_rec and not why:
                rec = old_rec
                print("    (resumed from saved record)", flush=True)
            elif old_rec:
                print(f"    (saved record not resumed: {why})", flush=True)
            if rec is None:
                rec = score_one(a.python, rdir, cm["dir"], cm["corpus"],
                                cm["tokens"], cm["chunk"], a.stream_ple,
                                a.lazy_over_gb, per_pos=pp,
                                allow_build_mismatch=a.allow_build_mismatch,
                                extra=rung_args(tuned.get(rname), a.force_memory,
                                                a.allow_unvalidated))
                rec["_cache_dir"] = cm["dir"]
                rec["_tuned"] = tuned.get(rname)
                with open(rj + ".tmp", "w") as f:
                    json.dump(rec, f)
                os.replace(rj + ".tmp", rj)
            table[rname][cname] = rec
            print(f"    KL {rec['mean_kl_millinats']:.3f} "
                  f"+/- {rec.get('kl_sem_millinats', float('nan')):.3f} "
                  f"(ppl {rec['ppl']:.4f})", flush=True)

    ref = next(iter(rungs))
    names = list(caches)

    def paired(rname, cname):
        """Paired difference vs the reference on identical positions.

        Both rungs saw the SAME positions and the SAME teacher, so the
        per-position differences remove the position-to-position variance
        that dominates each rung's own SEM. Comparing two overlapping 95%
        intervals is NOT this test and is far more conservative -- an
        overlap there does not mean "no difference".
        """
        import numpy as np
        from safetensors.numpy import load_file

        from vqlab.family.version_stamp import validation_mix
        if mix := validation_mix(table[rname][cname], table[ref][cname]):
            return {"refused": mix}
        fa = os.path.join(ppdir, f"{rname}__{cname}.safetensors")
        fb = os.path.join(ppdir, f"{ref}__{cname}.safetensors")
        if not (os.path.exists(fa) and os.path.exists(fb)):
            return None
        x = load_file(fa)["kl_millinats"].astype(np.float64)
        y = load_file(fb)["kl_millinats"].astype(np.float64)
        if x.shape != y.shape:
            return None
        d = x - y                                   # rung minus reference
        n = d.size
        sem = float(d.std(ddof=1) / np.sqrt(n))
        m = float(d.mean())
        return {"delta": m, "sem": sem, "t": (m / sem) if sem else 0.0, "n": n}

    print(f"\nKL to teacher, millinats at 12288 tokens (reference: {ref})")
    print("paired delta = this rung minus reference on identical positions; "
          "|t|>2 is a difference")
    if unval := unvalidated_cells(table):
        print(f"{UNVALIDATED_HEADER}: {', '.join(unval)}")
    print("rung".ljust(12) + "".join(f"{c:>34s}" for c in names))
    for rname in rungs:
        cells = []
        for c in names:
            r = table[rname][c]
            m, e = r["mean_kl_millinats"], r.get("kl_sem_millinats", 0.0)
            if rname == ref:
                cells.append(f"{m:14.2f}+/-{e:5.2f}{'':>13s}")
                continue
            pd = paired(rname, c)
            if pd is not None and "refused" in pd:
                cells.append(f"{m:14.2f}{'  REFUSED: [U] mix':>20s}")
                continue
            if pd is None:
                cells.append(f"{m:14.2f}+/-{e:5.2f}{'  (unpaired)':>13s}")
                continue
            tag = "SAME" if abs(pd["t"]) < 2 else (
                "BETTER" if pd["delta"] < 0 else "WORSE")
            cells.append(f"{m:14.2f}  d={pd['delta']:+7.2f} t={pd['t']:+6.1f} "
                         f"{tag:6s}")
        unval = any(table[rname][c].get("unvalidated") for c in names)
        print((rname + (" [U]" if unval else "")).ljust(12) + "".join(cells))

    after = {r: measured(d) for r, d in rungs.items()}
    changed = [r for r in rungs if (before[r].get("runtime"), before[r].get("fingerprint"))
               != (after[r].get("runtime"), after[r].get("fingerprint"))]
    if changed:
        print(f"\nWARNING: rung(s) CHANGED during this run (runtime or bytes): "
              f"{', '.join(changed)} -- their numbers describe no single artifact (F151)",
              flush=True)
        print("WARNING: NOT recorded in the scores index: "
              f"{', '.join(changed)}", flush=True)
    if not a.preflight:              # a preflight cell is not a result
        # a tuned rung's numbers are not its base dir's bytes: never indexed
        index_cells(table, before, [*changed, *tuned], meta)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(
            {"measured": before, "changed_during_run": changed,
             "allow_build_mismatch": bool(a.allow_build_mismatch),
             "allow_unvalidated": bool(a.allow_unvalidated),
             "unvalidated_cells": unvalidated_cells(table),
             "caches": meta, "rungs": rungs, "reference": ref,
             "table": table, "per_position_dir": ppdir,
             "paired": {r: {c: paired(r, c) for c in names}
                        for r in rungs if r != ref}}, indent=1))
        print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
