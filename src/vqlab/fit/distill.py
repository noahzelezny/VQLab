#!/usr/bin/env python3
"""vqlab fit distill -- output-level distillation of a VQ artifact.

    vqlab fit distill generate --model M --prompts P.jsonl --out TEXT.jsonl
    vqlab fit distill targets --teacher T --out CACHE [--text TEXT.jsonl] [--tokens N]
    vqlab fit distill train --artifact A --targets CACHE --out RUN [--train +affine]
    vqlab fit distill export --run RUN --out NEW [--step N]
    vqlab fit distill selftest                CPU synthetic check, no model

WHAT IT DOES. Tunes an artifact's continuous parameters (VQ codebooks and
scales by default; affine attention scales/biases and norms on request)
against the teacher's OUTPUT distribution, whole model, top-k KL at
temperature T: DWQ (mlx_lm/quant/dwq.py) for VQ. Codes, geometry and bytes
do not change, so the kernels, the threadgroup budget and the runtime
profile are the base's; the result loads under the existing runtime.

WHY THESE CHOICES (the lab notebook's distill plan, 2026-10-20):
  * calibration is text the TEACHER scores: its own generations (targets:
    the plain one-word-seed sampling of `fit reselect`, fit/selfgen.py,
    F69/F70, plus a bare BOS and an empty chat turn, no external text, house
    corpora held out; a held-out `valid/` split under a different seed), or
    a prompt file's answers written by any servable build (generate, then
    targets --text: the training rows from its conversations, valid/ from
    its held-out ones).
  * targets are one batched teacher forward over that text, stored in the
    `score kl` cache format (core/source/topk_cache.py; fit/targets.py says
    what a targets cache IS), so the teacher is unloaded before training
    and the cache is itself scoreable.
  * whole-model output KL only: block-wise distillation hurt at 35B (E20).
  * `--train` groups are first-class arms (fit/vq_train.py): codebooks,
    scales (default), +affine (what DWQ tunes: attention, linear-attention,
    shared expert), +norms. E27/E28 collapsed OOD tuning attention at
    2 bits; the canary (valid split + any --canary-cache) watches for that,
    and the paired 3-corpus `vqlab kl-ladder` is the only verdict.
  * training runs the differentiable decode graph, never a fused kernel;
    a parity check against the runtime's logits runs before the first step.
  * `--stream` (fit/stream_train.py) runs the same loop over the
    layer-streamed step: `resident` keeps the weights loaded and holds one
    layer's activations (full-length rows of the 35B fit), `disk` also pages
    each layer from the artifact's shards (models larger than RAM).

This module is the command surface only: argparse and one thin cmd_* per
subcommand. The run is fit/distill_train.py, the text fit/selfgen.py, the
targets fit/targets.py. Library refusals (vq_train.DistillError) become
exits here and nowhere else.

NAMING. "v3" is a build/release name only, never a runtime profile value:
an exported artifact keeps its base's config and runtime profile.

Seeded by default (1234; -1 = unseeded). Every write lands under the
configured storage (vqlab.config).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vqlab import config
from vqlab.core.artifacts.artifact import Artifact, write_with_tensors
from vqlab.core.source import topk_cache
from vqlab.fit import distill_train, selfgen, stream_train, targets, vq_train
from vqlab.fit.vq_train import DistillError
from vqlab.records import provenance
from vqlab.util.fs import read_json, read_jsonl, write_json_atomic
from vqlab.util.hashing import sha256_file
from vqlab.util.log import make_log

SELFGEN_TOKENS = 65536      # training tokens `targets` self-generates by default
_log = make_log(stamp=True)


def _use_device(name: str) -> None:
    """`--device cpu` runs everything on the CPU (a smoke on a busy GPU box;
    the runtime's Metal kernels cannot run there, so skip parity)."""
    if name == "cpu":
        import mlx.core as mx
        mx.set_default_device(mx.cpu)


def _forward_progress(i: int, n: int) -> None:
    """The teacher pass's progress line, with GPU memory (a leak shows here
    before the OS kills the process)."""
    import mlx.core as mx
    _log(f"  teacher forward {i}/{n} (active {mx.get_active_memory() / 2**30:.1f}G, "
         f"peak {mx.get_peak_memory() / 2**30:.1f}G)")


# =============================================================== generate
def cmd_generate(a) -> int:
    """Answer every conversation of a prompt file with `--model`, loaded here
    and batched or served at `--endpoint` (selfgen.generate_local /
    generate_served). Appends {id, category, holdout, tokens, ...} lines to
    --out and resumes by id; `--shard`/`--shards` take one box's share."""
    out = Path(a.out)
    config.require_storage(out.parent)
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in read_jsonl(Path(a.prompts), strict=True)
            if r["id"] not in done and selfgen.shard_of(r["id"], a.shards) == a.shard]
    _log(f"{len(done)} answered already, {len(todo)} to go "
         f"(shard {a.shard} of {a.shards}) -> {out}")
    if not todo:
        return 0
    how = selfgen.Sampling(a.max_tokens, a.temp, a.seed, a.effort)
    if a.endpoint:
        from mlx_lm.utils import load_tokenizer
        selfgen.generate_served(a.endpoint, a.served_name or Path(a.model).name,
                                load_tokenizer(Path(a.model)), todo, out, how,
                                a.concurrency, _log)
    else:
        from vqlab.family.model_loader import load_artifact
        _use_device(a.device)
        model, tok = load_artifact(a.model)
        selfgen.generate_local(model, tok, todo, out, how, a.batch_size, _log)
    _log(f"GENERATE-DONE -> {out}")
    return 0


# ================================================================ targets
def cmd_targets(a) -> int:
    """The teacher's top-k over calibration text, written as a targets cache
    (targets.score_split) with a `valid/` split: self-generated text under
    --seed (valid under seed+1), or a `generate` file's rows (--text: every
    full row by default, its held-out conversations as valid/)."""
    text = Path(a.text) if a.text else None
    tokens = a.tokens if a.tokens is not None else (None if text else SELFGEN_TOKENS)
    n_train = None if tokens is None else tokens // a.seq_len
    n_valid = (max(1, round(tokens * a.valid_frac / a.seq_len))
               if tokens is not None and a.valid_frac and not text else 0)
    plan = {"teacher": a.teacher, "out": a.out, "rows": n_train or "all",
            "valid_rows": n_valid if not text else "the file's held-out rows",
            "seq_len": a.seq_len, "top_k": a.top_k, "seeds": a.seeds, "temp": a.temp,
            "gen_seed": a.seed, "text": a.text}
    if a.dry_run:
        print("DRY RUN -- nothing loaded, nothing written. Plan:")
        print(json.dumps(plan, indent=1))
        return 0
    if tokens is not None and tokens < a.seq_len:
        raise DistillError(f"--tokens {tokens} < --seq-len {a.seq_len}: no full row")
    out = Path(a.out)
    config.require_storage(out.parent)
    from vqlab.family import version_stamp
    from vqlab.family.model_loader import load_artifact
    _use_device(a.device)
    import mlx.core as mx
    # read on the CPU stream, evaluated inside the block (FINDINGS IV.1): a
    # 35B bf16 teacher's reads inside a GPU command buffer trip the watchdog.
    # These are training targets, not a gate number, so the load path's
    # rounding is not a harness question.
    with mx.stream(mx.cpu):
        model, tok = load_artifact(a.teacher, lazy=True)
        mx.eval(model.parameters())
    common = {"teacher": a.teacher, "seed": a.seed, "chat_wrapped": bool(text),
              "numerics": version_stamp.build(model_dir=a.teacher, model=model,
                                              variant=None)}
    if text:
        _score_text(a, model, text, out, n_train, common)
    else:
        _score_selfgen(a, model, tok, out, n_train, n_valid, common)
    del model
    _log(f"TARGETS-DONE -> {out}")
    return 0


def _score_text(a, model, text: Path, out: Path, n_train: int | None,
                common: dict) -> None:
    """targets --text: the file's training rows, then its held-out rows as
    valid/ (none: no split), each skipped when already scored."""
    sha = sha256_file(text)
    identity = {**common, "source": targets.SCORED_TEXT, "text_sha256": sha,
                "text": str(text.resolve()), "gen_seed": a.seed}
    for d, holdout in ((out, False), (out / targets.VALID, True)):
        rows, available = selfgen.text_rows(text, a.seq_len, holdout, n_train)
        if not len(rows):
            if not holdout:
                raise DistillError(f"{text} has under one {a.seq_len}-token row of "
                                   f"text")
            _log(f"{text} has no held-out conversations: no {targets.VALID}/ split")
            continue
        _log(f"{d}: used {len(rows)} of {available} available "
             f"{'held-out' if holdout else 'training'} rows")
        if targets.split_done(d, len(rows), a.seq_len, a.top_k, a.seed,
                              targets.SCORED_TEXT, sha):
            _log(f"{d}: already written with these settings (resumed)")
            continue
        split = {**identity, "split": d.name if holdout else "train"}
        _report(targets.score_split(model, rows, d, a.top_k, a.batch_size, split,
                                    _forward_progress))


def _score_selfgen(a, model, tok, out: Path, n_train: int, n_valid: int,
                   common: dict) -> None:
    """targets without --text: the teacher's own generations under --seed,
    and a valid/ split under seed+1 so the canary is not the training text."""
    prompts, names = selfgen.prompts_for(tok, a.seeds)
    identity = {**common, "source": targets.SELFGEN, "seeds": names, "temp": a.temp,
                "max_tokens_per_seed": a.max_per_seed}
    splits = [(out, n_train, a.seed)]
    if n_valid:
        splits.append((out / targets.VALID, n_valid, a.seed + 1 if a.seed >= 0 else -1))
    for d, n_rows, gen_seed in splits:
        if targets.split_done(d, n_rows, a.seq_len, a.top_k, gen_seed):
            _log(f"{d}: already written with these settings (resumed)")
            continue
        _log(f"self-generating {n_rows} x {a.seq_len} from the teacher -> {d}")
        rows = selfgen.selfgen_rows(model, tok, prompts, n_rows * a.seq_len, a.seq_len,
                                    gen_seed, a.temp, a.max_per_seed)
        split = {**identity, "split": "valid" if d != out else "train",
                 "gen_seed": gen_seed if gen_seed >= 0 else "unseeded"}
        _report(targets.score_split(model, rows, d, a.top_k, a.batch_size, split,
                                    _forward_progress))


def _report(meta: dict) -> None:
    _log(f"captured_mass {meta['captured_mass']:.4f} (>0.99: the truncated KL is "
         f"tight; else raise --top-k), distinct-3 {meta['diversity']['distinct_3']}")


# ================================================================== train
def cmd_train(a) -> int:
    """One distillation run (distill_train.train) into --out, resumed by
    re-running the same command: the run record is checked or written, the
    trainable tensors proven exportable, the graph's parity with the runtime
    gated, then the loop runs."""
    _use_device(a.device)
    cfg = distill_train.TrainConfig(
        groups=vq_train.parse_groups(a.train), steps=a.steps, lr=a.lr,
        batch_size=a.batch_size, temperature=a.temp, seed=a.seed, anchor=a.anchor,
        ckpt_every=a.ckpt_every, eval_every=a.eval_every, canary_rows=a.canary_rows,
        canary_stop=not a.no_canary_stop, grad_checkpoint=not a.no_grad_checkpoint,
        snapshot_every=a.snapshot_every, prefix=a.prefix, stream=a.stream or "")
    run, artifact, cache = Path(a.out), Path(a.artifact), Path(a.targets)
    config.require_storage(run.parent)
    from vqlab.family.model_loader import load_artifact
    # disk mode reads a layer when it runs; nothing is read up front
    model, _ = load_artifact(artifact, lazy=cfg.stream == "disk")
    vq_train.unfreeze(model, cfg.groups)
    flat = distill_train.flat_trainable(model)
    dtypes = {k: v.dtype for k, v in flat.items()}
    rec = distill_train.run_record(artifact, cache, [Path(c) for c in a.canary_cache],
                                   cfg, dtypes)
    if (run / distill_train.RUN_JSON).exists():
        old = read_json(run / distill_train.RUN_JSON)
        diff = sorted(k for k in rec if old.get(k) != rec[k])
        if diff:
            raise DistillError(f"{run} holds a different run ({', '.join(diff)} "
                               f"differ); give a new --out")
    else:
        distill_train.check_exportable(artifact, flat, rec["trainable"])
        head = targets.Targets.load(cache, rows=1, prefix=cfg.prefix)
        acfg = Artifact.open(artifact).config
        vocab = acfg.get("vocab_size") or acfg.get("text_config", {}).get("vocab_size")
        if vocab and head.max_index() >= vocab:
            raise DistillError("the targets index tokens beyond the student's "
                               "vocabulary (a different tokenizer?)")
        rec["parity"] = distill_train.parity_gate(model, head.tokens, a.parity_tokens,
                                                  a.parity_tol, _log)
        run.mkdir(parents=True, exist_ok=True)
        write_json_atomic(run / distill_train.RUN_JSON, rec)
    tg = targets.Targets.load(cache, prefix=cfg.prefix)
    canaries = [targets.Targets.load(c, cfg.canary_rows, prefix=cfg.prefix)
                for c in [*targets.valid_split(cache), *map(Path, a.canary_cache)]]
    _log(f"{len(tg)} target rows x {tg.seq_len}, {len(canaries)} canary caches; "
         f"teacher {tg.meta.get('teacher')}")
    build = (stream_train.streamed(model, cfg, run, artifact, a.cpu_stream_load)
             if cfg.stream else None)
    distill_train.train(model, tg, run, cfg, canaries, _log, build)
    return 0


# ================================================================= export
def cmd_export(a) -> int:
    """The run's tuned params (distill_train.tuned_params: final, or the
    snapshot or checkpoint at --step) cast to their storage dtypes into a
    NEW artifact dir beside the base's other files, with a build record."""
    import mlx.core as mx
    run, out = Path(a.run), Path(a.out)
    rec = read_json(run / distill_train.RUN_JSON)
    state = distill_train.State.read(run) or distill_train.State()
    disk = rec.get("config", {}).get("stream") == "disk"
    ckpt = (stream_train.PageCheckpointer(run) if disk
            else distill_train.WholeCheckpointer(run))
    final = distill_train.tuned_params(run, a.step, ckpt)
    base = Path(rec["artifact"])
    if provenance.shard_fingerprint(base) != rec["artifact_fingerprint"]:
        raise DistillError(f"{base} changed since training (shard fingerprint); the "
                           f"tuned params describe the artifact as it was")
    if out.exists() or out.resolve() == base.resolve():
        raise DistillError(f"{out} exists; export always writes a NEW dir")
    config.require_storage(out.parent)
    dtypes = {k: getattr(mx, v) for k, v in rec["dtypes"].items()}
    init = dict(mx.load(str(run / distill_train.INIT)))
    new = distill_train.storage_cast(final, dtypes)
    drift = distill_train.rel_delta(final, init)
    modules = {k: {"rel_delta": drift[k], "dtype": rec["dtypes"][k],
                   "max_abs_init": float(mx.max(mx.abs(init[k])).item()),
                   "max_abs_tuned": float(mx.max(mx.abs(new[k].astype(mx.float32)))
                                          .item())}
               for k in sorted(new)}
    unchanged = [k for k in new
                 if mx.array_equal(new[k], init[k].astype(dtypes[k])).item()]
    if len(unchanged) == len(new):
        raise DistillError("after rounding to the storage dtype no tuned tensor "
                           "differs from the base; nothing to write")
    write_with_tensors(Artifact.open(base), out, new)
    tmeta = read_json(Path(rec["targets"]) / topk_cache.META)
    provenance.write_build_record(
        out, tool="distill", script=__file__, ap=parser(), args=a,
        method={"recipe": "output-level distillation (DWQ-style): whole-model top-k KL "
                          "against the teacher, codes and geometry frozen",
                "calibration": "text scored by the teacher (fit distill targets): its "
                               "own generations or a prompt file's answers; house "
                               "corpora held out",
                "calibration_source": tmeta.get("source"),
                "calibration_teacher": tmeta.get("teacher"),
                "calibration_seeds": tmeta.get("seeds"),
                "calibration_gen_seed": tmeta.get("gen_seed"),
                "exported_step": a.step or state.step,
                "calibration_temp": tmeta.get("temp"),
                "targets_meta_sha256": rec["targets_meta_sha256"],
                "trainable_groups": rec["config"]["groups"],
                "train_config": rec["config"],
                "steps_run": state.step, "stopped": state.stopped,
                "kept_step": state.best_step if state.stopped else state.step,
                "parity": rec.get("parity"),
                "unchanged_after_rounding": sorted(unchanged),
                "runtime_profile": "unchanged: the base's config and runtime",
                "naming": "v3 is a build/release name only, never a runtime profile "
                          "value"},
        inputs=[("base", base), ("targets", Path(rec["targets"])), ("run", run)],
        modules=modules)
    worst = max(drift, key=drift.get)
    _log(f"EXPORT-DONE: {len(new)} tensors ({len(unchanged)} unchanged after "
         f"rounding), max rel delta {drift[worst]:.2e} ({worst}) -> {out}")
    return 0


# =================================================================== main
def _generate_args(g: argparse.ArgumentParser) -> None:
    """`fit distill generate`'s flags."""
    g.add_argument("--model", required=True, help="the writer: any servable build")
    g.add_argument("--prompts", required=True,
                   help="JSONL of {id, messages, category?, holdout?}")
    g.add_argument("--out", required=True,
                   help="JSONL of answered token lists (resumes)")
    g.add_argument("--max-tokens", type=int, default=1024, help="answer length cap")
    g.add_argument("--batch-size", type=int, default=32,
                   help="sequences decoded at once")
    g.add_argument("--temp", type=float, default=0.7)
    g.add_argument("--seed", type=int, default=1234,
                   help="sampling seed; -1 = unseeded")
    g.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    g.add_argument("--endpoint",
                   help="a served model's URL (Knurlogic) instead of loading --model "
                        "here; --model then only supplies the chat template")
    g.add_argument("--served-name",
                   help="the served model's name (default: --model's dir name)")
    g.add_argument("--effort", default="auto",
                   help="reasoning_effort sent with --endpoint")
    g.add_argument("--concurrency", type=int, default=32,
                   help="requests in flight (--endpoint)")
    g.add_argument("--shard", type=int, default=0,
                   help="this box's share of the prompts: the ones whose id hashes to "
                        "it modulo --shards")
    g.add_argument("--shards", type=int, default=1,
                   help="boxes splitting the prompt file")


def _targets_args(t: argparse.ArgumentParser) -> None:
    """`fit distill targets`'s flags."""
    t.add_argument("--teacher", required=True,
                   help="bf16 teacher dir (generates and is cached)")
    t.add_argument("--out", required=True,
                   help="new cache dir (score kl format; valid/ inside)")
    t.add_argument("--tokens", type=int, default=None,
                   help=f"training tokens (rows x seq-len): {SELFGEN_TOKENS} when "
                        f"self-generating, every full row of --text")
    t.add_argument("--seq-len", type=int, default=1024)
    t.add_argument("--top-k", type=int, default=1024,
                   help="raise until captured_mass > 0.99")
    t.add_argument("--batch-size", type=int, default=1, help="rows per teacher forward")
    t.add_argument("--valid-frac", type=float, default=0.05,
                   help="held-out canary split, generated under seed+1 (0: none)")
    t.add_argument("--seeds", choices=["builtin", "text"], default="builtin",
                   help="builtin = the 20 one-word seeds + bare BOS + empty chat turn; "
                        "text = the seeds only")
    t.add_argument("--temp", type=float, default=selfgen.TEMP)
    t.add_argument("--max-per-seed", type=int, default=selfgen.MAX_PER_SEED)
    t.add_argument("--seed", type=int, default=1234,
                   help="generation seed; -1 = unseeded")
    t.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    t.add_argument("--dry-run", action="store_true",
                   help="print the plan, load nothing")
    t.add_argument("--text",
                   help="score this `generate` file instead of self-generating "
                        "(training rows from its conversations, valid/ from its "
                        "held-out ones)")


def _train_args(r: argparse.ArgumentParser) -> None:
    """`fit distill train`'s flags."""
    r.add_argument("--artifact", required=True, help="base VQ artifact (never edited)")
    r.add_argument("--targets", required=True, help="cache dir from `targets`")
    r.add_argument("--out", required=True,
                   help="run dir (checkpoints, state); re-running resumes it")
    r.add_argument("--train", default="codebooks,scales",
                   help="trainable groups: codebooks,scales,affine,norms; +name adds "
                        "to the default (e.g. +affine)")
    r.add_argument("--steps", type=int, default=200)
    r.add_argument("--lr", type=float, default=1e-5)
    r.add_argument("--batch-size", type=int, default=1)
    r.add_argument("--temp", type=float, default=2.0, help="distillation temperature")
    r.add_argument("--seed", type=int, default=1234, help="data-order seed")
    r.add_argument("--anchor", type=float, default=0.0,
                   help="relative-L2 pull toward the base values (0: off)")
    r.add_argument("--ckpt-every", type=int, default=50)
    r.add_argument("--prefix", type=int, default=0,
                   help="train on each row's first N positions only (0: whole rows); "
                        "bounds a step's memory, and stays exact (the teacher saw that "
                        "prefix)")
    r.add_argument("--snapshot-every", type=int, default=0,
                   help="keep the tuned params every N steps (small; export --step N "
                        "later)")
    r.add_argument("--eval-every", type=int, default=25, help="canary interval (steps)")
    r.add_argument("--canary-cache", action="append", default=[],
                   help="extra canary cache (e.g. a house-corpus slice); repeatable")
    r.add_argument("--canary-rows", type=int, default=8)
    r.add_argument("--no-canary-stop", action="store_true",
                   help="keep training when the canary rises above its step-0 value")
    r.add_argument("--no-grad-checkpoint", action="store_true",
                   help="no per-layer gradient boundary: the whole step's graph stays "
                        "alive (several times the memory; for diagnosis)")
    r.add_argument("--stream", nargs="?", const="resident",
                   choices=stream_train.STREAM_MODES,
                   help="layer-streamed step (fit/stream_train.py): one layer's "
                        "activations alive, each layer recomputed in a reverse sweep, "
                        "so full-length rows fit. resident (bare --stream): the weights "
                        "stay loaded; disk: every layer paged from the artifact's own "
                        "shards, its pages the checkpoint, for a model larger than RAM "
                        "(give --parity-tokens 0 there: the parity check runs the whole "
                        "model). Equal to the in-memory step up to the GPU's codebook "
                        "scatter-add order; --anchor is refused")
    r.add_argument("--cpu-stream-load", action="store_true",
                   help="--stream disk: bind the layer reads to the CPU stream "
                        "(FINDINGS IV.1; opt-in per family)")
    r.add_argument("--parity-tokens", type=int, default=16,
                   help="tokens for the graph-vs-runtime logit check (0: skip, e.g. on "
                        "CPU)")
    r.add_argument("--parity-tol", type=float, default=1e-2,
                   help="max |logit diff| / max |logit| allowed")
    r.add_argument("--device", choices=["gpu", "cpu"], default="gpu")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vqlab fit distill",
                                 description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    _generate_args(sub.add_parser(
        "generate", help="answer a prompt file (any model writes the text)"))
    _targets_args(sub.add_parser(
        "targets", help="the teacher's top-k over its self-generations or --text"))
    _train_args(sub.add_parser(
        "train", help="tune the selected groups against a targets cache"))
    e = sub.add_parser("export", help="write the tuned artifact into a NEW dir")
    e.add_argument("--run", required=True,
                   help="run dir from `train` (finished, or with --step)")
    e.add_argument("--out", required=True, help="new artifact dir (must not exist)")
    e.add_argument("--step", type=int, default=0,
                   help="export the params kept at this step (a snapshot or a retained "
                        "checkpoint) instead of the final params")
    sub.add_parser("selftest", help="CPU synthetic check (no model, no GPU)")
    return ap


COMMANDS = {"generate": cmd_generate, "targets": cmd_targets, "train": cmd_train,
            "export": cmd_export}


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    if a.cmd == "selftest":
        # the check is vqlab.selftest.distill_checks; the CLI routes
        # `vqlab fit distill selftest` there (commands.SELFTEST_ROUTES)
        sys.exit("distill's self-check is vqlab.selftest.distill_checks: run "
                 "`vqlab fit distill selftest` (or python -m "
                 "vqlab.selftest.distill_checks)")
    try:
        return COMMANDS[a.cmd](a)
    except DistillError as e:
        sys.exit(f"REFUSED: {e}")


if __name__ == "__main__":
    sys.exit(main())
