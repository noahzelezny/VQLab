#!/usr/bin/env python3
"""vqlab fit distill -- output-level distillation of a VQ artifact.

    vqlab fit distill generate --model M --prompts P.jsonl --out TEXT.jsonl
    vqlab fit distill targets --teacher T --out CACHE [--text TEXT.jsonl] [--tokens 65536]
    vqlab fit distill train --artifact A --targets CACHE --out RUN [--train +affine]
    vqlab fit distill export --run RUN --out NEW
    vqlab fit distill selftest                CPU synthetic check, no model

WHAT IT DOES. Tunes an artifact's continuous parameters (VQ codebooks and
scales by default; affine attention scales/biases and norms on request)
against the teacher's OUTPUT distribution, whole model, top-k KL at
temperature T: DWQ (mlx_lm/quant/dwq.py) for VQ. Codes, geometry and bytes
do not change, so the kernels, the threadgroup budget and the runtime
profile are the base's; the result loads under the existing runtime.

WHY THESE CHOICES (lab/docs/DISTILL-PLAN-2026-10-20.md):
  * calibration is the TEACHER's own generations (targets): the plain
    one-word-seed sampling of `fit reselect` (fit/selfgen.py, F69/F70) plus
    a bare BOS and an empty chat turn, no external text, house corpora held
    out. A held-out `valid/` split is generated under a different seed.
  * targets are one batched teacher forward over that pool, stored in the
    `score kl` cache format (core/source/topk_cache.py), so the teacher is
    unloaded before training and the cache is itself scoreable.
  * whole-model output KL only: block-wise distillation hurt at 35B (E20).
  * `--train` groups are first-class arms (fit/vq_train.py): codebooks,
    scales (default), +affine (what DWQ tunes: attention, linear-attention,
    shared expert), +norms. E27/E28 collapsed OOD tuning attention at
    2 bits; the canary (valid split + any --canary-cache) watches for that,
    and the paired 3-corpus `vqlab kl-ladder` is the only verdict.
  * training runs the differentiable decode graph, never a fused kernel;
    a parity check against the runtime's logits runs before the first step.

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

import numpy as np

from vqlab import config
from vqlab.core.artifacts.artifact import Artifact, write_with_tensors
from vqlab.core.source import topk_cache
from vqlab.fit import distill_train, selfgen, vq_train
from vqlab.records import provenance
from vqlab.util.fs import read_json, read_jsonl, write_json_atomic
from vqlab.util.hashing import sha256_file
from vqlab.util.log import make_log

RUN_JSON = "run.json"
RUN_SCHEMA = "vqlab.distill.run/1"
VALID = "valid"
# a 16k-token answer in a 32-wide batch decodes at ~10 tok/s per row
ANSWER_TIMEOUT_S = 4 * 3600
# one-off prompts: a finished request keeps nothing in Knurlogic's prompt
# cache beyond its system prompt, so 1,700 of them do not churn it
NO_CACHE_KEEP = {"X-Cache-Keep": "none"}
_log = make_log(stamp=True)


def _use_device(name: str) -> None:
    """`--device cpu` runs everything on the CPU (a smoke on a busy GPU box;
    the runtime's Metal kernels cannot run there, so skip parity)."""
    if name == "cpu":
        import mlx.core as mx
        mx.set_default_device(mx.cpu)


# ================================================================ targets
def distinct_ngrams(ids: list[int], n: int) -> float:
    """Distinct n-gram rate: a narrow, repetitive pool scores low."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


def prompts_for(tok, seeds: str) -> tuple[list, list[str]]:
    """(prompts, their names) for `--seeds`: `text` = the 20 one-word seeds;
    `builtin` adds a bare BOS and an empty chat turn where the tokenizer has
    them (raw and chat-framed generations both, plan risk 2)."""
    prompts, names = list(selfgen.SEEDS), list(selfgen.SEEDS)
    if seeds == "builtin":
        for name, ids in selfgen.bare_prompts(tok).items():
            prompts.append(ids)
            names.append(f"<{name}>")
    return prompts, names


def selfgen_rows(model, tok, prompts, n_tokens: int, seq_len: int, gen_seed: int,
                 temp: float, max_per_seed: int) -> np.ndarray:
    """[n_tokens // seq_len, seq_len] rows of teacher-generated tokens."""
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler
    if gen_seed >= 0:
        mx.random.seed(gen_seed)
    gen = selfgen.stream_generator(model, tok, make_sampler(temp=temp), max_per_seed)
    pool, _ = selfgen.generate_pool(gen, prompts, n_tokens)
    n = len(pool) // seq_len
    return np.array(pool[:n * seq_len], dtype=np.int32).reshape(n, seq_len)


def cmd_targets(a) -> int:
    n_valid = max(1, round(a.tokens * a.valid_frac / a.seq_len)) if a.valid_frac else 0
    plan = {"teacher": a.teacher, "out": a.out, "rows": a.tokens // a.seq_len,
            "valid_rows": n_valid, "seq_len": a.seq_len, "top_k": a.top_k,
            "seeds": a.seeds, "temp": a.temp, "gen_seed": a.seed, "text": a.text}
    if a.dry_run:
        print("DRY RUN -- nothing loaded, nothing written. Plan:")
        print(json.dumps(plan, indent=1))
        return 0
    if a.tokens < a.seq_len:
        sys.exit(f"REFUSED: --tokens {a.tokens} < --seq-len {a.seq_len}: no full row")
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
    build = version_stamp.build(model_dir=a.teacher, model=model, variant=None)
    source = "teacher_scored_text" if a.text else "teacher_selfgen"
    prompts, names = prompts_for(tok, a.seeds)
    splits = [(out, a.tokens // a.seq_len, a.seed)]
    if n_valid:
        # a DIFFERENT generation seed, so the canary is not the training text
        splits.append((out / VALID, n_valid, a.seed + 1 if a.seed >= 0 else -1))
    for d, want_rows, gen_seed in splits:
        n_rows = want_rows
        if a.text:
            # the valid split is the file's held-out conversations
            rows = text_rows(Path(a.text), a.seq_len, d != out, want_rows)
            n_rows = len(rows)
        if _split_done(d, n_rows, a.seq_len, a.top_k, gen_seed, source):
            _log(f"{d}: already written with these settings (resumed)")
            continue
        if not a.text:
            _log(f"self-generating {n_rows} x {a.seq_len} from the teacher -> {d}")
            rows = selfgen_rows(model, tok, prompts, n_rows * a.seq_len, a.seq_len,
                                gen_seed, a.temp, a.max_per_seed)
        top = topk_cache.teacher_topk(model, rows, a.top_k, a.batch_size, _forward_progress)
        flat = rows.reshape(-1).tolist()
        meta = topk_cache.write(d, rows, top, {
            "teacher": a.teacher, "source": source,
            "split": "valid" if d != out else "train",
            **({"text": str(Path(a.text).resolve()), "text_sha256": sha256_file(Path(a.text))}
               if a.text else {"seeds": names, "temp": a.temp,
                               "max_tokens_per_seed": a.max_per_seed}),
            "gen_seed": gen_seed if gen_seed >= 0 else "unseeded",
            "num_samples": len(rows), "seq_len": a.seq_len,
            "batch_size": a.batch_size, "seed": a.seed, "chat_wrapped": bool(a.text),
            "diversity": {"distinct_2": round(distinct_ngrams(flat, 2), 4),
                          "distinct_3": round(distinct_ngrams(flat, 3), 4)},
            "numerics": build})
        _log(f"captured_mass {meta['captured_mass']:.4f} (>0.99: the truncated KL is "
             f"tight; else raise --top-k), distinct-3 {meta['diversity']['distinct_3']}")
    del model
    _log(f"TARGETS-DONE -> {out}")
    return 0


def shard_of(prompt_id: str, n: int) -> int:
    """The `--shard` (of `n`) a prompt belongs to: a stable hash of its id, so
    two boxes split one file without overlap and a resume keeps its half."""
    import zlib
    return zlib.crc32(prompt_id.encode()) % n


def served_answer(endpoint: str, served: str, tok, row: dict, a) -> dict:
    """One conversation answered by a served model (Knurlogic's
    /v1/chat/completions, thinking at `--effort`): the prompt rendered here
    with the artifact's own template and the thinking switch the server
    reports it applied, plus the completion's token ids from logprobs
    (thinking, a forced think-end and the end token included)."""
    from vqlab.core.box import knurlogic_client as kc
    doc = {"model": served, "messages": row["messages"], "max_tokens": a.max_tokens,
           "temperature": a.temp, "logprobs": True, "reasoning_effort": a.effort}
    if a.seed >= 0:
        doc["seed"] = a.seed + shard_of(row["id"], 2 ** 31)
    resp = kc.post(endpoint, doc, timeout=ANSWER_TIMEOUT_S, headers=NO_CACHE_KEEP)
    choice = resp["choices"][0]
    thinking = (resp.get("usage") or {}).get("knurlogic", {}).get("thinking") or {}
    prompt = tok.apply_chat_template(row["messages"], add_generation_prompt=True,
                                     tokenize=True,
                                     enable_thinking=thinking.get("applied", "on") != "off")
    done = [int(x["id"]) for x in choice["logprobs"]["content"]]
    return {"id": row["id"], "category": row.get("category"), "holdout": bool(row.get("holdout")),
            "tokens": [int(t) for t in prompt] + done, "finish": choice.get("finish_reason"),
            "thinking": thinking}


def _generate_served(a, todo: list[dict], out: Path) -> None:
    """`--endpoint`: `--concurrency` requests in flight (the server batches
    them), each line written as its answer lands."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from mlx_lm.utils import load_tokenizer
    tok = load_tokenizer(Path(a.model))
    n_tok = 0
    with out.open("a") as f, ThreadPoolExecutor(a.concurrency) as pool:
        futs = [pool.submit(served_answer, a.endpoint, a.served_name or Path(a.model).name,
                            tok, r, a) for r in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n_tok += len(rec["tokens"])
            if i % 16 == 0 or i == len(todo):
                _log(f"  answered {i}/{len(todo)} ({n_tok} tokens)")


def cmd_generate(a) -> int:
    """Answer every conversation of a prompt file with `--model` (any servable
    build: generation only writes the TEXT; the bf16 teacher scores it in
    `targets --text`, so a fast 8-bit writer costs no target fidelity), loaded
    here and batched, or served at `--endpoint` (Knurlogic, thinking at
    `--effort`, e.g. auto). Appends {id, category, holdout, tokens, ...} lines
    to --out and resumes by id; `--shard`/`--shards` take one box's share."""
    out = Path(a.out)
    config.require_storage(out.parent)
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in read_jsonl(Path(a.prompts), strict=True)
            if r["id"] not in done and shard_of(r["id"], a.shards) == a.shard]
    _log(f"{len(done)} answered already, {len(todo)} to go "
         f"(shard {a.shard} of {a.shards}) -> {out}")
    if not todo:
        return 0
    if a.endpoint:
        _generate_served(a, todo, out)
        _log(f"GENERATE-DONE -> {out}")
        return 0
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler

    from vqlab.family.model_loader import load_artifact
    _use_device(a.device)
    if a.seed >= 0:
        mx.random.seed(a.seed)
    model, tok = load_artifact(a.model)
    sampler = make_sampler(temp=a.temp)
    n_tok = 0
    with out.open("a") as f:
        for i in range(0, len(todo), a.batch_size):
            part = todo[i:i + a.batch_size]
            ids = selfgen.batch_answers(model, tok, [r["messages"] for r in part], sampler,
                                        a.max_tokens, a.batch_size)
            for r, t in zip(part, ids, strict=True):
                f.write(json.dumps({"id": r["id"], "category": r.get("category"),
                                    "holdout": bool(r.get("holdout")), "tokens": t}) + "\n")
            f.flush()
            n_tok += sum(len(t) for t in ids)
            _log(f"  answered {min(i + a.batch_size, len(todo))}/{len(todo)} ({n_tok} tokens)")
    _log(f"GENERATE-DONE -> {out}")
    return 0


def text_rows(path: Path, seq_len: int, holdout: bool, n_rows: int) -> np.ndarray:
    """[<= n_rows, seq_len] rows packed from a `generate` file's token lists
    (those whose holdout flag is `holdout`), in file order, each sequence
    whole before the next; the tail short of a full row is dropped."""
    pool = [t for r in read_jsonl(path, strict=True) if bool(r.get("holdout")) == holdout
            for t in r["tokens"]]
    n = min(n_rows, len(pool) // seq_len)
    if n == 0:
        sys.exit(f"REFUSED: {path} has under one {seq_len}-token row of "
                 f"{'held-out' if holdout else 'training'} text")
    return np.array(pool[:n * seq_len], dtype=np.int32).reshape(n, seq_len)


def _forward_progress(i: int, n: int) -> None:
    """The teacher pass's progress line, with GPU memory (a leak shows here
    before the OS kills the process)."""
    import mlx.core as mx
    _log(f"  teacher forward {i}/{n} (active {mx.get_active_memory() / 2**30:.1f}G, "
         f"peak {mx.get_peak_memory() / 2**30:.1f}G)")


def _split_done(d: Path, n_rows: int, seq_len: int, top_k: int, gen_seed: int,
                source: str = "teacher_selfgen") -> bool:
    """A split written by an earlier attempt with the same settings is kept
    (a queue retry resumes); any other content in its place is refused."""
    if not (d / topk_cache.META).exists():
        if d.exists() and any(f.name != VALID for f in d.iterdir()):
            sys.exit(f"REFUSED: {d} holds files but no cache meta; give a new --out")
        return False
    m = read_json(d / topk_cache.META)
    want = {"source": source, "num_samples": n_rows, "seq_len": seq_len,
            "top_k": top_k, "gen_seed": gen_seed if gen_seed >= 0 else "unseeded"}
    if source != "teacher_selfgen":
        want.pop("gen_seed")
    if any(m.get(k) != v for k, v in want.items()) or (gen_seed < 0 and "gen_seed" in want):
        sys.exit(f"REFUSED: {d} is a different (or unseeded) targets cache; give a new --out")
    return True


# ================================================================== train
def check_exportable(artifact: Path, params: dict, paths: list[str]) -> None:
    """Every trainable parameter must be a tensor of the artifact, same shape
    and dtype, and BIT-EQUAL to what the model loaded: a value the loader's
    sanitize() transformed (a norm offset, a renamed key) would export
    tuned numbers into the wrong place."""
    import mlx.core as mx
    art = Artifact.open(artifact)
    missing = [p for p in paths if p not in art.index]
    if missing:
        sys.exit(f"REFUSED: {len(missing)} trainable parameters are not artifact tensors "
                 f"(renamed by the loader?), e.g. {missing[:3]}; export could not place them")
    for shard in sorted({art.index[p] for p in paths}):
        with mx.stream(mx.cpu):
            # by the LINK path: a hub snapshot's realpath is an extension-less
            # blob whose format mx.load cannot infer
            stored = mx.load(str(art.dir / shard))
            for p in (p for p in paths if art.index[p] == shard):
                s, v = stored[p], params[p]
                if s.shape != v.shape or s.dtype != v.dtype or not mx.array_equal(s, v).item():
                    sys.exit(f"REFUSED: {p} as loaded differs from the artifact's bytes "
                             f"(the loader transforms it); it cannot be trained and exported")
        del stored


def run_record(artifact: Path, targets: Path, canary_caches: list[Path],
               cfg: distill_train.TrainConfig, model) -> dict:
    """What a run IS (a resume must match it exactly, export reads it):
    inputs by identity, the settings, and each trainable tensor's storage
    dtype. Unfreezes `model`'s selected groups."""
    paths = vq_train.unfreeze(model, cfg.groups)
    dtypes = {k: v.dtype for k, v in distill_train.flat_trainable(model).items()}
    return {"schema": RUN_SCHEMA, "artifact": str(artifact.resolve()),
            "artifact_fingerprint": provenance.shard_fingerprint(artifact),
            "targets": str(targets.resolve()),
            "targets_meta_sha256": sha256_file(targets / topk_cache.META),
            "canary_caches": [str(c.resolve()) for c in canary_caches],
            "config": cfg.as_json(), "trainable": paths,
            "dtypes": {k: str(v).rsplit(".", 1)[-1] for k, v in dtypes.items()}}


def cmd_train(a) -> int:
    import mlx.core as mx
    _use_device(a.device)
    cfg = distill_train.TrainConfig(
        groups=vq_train.parse_groups(a.train), steps=a.steps, lr=a.lr,
        batch_size=a.batch_size, temperature=a.temp, seed=a.seed, anchor=a.anchor,
        ckpt_every=a.ckpt_every, eval_every=a.eval_every, canary_rows=a.canary_rows,
        canary_stop=not a.no_canary_stop, grad_checkpoint=not a.no_grad_checkpoint,
        snapshot_every=a.snapshot_every, prefix=a.prefix)
    run = Path(a.out)
    config.require_storage(run.parent)
    from vqlab.family.model_loader import load_artifact
    model, _ = load_artifact(a.artifact)
    rec = run_record(Path(a.artifact), Path(a.targets), [Path(c) for c in a.canary_cache],
                     cfg, model)
    if (run / RUN_JSON).exists():
        old = read_json(run / RUN_JSON)
        diff = sorted(k for k in rec if old.get(k) != rec[k])
        if diff:
            sys.exit(f"REFUSED: {run} holds a different run ({', '.join(diff)} differ); "
                     f"give a new --out")
        rec["parity"] = old.get("parity")
    else:
        check_exportable(Path(a.artifact), distill_train.flat_trainable(model),
                         rec["trainable"])
        targets = distill_train.Targets.load(Path(a.targets), rows=1, prefix=cfg.prefix)
        acfg = Artifact.open(a.artifact).config
        vocab = acfg.get("vocab_size") or acfg.get("text_config", {}).get("vocab_size")
        if vocab and int(mx.max(targets.indices).item()) >= vocab:
            sys.exit("REFUSED: the targets index tokens beyond the student's vocabulary "
                     "(a different tokenizer?)")
        rec["parity"] = parity_gate(model, targets.tokens, a.parity_tokens, a.parity_tol)
        run.mkdir(parents=True, exist_ok=True)
        write_json_atomic(run / RUN_JSON, rec)
    targets = distill_train.Targets.load(Path(a.targets), prefix=cfg.prefix)
    canaries = [distill_train.Targets.load(Path(c), cfg.canary_rows, prefix=cfg.prefix)
                for c in [*_valid_split(Path(a.targets)), *a.canary_cache]]
    _log(f"{len(targets.tokens)} target rows x {targets.tokens.shape[1]}, "
         f"{len(canaries)} canary caches; teacher {targets.meta.get('teacher')}")
    distill_train.train(model, targets, run, cfg, canaries, _log)
    return 0


def _valid_split(targets: Path) -> list[Path]:
    return [targets / VALID] if (targets / VALID / topk_cache.META).exists() else []


def parity_gate(model, tokens: np.ndarray, n_tokens: int, tol: float) -> dict:
    """Run vq_train.parity on the first n_tokens of the first row; refuse
    above tol (relative to max |logit|). n_tokens 0 records a skip, for a
    CPU run where the runtime's Metal kernels cannot execute."""
    if n_tokens <= 0:
        _log("parity check SKIPPED (--parity-tokens 0): the runtime forward was not compared")
        return {"skipped": True}
    rep = vq_train.parity(model, tokens[:1, :n_tokens])
    rep["tol"] = tol
    _log(f"parity: max |diff| {rep['max_abs_diff']:.4g} ({rep['max_rel_diff']:.2e} of max "
         f"|logit|), argmax agreement {rep['argmax_agreement']:.4f}")
    if rep["max_rel_diff"] > tol:
        sys.exit(f"REFUSED: the training graph's logits differ from the runtime's by "
                 f"{rep['max_rel_diff']:.2e} (> --parity-tol {tol}); tuned params would "
                 f"be tuned for a different interpreter")
    return rep


# ================================================================= export
def cmd_export(a) -> int:
    import mlx.core as mx
    run, out = Path(a.run), Path(a.out)
    rec = read_json(run / RUN_JSON)
    state = read_json(run / distill_train.STATE)
    tuned = distill_train.snapshot(run, a.step) if a.step else run / distill_train.FINAL
    if a.step and not tuned.exists():
        sys.exit(f"REFUSED: {run} kept no snapshot at step {a.step} (--snapshot-every)")
    if not a.step and not state.get("done"):
        sys.exit(f"REFUSED: {run} has not finished training (step {state.get('step')})")
    base = Path(rec["artifact"])
    if provenance.shard_fingerprint(base) != rec["artifact_fingerprint"]:
        sys.exit(f"REFUSED: {base} changed since training (shard fingerprint); the tuned "
                 f"params describe the artifact as it was")
    if out.exists() or out.resolve() == base.resolve():
        sys.exit(f"REFUSED: {out} exists; export always writes a NEW dir")
    config.require_storage(out.parent)
    dtypes = {k: getattr(mx, v) for k, v in rec["dtypes"].items()}
    final = dict(mx.load(str(tuned)))
    init = dict(mx.load(str(run / distill_train.INIT)))
    new = distill_train.storage_cast(final, dtypes)
    drift = distill_train.rel_delta(final, init)
    modules = {k: {"rel_delta": drift[k], "dtype": rec["dtypes"][k],
                   "max_abs_init": float(mx.max(mx.abs(init[k])).item()),
                   "max_abs_tuned": float(mx.max(mx.abs(new[k].astype(mx.float32))).item())}
               for k in sorted(new)}
    unchanged = [k for k in new if mx.array_equal(new[k], init[k].astype(dtypes[k])).item()]
    if len(unchanged) == len(new):
        sys.exit("REFUSED: after rounding to the storage dtype no tuned tensor differs from "
                 "the base; nothing to write")
    write_with_tensors(Artifact.open(base), out, new)
    tmeta = read_json(Path(rec["targets"]) / topk_cache.META)
    provenance.write_build_record(
        out, tool="distill", script=__file__, ap=parser(), args=a,
        method={"recipe": "output-level distillation (DWQ-style): whole-model top-k KL "
                          "against the teacher, codes and geometry frozen",
                "calibration": "the teacher's own generations (fit distill targets); "
                               "no external data; house corpora held out",
                "calibration_source": tmeta.get("source"),
                "calibration_teacher": tmeta.get("teacher"),
                "calibration_seeds": tmeta.get("seeds"),
                "calibration_gen_seed": tmeta.get("gen_seed"),
                "exported_step": a.step or state.get("step"),
                "calibration_temp": tmeta.get("temp"),
                "targets_meta_sha256": rec["targets_meta_sha256"],
                "trainable_groups": rec["config"]["groups"],
                "train_config": rec["config"],
                "steps_run": state["step"], "stopped": state.get("stopped"),
                "kept_step": state["best_step"] if state.get("stopped") else state["step"],
                "parity": rec.get("parity"),
                "unchanged_after_rounding": sorted(unchanged),
                "runtime_profile": "unchanged: the base's config and runtime",
                "naming": "v3 is a build/release name only, never a runtime profile value"},
        inputs=[("base", base), ("targets", Path(rec["targets"])), ("run", run)],
        modules=modules)
    worst = max(drift, key=drift.get)
    _log(f"EXPORT-DONE: {len(new)} tensors ({len(unchanged)} unchanged after rounding), "
         f"max rel delta {drift[worst]:.2e} ({worst}) -> {out}")
    return 0


# =================================================================== main
def _generate_args(g: argparse.ArgumentParser) -> None:
    """`fit distill generate`'s flags."""
    g.add_argument("--model", required=True, help="the writer: any servable build")
    g.add_argument("--prompts", required=True,
                   help="JSONL of {id, messages, category?, holdout?}")
    g.add_argument("--out", required=True, help="JSONL of answered token lists (resumes)")
    g.add_argument("--max-tokens", type=int, default=1024, help="answer length cap")
    g.add_argument("--batch-size", type=int, default=32, help="sequences decoded at once")
    g.add_argument("--temp", type=float, default=0.7)
    g.add_argument("--seed", type=int, default=1234, help="sampling seed; -1 = unseeded")
    g.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    g.add_argument("--endpoint", help="a served model's URL (Knurlogic) instead of loading "
                   "--model here; --model then only supplies the chat template")
    g.add_argument("--served-name", help="the served model's name (default: --model's dir name)")
    g.add_argument("--effort", default="auto", help="reasoning_effort sent with --endpoint")
    g.add_argument("--concurrency", type=int, default=32, help="requests in flight (--endpoint)")
    g.add_argument("--shard", type=int, default=0, help="this box's share of the prompts: "
                   "the ones whose id hashes to it modulo --shards")
    g.add_argument("--shards", type=int, default=1, help="boxes splitting the prompt file")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vqlab fit distill", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("targets", help="self-generate from the teacher, cache its top-k")
    t.add_argument("--teacher", required=True, help="bf16 teacher dir (generates and is cached)")
    t.add_argument("--out", required=True, help="new cache dir (score kl format; valid/ inside)")
    t.add_argument("--tokens", type=int, default=65536, help="training tokens (rows x seq-len)")
    t.add_argument("--seq-len", type=int, default=1024)
    t.add_argument("--top-k", type=int, default=1024, help="raise until captured_mass > 0.99")
    t.add_argument("--batch-size", type=int, default=1, help="rows per teacher forward")
    t.add_argument("--valid-frac", type=float, default=0.05,
                   help="held-out canary split, generated under seed+1 (0: none)")
    t.add_argument("--seeds", choices=["builtin", "text"], default="builtin",
                   help="builtin = the 20 one-word seeds + bare BOS + empty chat turn; "
                        "text = the seeds only")
    t.add_argument("--temp", type=float, default=selfgen.TEMP)
    t.add_argument("--max-per-seed", type=int, default=selfgen.MAX_PER_SEED)
    t.add_argument("--seed", type=int, default=1234, help="generation seed; -1 = unseeded")
    t.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    t.add_argument("--dry-run", action="store_true", help="print the plan, load nothing")
    t.add_argument("--text", help="score this `generate` file instead of self-generating "
                   "(training rows from its conversations, valid/ from its held-out ones)")
    _generate_args(sub.add_parser("generate",
                                  help="answer a prompt file (any model writes the text)"))
    r = sub.add_parser("train", help="tune the selected groups against a targets cache")
    r.add_argument("--artifact", required=True, help="base VQ artifact (never edited)")
    r.add_argument("--targets", required=True, help="cache dir from `targets`")
    r.add_argument("--out", required=True,
                   help="run dir (checkpoints, state); re-running resumes it")
    r.add_argument("--train", default="codebooks,scales",
                   help="trainable groups: codebooks,scales,affine,norms; +name adds to the "
                        "default (e.g. +affine)")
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
                        "bounds a step's memory, and stays exact (the teacher saw that prefix)")
    r.add_argument("--snapshot-every", type=int, default=0,
                   help="keep the tuned params every N steps (small; export --step N later)")
    r.add_argument("--eval-every", type=int, default=25, help="canary interval (steps)")
    r.add_argument("--canary-cache", action="append", default=[],
                   help="extra canary cache (e.g. a house-corpus slice); repeatable")
    r.add_argument("--canary-rows", type=int, default=8)
    r.add_argument("--no-canary-stop", action="store_true",
                   help="keep training when the canary rises above its step-0 value")
    r.add_argument("--no-grad-checkpoint", action="store_true",
                   help="no per-layer gradient boundary: the whole step's graph stays "
                        "alive (several times the memory; for diagnosis)")
    r.add_argument("--parity-tokens", type=int, default=16,
                   help="tokens for the graph-vs-runtime logit check (0: skip, e.g. on CPU)")
    r.add_argument("--parity-tol", type=float, default=1e-2,
                   help="max |logit diff| / max |logit| allowed")
    r.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    e = sub.add_parser("export", help="write the tuned artifact into a NEW dir")
    e.add_argument("--run", required=True, help="run dir from `train` (finished, or with --step)")
    e.add_argument("--out", required=True, help="new artifact dir (must not exist)")
    e.add_argument("--step", type=int, default=0,
                   help="export the snapshot kept at this step instead of the final params")
    sub.add_parser("selftest", help="CPU synthetic check (no model, no GPU)")
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    if a.cmd == "selftest":
        # the check lives in vqlab.selftest.distill_checks; the CLI routes
        # `vqlab fit distill selftest` there (commands.SELFTEST_ROUTES)
        sys.exit("distill's self-check lives in vqlab.selftest.distill_checks: run "
                 "`vqlab fit distill selftest`")
    return {"generate": cmd_generate, "targets": cmd_targets, "train": cmd_train,
            "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
