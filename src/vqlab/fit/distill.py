#!/usr/bin/env python3
"""vqlab fit distill -- output-level distillation of a VQ artifact.

    vqlab fit distill generate --model M --prompts P.jsonl --out TEXT.jsonl
    vqlab fit distill targets --teacher T --out CACHE [--text TEXT.jsonl] [--tokens N]
        [--student-template DIR [--buckets 4096,8192,16384]]
    vqlab fit distill targets-merge --into CACHE --add NEW_CACHE [--name DIR]
    vqlab fit distill train --artifact A --targets CACHE --out RUN [--train +affine]
    vqlab fit distill export --run RUN --out NEW [--step N | --init]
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
    scales (default), +affine (what DWQ tunes minus the lm_head and the
    experts: attention, linear-attention, shared expert; split as
    +affine-attn / +affine-mlp), +affine-experts (affine expert stacks),
    +norms; LoRA adapters on any base (lora-attn, lora-linear-attn,
    lora-mlp, lora-shared, lora-experts; --lora-rank/--lora-alpha/--lora-lr,
    merged on export) and full-linear (a small dense student's plain
    linears whole); two probes the VQ format does not carry, so their runs export
    MATERIALIZED (plain weights) and do not load under the base's runtime:
    vq-offsets (a per-group offset) and codebooks-per-expert (each switch
    module's codebook untied into private per-expert copies, its own
    --codebook-lr). Affine groups skip 8-bit linears, as DWQ does, unless
    the affine-8bit modifier is selected (a probe on an 8-bit base).
    E27/E28 collapsed OOD tuning attention at 2 bits; the paired 3-corpus
    `vqlab kl-ladder` is the only verdict, on the exported snapshots
    (`vqlab score kl-snapshots` scores them all).
    The canary (valid split + any --canary-cache) is opt-in (--eval-every
    N): it is the training distribution and does not track the gate.
  * training runs the differentiable decode graph, never a fused kernel;
    a parity check against the runtime's logits runs before the first step.
  * `--stream` (fit/stream_train.py) runs the same loop over the
    layer-streamed step: `resident` keeps the weights loaded and holds one
    layer's activations (full-length rows of the 35B fit), `disk` also pages
    each layer from the artifact's shards (models larger than RAM), and
    with vq-latent keeps each layer's latents, Adam and codes in its page,
    one layer's in memory at a time (give it --parity-tokens 0).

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
import dataclasses
import functools
import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from vqlab import config
from vqlab.core.artifacts.artifact import moe_layout, text_config
from vqlab.core.box import memory
from vqlab.core.box.device import default_device
from vqlab.core.source import mem_estimate, topk_cache
from vqlab.fit import (
    cross_template,
    distill_eval,
    distill_export,
    distill_seen,
    distill_train,
    selfgen,
    stream_train,
    targets,
    vq_train,
)
from vqlab.fit.vq_train import DistillError
from vqlab.util.fs import GIB, read_json, read_jsonl, write_json_atomic
from vqlab.util.hashing import sha256_file
from vqlab.util.log import make_log
from vqlab.util.ranges import parse_ranges

SELFGEN_TOKENS = 65536      # training tokens `targets` self-generates by default
DEFAULT_LORA_RANK = 16      # the plan's r16-32 range, low end (PLAN-27B-TO-35B section 2)
DEFAULT_LORA_LR = 1e-4      # the plan's LoRA lr (section 6); B starts at 0, so --lr's 1e-5
                            # (sized for VQ codebooks) would barely move it
# stage-alpha's lr: a factor starts at 1.0 and Adam moves it ~lr a step, so
# --lr's 1e-5 moves it ~1e-3 in 100 steps: about one fp16 ulp at 1.0
# (9.8e-4) and under bf16's (7.8e-3), the codebook a scalar factor is
# refolded into on export; 1e-3 lets it move ~0.1 in such a run
DEFAULT_STAGE_ALPHA_LR = 1e-3
_log = make_log(stamp=True)
DEFAULT_SEQ_LEN = 1024      # targets' row length without --seq-len or --buckets


def _split_watch(a, mem: dict) -> tuple[Callable[[], None], dict]:
    """One split's check between teacher batches and the record its meta
    carries: the memory guard's `mem`, with this split's own thermal
    pauses (write_split's `check` and `record`)."""
    split_mem = {**mem, "thermal_pauses": []}
    return (memory.step_watchdog("the targets pass", a.force_memory, split_mem, _log),
            {"memory": split_mem})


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
    --out and resumes by id; `--shard`/`--shards` take one box's share.
    `--continue-capped FILE`: FILE's answers that hit their cap continue
    from their own ids to a whole answer of --max-tokens (the rest are
    carried over as they are; _continue_capped). `--tuned RUN[:STEP]`: a
    training snapshot's params applied in place to --model (no export),
    refused before anything loads and named in --out's record, so a resume
    under another --tuned (or none) is refused."""
    out = Path(a.out)
    config.require_storage(out.parent)
    how = selfgen.sampling_of(a, GENERATE_TEMP)
    record = selfgen.answer_record(how, Path(a.model), a.endpoint,
                                   a.served_name or Path(a.model).name,
                                   Path(a.prompts), a.shard, a.shards)
    record["tuned"] = distill_export.check_tuned_spec(Path(a.model), a.tuned, a.endpoint)
    if a.continue_capped:
        if a.endpoint:
            raise DistillError("--continue-capped decodes here: it cannot use --endpoint")
        src = Path(a.continue_capped)
        record["continued_from"] = {"file": str(src.resolve()), "sha256": sha256_file(src)}
        finished, jobs = _capped_source(a, how, record)
    selfgen.check_answer_record(out, record)
    selfgen.drop_torn_tail(out)
    done = {r["id"] for r in read_jsonl(out)}
    if a.continue_capped:
        return _continue_capped(a, out, how, done, finished, jobs)
    todo = [r for r in read_jsonl(Path(a.prompts), strict=True)
            if r["id"] not in done and selfgen.shard_of(r["id"], a.shards) == a.shard]
    _log(f"{len(done)} answered already, {len(todo)} to go "
         f"(shard {a.shard} of {a.shards}) -> {out}")
    if not todo:
        return 0
    from mlx_lm.utils import load_tokenizer
    tok = load_tokenizer(Path(a.model))
    if a.endpoint:
        selfgen.generate_served(a.endpoint, a.served_name or Path(a.model).name,
                                tok, todo, out, how, a.concurrency, _log)
    else:
        _generate_here(a, selfgen.fresh_jobs(tok, todo), out, how, len(done))
    _log(f"GENERATE-DONE -> {out}")
    return 0


def _capped_source(a, how: selfgen.Sampling, record: dict
                   ) -> tuple[list[dict], list[selfgen.Job]]:
    """--continue-capped's file split (selfgen.continuation), refused before
    --out's record is written when the file was sampled otherwise than `how`
    or by another writer than `record` names (selfgen.check_continuable), or an
    answer's id is not in --prompts."""
    selfgen.check_continuable(Path(a.continue_capped), how, record)
    finished, jobs = selfgen.continuation(Path(a.continue_capped), a.max_tokens)
    asked = {r["id"] for r in read_jsonl(Path(a.prompts), strict=True)}
    stray = sorted(({r["id"] for r in finished} | {j.row["id"] for j in jobs}) - asked)
    if stray:
        raise DistillError(f"{len(stray)} answers of {a.continue_capped} answer no prompt "
                           f"of {a.prompts} (e.g. {stray[:3]}): give the prompt file it "
                           f"was written from")
    return finished, jobs


def _continue_capped(a, out: Path, how: selfgen.Sampling, done: set[str],
                     finished: list[dict], jobs: list[selfgen.Job]) -> int:
    """generate --continue-capped: this shard's finished answers not yet in
    --out copied over, then its capped ones continued here, resuming by id."""

    def mine(i: str) -> bool:
        return i not in done and selfgen.shard_of(i, a.shards) == a.shard
    finished = [r for r in finished if mine(r["id"])]
    jobs = [j for j in jobs if mine(j.row["id"])]
    selfgen.append_answers(out, finished)
    _log(f"{len(done)} written already, {len(finished)} finished carried over, "
         f"{len(jobs)} capped to continue to {a.max_tokens} (shard {a.shard} of "
         f"{a.shards}) -> {out}")
    if jobs:
        _generate_here(a, jobs, out, how, len(done) + len(finished))
    _log(f"GENERATE-DONE -> {out}")
    return 0


def _generate_here(a, todo: list[selfgen.Job], out: Path, how: selfgen.Sampling,
                   answered: int) -> None:
    """`generate` with the model loaded here: its peak estimated before it
    loads (selfgen.memory_estimate over the longest prompt at a whole
    answer of --max-tokens, a continued answer's own ids included; its
    caches held to the KV budget: `--kv-budget` GiB, or what memory.usable_bytes leaves
    beside the weights, selfgen.default_kv_budget) and guarded as
    targets/train are, pressure checked while it decodes; prompts start as
    the budget allows, staggered (selfgen.Admission). The guard's record,
    the budget and the run's peak live tokens and, after `answered` answers
    already on disk, the resume's facts (selfgen.resume_facts) join the
    answer file's `runs`. A --tuned snapshot's tensors join the estimate
    (distill_export.tuned_bytes) and are applied after the load."""
    from vqlab.core.artifacts.artifact import Artifact
    from vqlab.family.model_loader import load_artifact
    art = Artifact.open(a.model)
    longest = max(len(j.prompt) for j in todo)
    batch = min(a.batch_size, len(todo))
    budget = _kv_budget(a, art.size(), art.config, batch, longest)
    need = selfgen.memory_estimate(art.size(), art.config, batch, longest, a.max_tokens,
                                   budget)
    need += distill_export.tuned_bytes(Path(a.model), a.tuned)
    _log(f"generation estimate {need / GIB:.1f} GiB against the GPU's working set of "
         f"{memory.gpu_working_set_bytes() / GIB:.1f} GiB")
    mem = memory.guard(need, "generation", a.force_memory, _log)
    admission = selfgen.Admission(art.config, budget,
                                  selfgen.ADMIT_GAP_STEPS if budget is not None else 0,
                                  a.kv_reserve_tokens, a.isolate_tokens)
    run = {"memory": mem, "batch_size": a.batch_size, "longest_prompt": longest,
           **admission.record(), **selfgen.resume_facts(how, answered)}
    selfgen.note_answer_run(out, run)
    model, tok = load_artifact(a.model)
    if tuned := distill_export.applied_tuned(model, Path(a.model), a.tuned):
        _log(f"tuned params applied: {tuned}")
        run["tuned"] = tuned
    try:
        selfgen.generate_local(model, tok, todo, out, how, a.batch_size, _log,
                               memory.step_watchdog("generation", a.force_memory, mem,
                                                    _log), admission)
    finally:        # a pause or a kill keeps the thermal pauses and peaks so far
        selfgen.note_answer_run(out, {**run, **admission.record()}, replace_last=True)


def _kv_budget(a, weights: int, cfg: dict, batch: int, longest: int) -> int | None:
    """The bytes `generate`'s caches may take: `--kv-budget` GiB, refused
    when it cannot hold one sequence of the longest prompt or (unless
    --force-memory) is more than the memory usable now leaves beside the
    weights; else derived from that memory (None under --force-memory:
    --batch-size alone)."""
    if a.kv_budget is not None:
        budget = int(a.kv_budget * GIB)
        room = selfgen.kv_room(memory.usable_bytes(), weights, cfg, batch)
        if not a.force_memory and budget > room:
            raise DistillError(f"--kv-budget {a.kv_budget} GiB is more than the "
                               f"{room / GIB:.1f} GiB usable now beside the weights; "
                               f"lower it, or free memory")
        if not selfgen.budget_slots(budget, cfg, batch, longest, a.max_tokens):
            one = selfgen.cache_peak_bytes(cfg, [longest + a.max_tokens])
            raise DistillError(f"--kv-budget {a.kv_budget} GiB cannot hold one sequence of "
                               f"the longest prompt ({longest} + {a.max_tokens} tokens: "
                               f"{one / GIB:.2f} GiB)")
    elif a.force_memory:
        return None
    else:
        budget = selfgen.default_kv_budget(memory.usable_bytes(), weights, cfg, batch,
                                           longest, a.max_tokens)
    if a.kv_reserve_tokens is not None and a.isolate_tokens is None:
        worst = selfgen.cache_peak_bytes(cfg, [longest + a.max_tokens] * batch)
        room = (selfgen.kv_room(memory.usable_bytes(), weights, cfg, batch)
                - selfgen.UNPRICED_BYTES)
        if worst > room:
            raise DistillError(f"--kv-reserve-tokens admits more answers than the "
                               f"{room / GIB:.1f} GiB beside the weights holds if all "
                               f"{batch} run to the cap ({worst / GIB:.1f} GiB); add "
                               f"--isolate-tokens so long answers leave the batch, or "
                               f"lower --batch-size")
    slots = selfgen.budget_slots(budget, cfg, batch, longest, a.max_tokens)
    _log(f"kv budget {budget / GIB:.1f} GiB: {slots} of {batch} sequences of the longest "
         f"prompt at once")
    return budget


# ================================================================ targets
def cmd_targets(a) -> int:
    """The teacher's top-k over calibration text, written as a targets cache
    (targets.write_split) with a `valid/` split: self-generated text under
    --seed (valid under seed+1), or a `generate` file's rows (--text: every
    full row by default, its held-out conversations as valid/)."""
    text = Path(a.text) if a.text else None
    if a.student_template and not text:
        raise DistillError("--student-template re-renders a `generate` file: give --text")
    if a.seeds_file and not text:
        selfgen.read_seeds_file(Path(a.seeds_file))     # refuse a bad file before loading
    buckets = targets.parse_buckets(a.buckets) if a.buckets else ()
    if buckets and not a.student_template:
        raise DistillError("--buckets holds one conversation per row: give --text and "
                           "--student-template (the teacher's own dir for one template)")
    if buckets and a.seq_len is not None:
        raise DistillError("--buckets gives the row lengths: drop --seq-len")
    a.seq_len = a.seq_len or DEFAULT_SEQ_LEN
    if a.score_chunk < 0:
        raise DistillError(f"--score-chunk {a.score_chunk}: give 0 (one pass) or a positive "
                           f"piece length")
    if buckets and a.tokens is not None:
        raise DistillError("--buckets keeps every conversation that fits: drop --tokens")
    tokens = a.tokens if a.tokens is not None else (None if text else SELFGEN_TOKENS)
    n_train = None if tokens is None else tokens // a.seq_len
    n_valid = (max(1, round(tokens * a.valid_frac / a.seq_len))
               if tokens is not None and a.valid_frac and not text else 0)
    plan = {"teacher": a.teacher, "out": a.out, "rows": n_train or "all",
            "valid_rows": n_valid if not text else "the file's held-out rows",
            "seq_len": a.seq_len, "top_k": a.top_k, "seeds": a.seeds_file or a.seeds,
            "seed_framing": a.seed_framing, "temp": a.temp,
            "gen_seed": a.seed, "text": a.text, "score_chunk": a.score_chunk}
    if buckets:
        plan.update(seq_len=None, buckets=list(buckets), bucket_rule=targets.BUCKET_RULE,
                    rows_per_bucket="unknown in a dry run: the conversations are aligned "
                                    "under both templates first, which needs the tokenizers",
                    max_cache_bytes_per_row={b: targets.cache_disk_bytes(1, b, a.top_k)
                                             for b in buckets})
    if a.dry_run:
        print("DRY RUN -- nothing loaded, nothing written. Plan:")
        print(json.dumps(plan, indent=1))
        return 0
    if tokens is not None and tokens < a.seq_len:
        raise DistillError(f"--tokens {tokens} < --seq-len {a.seq_len}: no full row")
    out = Path(a.out)
    config.require_storage(out.parent)
    from vqlab.core.artifacts.artifact import Artifact
    from vqlab.family import version_stamp
    from vqlab.family.model_loader import load_artifact, vocab_size
    teacher = Artifact.open(a.teacher)
    # a bucketed pass is priced at each bucket's batch, the dearest guarding
    shapes = (list(zip(targets.rows_for(a.batch_size, buckets), buckets, strict=True))
              if buckets else [(a.batch_size, a.seq_len)])
    mem = memory.guard(max(mem_estimate.topk_forward_bytes(
        teacher.size(), b, s, vocab_size(teacher.config), teacher.config, a.score_chunk)
        for b, s in shapes),
        "the targets pass", a.force_memory, _log)
    import mlx.core as mx
    # read on the CPU stream, evaluated inside the block (FINDINGS IV.1): a
    # 35B bf16 teacher's reads inside a GPU command buffer trip the watchdog.
    # These are training targets, not a gate number, so the load path's
    # rounding is not a harness question.
    with mx.stream(mx.cpu):
        model, tok = load_artifact(a.teacher, lazy=True)
        mx.eval(model.parameters())
    # score_chunk only when set, so a cache written before the flag still
    # matches; a bucketed split's manifest carries it (and a merge's
    # `sources` keep each source's own), the same forward in pieces
    common = {"teacher": a.teacher, "seed": a.seed, "chat_wrapped": bool(text),
              "numerics": version_stamp.build(model_dir=a.teacher, model=model,
                                              variant=None),
              **({"score_chunk": a.score_chunk} if a.score_chunk else {})}
    if text and a.student_template:
        _score_cross(a, model, tok, text, out, n_train, common, mem, buckets)
    elif text:
        _score_text(a, model, text, out, n_train, common, mem)
    else:
        _score_selfgen(a, model, tok, out, n_train, n_valid, common, mem)
    del model
    _log(f"TARGETS-DONE -> {out}")
    return 0


def _score_text(a, model, text: Path, out: Path, n_train: int | None,
                common: dict, mem: dict) -> None:
    """targets --text: the file's training rows, then its held-out rows as
    valid/ (none: no split), each skipped when already scored."""
    selfgen.warn_unanswered(text, _log)
    source = {**common, "source": targets.SCORED_TEXT, "text_sha256": sha256_file(text),
              "text": str(text.resolve()), "gen_seed": a.seed}
    for d, holdout in ((out, False), (out / targets.VALID, True)):
        rows, available = selfgen.text_rows(text, a.seq_len, holdout, n_train)
        if not len(rows):
            if not holdout:
                raise DistillError(f"{text} has under one {a.seq_len}-token row of "
                                   f"text")
            _log(f"{text} has no held-out conversations: no {targets.VALID}/ split")
            continue
        _log(f"{d}: using {len(rows)} of {available} available "
             f"{'held-out' if holdout else 'training'} rows")
        identity = targets.split_identity(source, targets.VALID if holdout else "train",
                                          a.seq_len, a.top_k, a.batch_size)
        _report(d, targets.write_split(model, d, identity, len(rows), lambda r=rows: r,
                                       _forward_progress, *_split_watch(a, mem)))


def _score_cross(a, model, tok, text: Path, out: Path, n_train: int | None,
                 common: dict, mem: dict, buckets: tuple[int, ...] = (),
                 topk: topk_cache.BatchTopK | None = None) -> None:
    """targets --text --student-template: each conversation scored by the
    teacher under its own template and cached on the student's rows
    (fit/cross_template.py), one conversation per row, prompt and framing
    masked out, the teacher's extra ids dropped; training rows, then the
    held-out ones as valid/. With `buckets` each split is length-bucketed
    (targets.py: one cache per bucket, every conversation whole or
    dropped, then the split's buckets.json). `topk` replaces the teacher
    forward of each batch (topk_cache.BatchTopK)."""
    from mlx_lm.utils import load_tokenizer
    stok = load_tokenizer(Path(a.student_template))
    write_cross(a, model, cross_plan(a, tok, stok, text, out, n_train, common, buckets),
                mem, topk)


@dataclasses.dataclass
class CrossSplit:
    """One split of a cross-template targets pass: its dir, its rows (one
    length, or bucketed) and the (dir, row length, rows, teacher batch)
    parts its caches are scored from."""
    d: Path
    split: str
    what: str
    rows: cross_template.Rows | cross_template.BucketedRows
    parts: list[tuple[Path, int, cross_template.Rows, int]]   # dir, row length, rows, batch
    note: str


@dataclasses.dataclass
class CrossPlan:
    """A cross-template targets pass before any teacher forward: the source
    identity, the dropped teacher ids, the splits and their buckets."""
    source: dict
    drop: np.ndarray
    splits: list[CrossSplit]
    buckets: tuple[int, ...]

    def done(self, top_k: int) -> set[Path]:
        """The parts an earlier run finished under this plan's identity
        (targets.split_done, which refuses any other content in their
        place): their rows need no teacher forward."""
        return {part for sp in self.splits for part, seq, r, batch in sp.parts
                if r.spans and targets.split_done(part, targets.split_identity(
                    self.source, sp.split, seq, top_k, batch), len(r.spans))}

    def teacher_rows(self, skip: frozenset[Path] | set[Path] = frozenset()
                     ) -> list[tuple[np.ndarray, list[int]]]:
        """Every part's teacher rows in the order write_cross scores them,
        each as (the padded row a teacher batch holds, its ids without the
        padding): a row is its prompt and the answer tokens its span keeps
        (t0 + 1 + n ids), so a forward over the second computes no padded
        position. The parts in `skip` are left out."""
        return [(r.teacher[i], r.teacher[i, :t0 + n + 1].tolist())
                for sp in self.splits for part, _, r, _ in sp.parts if part not in skip
                for i, (t0, _, n) in enumerate(r.spans)]


def cross_plan(a, tok, stok, text: Path, out: Path, n_train: int | None, common: dict,
               buckets: tuple[int, ...] = ()) -> CrossPlan:
    """The rows of `_score_cross` and the identity their caches carry,
    built from the tokenizers alone (nothing loaded): the training split,
    then the held-out one (none when the file holds none)."""
    selfgen.warn_unanswered(text, _log)
    student_dir = Path(a.student_template)
    drop = cross_template.drop_ids(tok, stok, parse_ranges(a.drop_ids or ""))
    _log(f"{len(drop)} teacher ids are dropped from the top-k: {drop.tolist()[:10]}")
    source = {**common, "source": targets.SCORED_TEXT, "text_sha256": sha256_file(text),
              "text": str(text.resolve()), "gen_seed": a.seed,
              "student_template": str(student_dir.resolve()),
              "student_template_sha256": {f.name: sha256_file(f) for f in (
                  student_dir / "chat_template.jinja", student_dir / "tokenizer_config.json")
                  if f.exists()},
              "loss_weights": "answer", "drop_ids": drop.tolist(),
              "answer_end": cross_template.ANSWER_END}
    if buckets:
        source["buckets"] = list(buckets)
    if a.include_capped:
        recs, capped = selfgen.stamped_answers(text), []
    else:
        recs, capped = selfgen.finished_answers(text)
    if capped:      # in the identity only when some were left out: older caches still match
        source["capped_answers_skipped"] = len(capped)
    splits = []
    for d, holdout in ((out, False), (out / targets.VALID, True)):
        what = f"{d.name} ({'held-out' if holdout else 'training'})"
        split = targets.VALID if holdout else "train"
        mine = (r for r in recs if bool(r.get("holdout")) == holdout)
        if buckets:
            rows = cross_template.bucket_rows(mine, tok, stok, buckets, tok.eos_token_id,
                                              stok.eos_token_id)
            # the teacher's batch per bucket: about constant padded tokens
            parts = [(d / targets.bucket_dir(b), b, r, n) for (b, r), n in zip(
                rows.rows.items(), targets.rows_for(a.batch_size, buckets), strict=True)]
        else:
            rows = cross_template.build_rows(mine, tok, stok, a.seq_len, tok.eos_token_id,
                                             stok.eos_token_id, None if holdout else n_train)
            parts = [(d, a.seq_len, rows, a.batch_size)]
        cross_template.check_refusals(rows, what)
        if buckets:          # before any teacher batch: what the split will hold
            _log(f"{what}: rows per bucket "
                 f"{ {b: len(r.spans) for b, r in rows.rows.items()} }; {rows.too_long} "
                 f"conversations longer than {buckets[-1]} dropped whole"
                 + (f" (longest {rows.longest_dropped})" if rows.too_long else ""))
        if not len(rows.spans):
            why = (f"all {rows.too_long} of its conversations are longer than the largest "
                   f"bucket ({buckets[-1]}; longest {rows.longest_dropped})"
                   if buckets and rows.too_long else None)
            if not holdout:
                raise DistillError(f"{text}: {why}" if why
                                   else f"{text} has no conversation that aligns")
            _log(f"{text}: {why or 'no held-out conversations'}: no {targets.VALID}/ split")
            continue
        skipped = sum(bool(r.get("holdout")) == holdout for r in capped)
        capped_note = (f"{skipped} stopped at their cap skipped"
                       f"{'' if a.include_capped else '; --include-capped keeps them'}")
        if buckets:      # the split's, once, not each bucket's
            _log(f"{d}: {capped_note}")
        splits.append(CrossSplit(d, split, what, rows, parts,
                                 "" if buckets else f" ({capped_note})"))
    return CrossPlan(source, drop, splits, buckets)


def write_cross(a, model, plan: CrossPlan, mem: dict,
                topk: topk_cache.BatchTopK | None = None) -> None:
    """Every split of `plan` scored into its caches, a bucketed split's
    manifest written after its buckets."""
    for sp in plan.splits:
        _write_cross_parts(a, model, sp.parts, plan.source, sp.split, sp.what, plan.drop,
                           mem, sp.note, topk)
        if plan.buckets:
            r = sp.rows
            targets.write_manifest(sp.d, plan.source, plan.buckets,
                                   {b: len(x.spans) for b, x in r.rows.items()},
                                   r.too_long, r.longest_dropped, r.refused)
            _log(f"{sp.d}: {targets.BUCKETS} written")


def _write_cross_parts(a, model, parts: list, source: dict, split: str, what: str,
                       drop, mem: dict, note: str,
                       topk: topk_cache.BatchTopK | None = None) -> None:
    """Each (dir, row length, rows, teacher batch) of a cross-template
    split scored into its cache: one part, or one per length bucket (an
    empty bucket has none); `note` joins each part's log line."""
    for part, seq, r, batch in parts:
        if not r.spans:
            continue
        _log(f"{part}: {len(r.spans)} conversations, "
             f"{int(r.weights.sum())} answer positions{note}, cache "
             f"~{targets.cache_disk_bytes(len(r.spans), seq, a.top_k) / 1e9:,.1f} GB")
        identity = targets.split_identity(source, split, seq, a.top_k, batch)
        student = targets.StudentRows(
            r.student, r.weights, r.remap(drop),
            lambda m, w=f"{what} {part.name}": cross_template.check_dropped(
                m["batch_sums"], w))
        _report(part, targets.write_split(model, part, identity, len(r.spans),
                                          lambda r=r: r.teacher, _forward_progress,
                                          *_split_watch(a, mem), student, topk))


def _score_selfgen(a, model, tok, out: Path, n_train: int, n_valid: int,
                   common: dict, mem: dict) -> None:
    """targets without --text: the teacher's own generations under --seed,
    and a valid/ split under seed+1 so the canary is not the training text."""
    seeds_file = Path(a.seeds_file) if a.seeds_file else None
    prompts, names = selfgen.prompts_for(tok, a.seeds, seeds_file, a.seed_framing)
    seeds = ({"seeds_file_sha256": sha256_file(seeds_file), "seeds_n": len(names)}
             if seeds_file else {"seeds": names})
    splits = [(out, n_train, a.seed)]
    if n_valid:
        splits.append((out / targets.VALID, n_valid, a.seed + 1 if a.seed >= 0 else -1))
    for d, n_rows, gen_seed in splits:
        source = {**common, "source": targets.SELFGEN, **seeds,
                  "seed_framing": a.seed_framing, "temp": a.temp,
                  "max_tokens_per_seed": a.max_per_seed, "gen_batch_size": a.gen_batch_size,
                  "gen_seed": gen_seed if gen_seed >= 0 else "unseeded"}
        identity = targets.split_identity(source, targets.VALID if d != out else "train",
                                          a.seq_len, a.top_k, a.batch_size)

        def rows(n_rows=n_rows, gen_seed=gen_seed, d=d, identity=identity) -> np.ndarray:
            text = d / selfgen.SELFGEN_TEXT
            _log(f"self-generating {n_rows} x {a.seq_len} from the teacher, "
                 f"{a.gen_batch_size} at a time -> {text}")
            d.mkdir(parents=True, exist_ok=True)
            selfgen.check_answer_record(text, identity)
            selfgen.selfgen_text(model, tok, prompts, text, n_rows * a.seq_len, gen_seed,
                                 a.temp, a.max_per_seed, a.gen_batch_size, _log)
            return selfgen.text_rows(text, a.seq_len, False, n_rows)[0]
        _report(d, targets.write_split(model, d, identity, n_rows, rows,
                                       _forward_progress, *_split_watch(a, mem)))


def _report(d: Path, meta: dict | None) -> None:
    if meta is None:
        _log(f"{d}: already written with these settings (resumed)")
        return
    _log(f"captured_mass {meta['captured_mass']:.4f} (>0.99: the truncated KL is "
         f"tight; else raise --top-k), distinct-3 {meta['diversity']['distinct_3']}")


# ================================================================== train
def _train_config(a) -> distill_train.TrainConfig:
    """The run's TrainConfig from `fit distill train`'s flags."""
    groups = vq_train.parse_groups(a.train)
    rank = (a.lora_rank or DEFAULT_LORA_RANK) if groups & vq_train.LORA_GROUPS else 0
    staged = vq_train.Group.STAGE_ALPHA in groups
    return distill_train.TrainConfig(
        groups=groups, steps=a.steps, lr=a.lr, affine_lr=a.affine_lr,
        lora_rank=rank, lora_alpha=(a.lora_alpha or 2.0 * rank) if rank else 0.0,
        lora_lr=(DEFAULT_LORA_LR if a.lora_lr is None else a.lora_lr) if rank else 0.0,
        lora_rank_experts=(a.lora_rank_experts or 0) if rank else 0,
        codebook_lr=a.codebook_lr, attn_lr=a.attn_lr,
        batch_size=a.batch_size, temperature=a.temp, loss=a.loss, seed=a.seed,
        loss_chunk=a.loss_chunk, attn_chunk=a.attn_chunk, scan_chunk=a.scan_chunk,
        mlp_chunk=a.mlp_chunk,
        anchor=a.anchor, ckpt_every=a.ckpt_every, eval_every=a.eval_every,
        canary_rows=a.canary_rows,
        canary_stop=not a.no_canary_stop, grad_checkpoint=not a.no_grad_checkpoint,
        snapshot_every=a.snapshot_every, prefix=a.prefix, stream=a.stream or "",
        cpu_stream_load=a.cpu_stream_load, device=a.device, latent_init=a.latent_init,
        latent_teacher=a.latent_teacher or "", commit=a.commit,
        reassign_every=a.reassign_every, latent_lr=a.latent_lr, page_dir=a.page_dir or "",
        latent_dtype=a.latent_dtype, latent_opt=a.latent_opt,
        latent_rounding=a.latent_rounding, latent_layers=a.latent_layers or "",
        no_save=a.no_save, micro_rows=a.micro_rows if a.pipeline_cut else 0,
        lr_schedule=a.lr_schedule, warmup_steps=a.warmup_steps, lr_min_frac=a.lr_min_frac,
        stage_alpha=a.stage_alpha, stage_dropout=a.stage_dropout,
        stage_alpha_lr=(DEFAULT_STAGE_ALPHA_LR if a.stage_alpha_lr is None
                        else a.stage_alpha_lr) if staged else 0.0)


def cmd_train(a) -> int:
    """One distillation run (distill_train.train) into --out, resumed by
    re-running the same command: the run record is checked or written, the
    trainable tensors proven exportable, the graph's parity with the runtime
    gated, then the loop runs."""
    cfg = _train_config(a)
    latent = vq_train.Group.VQ_LATENT in cfg.groups
    deferred = latent and cfg.stream == "disk"
    _refuse_train(cfg, a)
    _refuse_no_save(cfg, a.parity_tokens)
    run, artifact, cache = Path(a.out), Path(a.artifact), Path(a.targets)
    if targets.unvalidated(cache) and not a.allow_unvalidated_targets:
        raise SystemExit(f"FAIL: {cache} was scored by a streamed scorer that has not "
                         "passed rule 5 (its source is stamped unvalidated): never a "
                         "training target. Pass --allow-unvalidated-targets to train on it "
                         "anyway (stamped into run.json)")
    config.require_storage(run.parent)
    if cfg.page_dir:
        config.require_storage(cfg.page_dir)
    from vqlab.core.artifacts.artifact import Artifact
    from vqlab.family.model_loader import load_artifact, vocab_size
    tg = targets.open_targets(cache, prefix=cfg.prefix, strict=True)
    seen = distill_seen.skip_seen(a.skip_seen_from, cache, tg, _log) if a.skip_seen_from else None
    subset = seen.subset if seen else None
    sched = distill_train.schedule(tg, cfg.batch_size, subset)
    for w in distill_train.schedule_warnings(sched) if sched else []:
        _log(f"WARNING: {w}")
    # a bucketed valid split is ONE canary, pooled over its buckets
    canaries = [targets.open_targets(c, cfg.canary_rows, cfg.prefix)
                for c in [*targets.valid_split(cache), *map(Path, a.canary_cache)]
                ] if cfg.eval_every else []
    art = Artifact.open(artifact)
    sizes, largest = (_latent_sizes(art, vq_train.parse_layers(cfg.latent_layers))
                      if latent else (distill_train.RunSizes(0, 0, 0, 0), 0))
    trained = _trained_sizes(art, cfg)
    if a.pipeline_cut:
        return _train_pipelined(a, cfg, art, tg, sched, canaries, trained, seen)
    mem = _train_guard(a, cfg, art, tg, sched, canaries,
                       distill_train.State.read(run) if run.exists() else None,
                       largest if cfg.stream == "disk" else sizes.latent_weights, trained)
    # disk mode reads a layer when it runs; nothing is read up front
    model, _ = load_artifact(artifact, lazy=cfg.stream == "disk")
    latent_start = _init_latents(model, cfg, cache, deferred) if latent else None
    if cfg.lora_rank:
        _add_lora(model, cfg, art, trained.held(cfg.stream)[0])
    _init_stage_alphas(model, cfg, artifact)
    vq_train.unfreeze(model, cfg.groups)
    flat = distill_train.flat_trainable(model)
    writes = _write_guard(cfg, dataclasses.replace(sizes, params=4 * sum(
        v.size for k, v in flat.items() if not distill_train.is_latent(k))), a)
    dtypes = {k: v.dtype for k, v in flat.items()}
    start, init_rec = (distill_export.start_from(a.init_from, artifact, cfg, flat)
                       if a.init_from else (None, None))
    rec = distill_train.run_record(artifact, cache, [Path(c) for c in a.canary_cache],
                                   cfg, dtypes, len(vq_train.decoder_stack(model).layers),
                                   init_rec, sched.as_json() if sched else None,
                                   seen.record if seen else None)
    if not distill_train.check_run_record(run, rec):
        distill_train.check_exportable(artifact, flat, rec["trainable"])
        heads = [targets.Targets.load(c, rows=1, prefix=cfg.prefix)
                 for c in targets.cache_dirs(cache)]
        if max(h.max_index() for h in heads) >= vocab_size(model):
            raise DistillError("the targets index tokens beyond the student's "
                               "vocabulary (a different tokenizer?)")
        rec["parity"] = distill_train.parity_gate(model, heads[0].tokens, a.parity_tokens,
                                                  a.parity_tol, heads[0].meta["top_k"], _log,
                                                  cfg, routed=distill_train.experts_per_token(
                                                      art.config))
        run.mkdir(parents=True, exist_ok=True)
        write_json_atomic(run / distill_train.RUN_JSON, rec)
    if cfg.no_save and not cfg.steps:
        _log(f"parity only (--steps 0 --no-save): recorded in {run / distill_train.RUN_JSON}")
        return 0
    _log(f"{len(tg)} target rows x {tg.seq_len}"
         + (f" (buckets {sched.sizes}, rows per step {sched.rows})" if sched else "")
         + f", {len(canaries)} canary caches; teacher {tg.meta.get('teacher')}")
    build = (stream_train.streamed(model, cfg, run, artifact, latent_start)
             if cfg.stream else None)
    _run_loop(model, tg, run, cfg, canaries, build,
              memory.step_watchdog("training", a.force_memory, mem, _log), mem, writes, start,
              subset=subset)
    return 0


def _run_loop(model, tg, run: Path, cfg: distill_train.TrainConfig, canaries: list, build,
              watchdog: Callable[[], None], mem: dict, writes: dict, start,
              owns: Callable[[str], bool] | None = None, subset: list | None = None) -> None:
    """distill_train.train under the guard's MLX limit: an allocation it
    refuses is a memory pause (exit 75), and the run resumes from its last
    checkpoint."""
    try:
        distill_train.train(model, tg, run, cfg, canaries, _log, build, watchdog, mem, writes,
                            start, owns=owns, subset=subset)
    except RuntimeError as e:
        if memory.is_allocation_failure(e):
            raise memory.MemoryPressure(f"an allocation failed ({e})") from e
        raise



def _train_guard(a, cfg: distill_train.TrainConfig, art, tg, sched, canaries: list,
                 prior: distill_train.State | None, held: int,
                 trained: distill_train.TrainedSizes) -> dict:
    """memory.guard before the model loads, on the dearest of: every shape
    a training step can take (`step_shapes`: each bucket's rows and length;
    priced from this run's measured peak, else for the dearest shape the
    --price-from run's, else a sibling run's on the same artifact and shape,
    `sibling_peak`, else the seeds; streamed, a measured dearest shape caps
    the rest, `capped_by_dearest`),
    every canary cache's forward at the canary batch (`canary_bytes`,
    beside the training state), so a long canary cannot outgrow the step,
    and the parity gate's forward (`parity_bytes`)."""
    from vqlab.family.model_loader import vocab_size
    vocab = vocab_size(art.config)
    dense = moe_layout(art.config) is None          # its own streamed body slope
    latent = int(held * distill_train.latent_bytes_per_weight(cfg.latent_dtype, cfg.latent_opt,
                                                              cfg.stream, cfg.mlp_chunk > 0))
    state = distill_train.trained_bytes(*trained.held(cfg.stream))
    shapes = distill_train.step_shapes(tg, sched, cfg.batch_size)
    dearest = distill_train.dearest_shape(shapes)     # the shape a run measures its peak at
    measured = {s: _measured_peak(a, cfg, prior, s[0], s[1], s == dearest) for s in shapes}
    est = [distill_train.memory_estimate(
        art.size(), seq * (1 if cfg.stream else rows), cfg.stream, measured[seq, rows], latent,
        distill_train.activation_scale(art.config),
        distill_train.extra_bytes(dataclasses.replace(cfg, batch_size=rows), art.config, seq,
                                  vocab, trained.upcast_width), state, dense)
        for seq, rows in shapes]
    if cfg.stream and measured[dearest]:
        est = distill_train.capped_by_dearest(est, shapes, dearest)
    rows = distill_train.canary_batch(sched, cfg.batch_size)
    est += [distill_train.canary_bytes(art.size(), min(rows, len(t)), t.seq_len, vocab,
                                       art.config, latent + state)
            for c in canaries for t in (c.caches if isinstance(c, targets.Bucketed) else (c,))]
    # the parity forward, before the first step (its tokens as the gate raises them)
    est.append(distill_train.parity_bytes(
        art.size(), distill_train.parity_tokens(
            cfg, a.parity_tokens, tg.seq_len, distill_train.priced_fused_tokens(art.config)),
        vocab,
        distill_train.activation_scale(art.config), dense))
    return memory.guard(max(est), "this training step", a.force_memory, _log)


def _stage_parity_bytes(a, cfg: distill_train.TrainConfig, art, tg, stage) -> int:
    """The parity gate's peak on `stage` (pipeline_train.parity: its layers'
    graph a layer at a time on its weights), priced as the whole gate is
    (`parity_bytes`) over the weights the stage holds, the logits terms on
    every stage (an over-price on all but the last)."""
    from vqlab.core.artifacts.artifact import text_layer_bytes
    from vqlab.family.model_loader import vocab_size
    weights = text_layer_bytes(art.dir)
    held = sum(weights.get(i, 0) for i in range(stage.lo, stage.hi))
    held += weights.get(-1, 0) if stage.first or stage.last else 0
    return distill_train.parity_bytes(
        held, distill_train.parity_tokens(
            cfg, a.parity_tokens, tg.seq_len, distill_train.priced_fused_tokens(art.config)),
        vocab_size(art.config), distill_train.activation_scale(art.config),
        moe_layout(art.config) is None)


def _stage_costs(cfg: distill_train.TrainConfig, art, tg, sched,
                 trained: distill_train.TrainedSizes) -> distill_train.StageCosts:
    """The per-layer, head and boundary bytes of the dearest step shape this
    run can take (`step_shapes`), priced as the in-memory step is
    (distill_train.stage_costs): what choose_cuts splits and each stage's
    guard checks."""
    from vqlab.core.artifacts.artifact import text_layer_bytes
    from vqlab.family.model_loader import vocab_size
    vocab, hidden = vocab_size(art.config), text_config(art.config)["hidden_size"]
    weights = text_layer_bytes(art.dir)
    state = distill_train.trained_bytes(*trained.held(""))
    costs = [distill_train.stage_costs(
        weights, seq * rows, distill_train.activation_scale(art.config),
        distill_train.extra_bytes(dataclasses.replace(cfg, batch_size=rows), art.config,
                                  seq, vocab, trained.upcast_width),
        state, distill_train.pipeline_boundary_bytes(hidden, rows, seq, cfg.micro_rows))
        for seq, rows in distill_train.step_shapes(tg, sched, cfg.batch_size)]
    return max(costs, key=lambda c: sum(c.layers) + c.head + c.boundary)


def _pipeline_cuts(a, run: Path, costs: distill_train.StageCosts, link) -> tuple[int, ...]:
    """--pipeline-cut's cuts: as given, else the recorded ones of the run
    being resumed, else the --price-from run's (its stages measured those
    cuts, `_stage_peak`), else choose_cuts against every rank's free memory
    (gathered, so every rank picks the same cuts)."""
    from vqlab.fit import pipeline_train
    if a.pipeline_cut != "auto":
        return tuple(int(c) for c in a.pipeline_cut.split(","))
    sources = [(run, "resuming at the recorded cuts")]
    if a.price_from:
        sources.append((Path(a.price_from), f"the cuts --price-from {a.price_from} measured"))
    for source, why in sources:
        top = source / distill_train.RUN_JSON
        recorded = read_json(top)["config"].get("pipeline_cuts") if top.exists() else None
        if recorded:
            _log(f"pipeline: {why} {recorded}")
            return tuple(recorded)
    free = [g * GIB - costs.boundary for g in link.gather(memory.usable_bytes() / GIB)]
    try:
        # under --force-memory the split still balances the shares, over budget
        cuts = pipeline_train.choose_cuts(costs.layers, costs.head, free, fit=not a.force_memory)
    except ValueError as e:
        raise memory.TooLargeForMachine(f"no pipeline split fits these machines: {e}") from e
    _log(f"pipeline: auto cuts {cuts} for free memory "
         f"{', '.join(f'{f / GIB:.1f}' for f in free)} GiB")
    return tuple(cuts)


def _stage_records(a, cfg: distill_train.TrainConfig, art, plan: list, rank: int,
                   every: dict, flat: dict, sched, init_rec: dict | None, model,
                   link, skip: dict | None) -> None:
    """A pipelined run's records, checked or written as a run's are: the
    top-level run.json (every trainable; `stages` names the sub-runs; rank 0
    writes it) and this rank's stage's own (its trainables and `stage`),
    which a resume, require_saved and export read per stage; both carry
    `init_rec` (--init-from's source, whole: every rank reads all of it)
    and `skip` (--skip-seen-from's record).
    A new run's parity gate is chained through the stages
    (pipeline_train.parity): every rank takes it when any stage is new, so
    none waits on a peer that skipped it."""
    from vqlab.family.model_loader import vocab_size
    from vqlab.fit import pipeline_train
    run, artifact, cache = Path(a.out), Path(a.artifact), Path(a.targets)
    n_layers, (lo, hi) = plan[0].n_layers, (plan[rank].lo, plan[rank].hi)
    data = sched.as_json() if sched else None
    canary_paths = [Path(c) for c in a.canary_cache]
    top, rec = (distill_train.run_record(artifact, cache, canary_paths, cfg,
                                         {k: v.dtype for k, v in d.items()}, n_layers,
                                         init_rec, data, skip) for d in (every, flat))
    top["stages"] = [pipeline_train.stage_dir(Path(), st).as_posix() for st in plan]
    rec["stage"] = [lo, hi]
    if not distill_train.check_run_record(run, top) and rank == 0:
        run.mkdir(parents=True, exist_ok=True)
        write_json_atomic(run / distill_train.RUN_JSON, top)
    sub = pipeline_train.stage_dir(run, plan[rank])
    new = not distill_train.check_run_record(sub, rec)
    if not link.any(new):
        return
    heads = [targets.Targets.load(c, rows=1, prefix=cfg.prefix)
             for c in targets.cache_dirs(cache)]
    stage = pipeline_train.stage_of(model, cfg, rank)
    gate = distill_train.parity_gate(
        model, heads[0].tokens, a.parity_tokens, a.parity_tol, heads[0].meta["top_k"], _log,
        cfg, functools.partial(pipeline_train.parity, model, stage, rank, link),
        distill_train.experts_per_token(art.config), pipeline_train.agreed_tokens(link))
    if new:
        distill_train.check_exportable(artifact, flat, rec["trainable"])
        if max(h.max_index() for h in heads) >= vocab_size(art.config):
            raise DistillError("the targets index tokens beyond the student's "
                               "vocabulary (a different tokenizer?)")
        rec["parity"] = gate
        sub.mkdir(parents=True, exist_ok=True)
        write_json_atomic(sub / distill_train.RUN_JSON, rec)


def _train_pipelined(a, cfg: distill_train.TrainConfig, art, tg, sched, canaries: list,
                     trained: distill_train.TrainedSizes,
                     seen: distill_seen.SkipSeen | None) -> int:
    """This rank's stage of a pipelined run (pipeline_train.Pipelined),
    started under mlx.launch: the cuts chosen or read back, the stage's
    step priced and guarded before anything loads, the model loaded lazily
    and only this stage's weights read (`hold`), the top-level run record
    (rank 0 writes it; it names the stages) and the stage's own record
    checked or written, then the loop into the stage's sub-run, its memory
    pause agreed with every rank (`coordinated`)."""
    import mlx.core as mx

    from vqlab.family.model_loader import load_artifact
    from vqlab.fit import pipeline_train
    run = Path(a.out)
    group = mx.distributed.init(strict=True)
    link, rank = pipeline_train.MxLink(group), group.rank()
    costs = _stage_costs(cfg, art, tg, sched, trained)
    cfg = dataclasses.replace(cfg, pipeline_cuts=_pipeline_cuts(a, run, costs, link))
    pipeline_train.check_pipelined(cfg)
    n_layers = text_config(art.config)["num_hidden_layers"]
    plan = pipeline_train.stages(cfg.pipeline_cuts, n_layers)
    if len(plan) != group.size():
        raise DistillError(f"--pipeline-cut makes {len(plan)} stages; mlx.launch started "
                           f"{group.size()} ranks")
    sub = pipeline_train.stage_dir(run, plan[rank])
    lo, hi = plan[rank].lo, plan[rank].hi
    peak = _stage_peak(a, cfg, tg, sched, sub, plan[rank])
    need = (distill_train.memory_estimate(0, 0, measured_peak=peak) if peak
            else costs.stage(lo, hi, plan[rank].last))
    # the chained parity forward too, before the first step (as _train_guard)
    need = max(need, _stage_parity_bytes(a, cfg, art, tg, plan[rank]))
    mem = memory.guard(need, f"pipeline stage [{lo},{hi})", a.force_memory, _log)
    model, _ = load_artifact(Path(a.artifact), lazy=True)
    if cfg.lora_rank:
        _add_lora(model, cfg, art, trained.held("")[0])
    _init_stage_alphas(model, cfg, Path(a.artifact))
    vq_train.unfreeze(model, cfg.groups)
    stage = pipeline_train.stage_of(model, cfg, rank)
    _log(f"rank {rank}/{group.size()}: stage [{lo},{hi}) read "
         f"{pipeline_train.hold(model, stage) / GIB:.2f} GiB of weights")
    every = distill_train.flat_trainable(model)          # lazy: names and dtypes only
    flat = {k: v for k, v in every.items() if stage.owns(k)}
    writes = _write_guard(cfg, distill_train.RunSizes(4 * sum(v.size for v in flat.values()),
                                                     0, 0, 0), a)
    # --init-from: the source's params whole (a one-process run's, or a
    # pipelined run's stages unioned by tuned_params), checked against every
    # trainable; `train(owns=)` keeps this stage's in its init, Adam fresh
    start, init_rec = (distill_export.start_from(a.init_from, Path(a.artifact), cfg, every)
                       if a.init_from else (None, None))
    _stage_records(a, cfg, art, plan, rank, every, flat, sched, init_rec, model, link,
                   seen.record if seen else None)
    _log(f"{len(tg)} target rows x {tg.seq_len}, stages "
         f"{[f'{st.lo}-{st.hi}' for st in plan]}, micro-rows {cfg.micro_rows}")
    watch = pipeline_train.coordinated(
        memory.step_watchdog("training", a.force_memory, mem, _log), link)
    _run_loop(model, tg, sub, cfg, canaries, pipeline_train.pipelined(model, cfg, sub, rank, link),
              watch, mem, writes, start, owns=stage.owns, subset=seen.subset if seen else None)
    return 0


def _own_peak(prior: distill_train.State | None) -> int | None:
    """The step peak a run (or stage sub-run) `prior` measured itself, or None."""
    if prior and prior.memory.get("step_peak_bytes"):
        return int(prior.memory["step_peak_bytes"])
    return None


def _named_peak(a, source: Path, cfg: distill_train.TrainConfig, shape: tuple[int, int],
                where: str) -> int:
    """The --price-from run `source`'s measured peak at step `shape`
    (`named_peak`: refused unless it measured exactly this step), logged with
    its run and commit; `where` prefixes the log line ("" or a stage's
    "stage [lo,hi) ")."""
    named = distill_train.named_peak(source, Path(a.artifact), cfg, shape)
    _log(f"memory: {where}priced from --price-from {named.run} (commit {named.commit}), "
         f"measured {named.peak / GIB:.2f} GiB x {distill_train.MEASURED_MARGIN} "
         f"({shape[0]} tokens x {shape[1]} rows)")
    return named.peak


def _stage_peak(a, cfg: distill_train.TrainConfig, tg, sched, sub: Path, stage) -> int | None:
    """The measured step peak a pipeline stage's guard prices with: its own
    sub-run's (a resume), else the --price-from run's same stage (a
    pipelined run at these cuts, at the dearest step shape), else None (the
    apportioned seeds, `_stage_costs`)."""
    from vqlab.fit import pipeline_train
    own = _own_peak(distill_train.State.read(sub) if sub.exists() else None)
    if own is not None or not a.price_from:
        return own
    shape = distill_train.dearest_shape(distill_train.step_shapes(tg, sched, cfg.batch_size))
    return _named_peak(a, pipeline_train.stage_dir(Path(a.price_from), stage), cfg, shape,
                       f"stage [{stage.lo},{stage.hi}) ")


def _measured_peak(a, cfg: distill_train.TrainConfig, prior: distill_train.State | None,
                   seq: int, rows: int, dearest: bool) -> int | None:
    """The measured step peak the guard prices a step shape with, logged with
    where it came from: this run's own (a resume), else for the `dearest`
    shape (`dearest_shape`: the longest row's, the one a run records its
    peak at) the --price-from run's (`named_peak`: refused unless it
    measured exactly this step), else a sibling run's on the same artifact and shape
    (`sibling_peak`), else None (the seeds)."""
    margin = distill_train.MEASURED_MARGIN
    own = _own_peak(prior)
    if own is not None:
        _log(f"memory: priced from this run's measured step peak, {own / GIB:.2f} GiB "
             f"x {margin}")
        return own
    if a.price_from and dearest:
        return _named_peak(a, Path(a.price_from), cfg, (seq, rows), "")
    real = config.preflight_real_out(a.out)   # a queue preflight: beside the real --out too
    sib = distill_train.sibling_peak(Path(a.out), Path(a.artifact), cfg, (seq, rows),
                                     (real,) if real else ())
    if sib is None:
        return None
    _log(f"memory: priced from sibling run {sib.run}, measured {sib.peak / GIB:.2f} GiB "
         f"x {margin} ({seq} tokens x {rows} rows)")
    return sib.peak


def _refuse_train(cfg: distill_train.TrainConfig, a) -> None:
    """The flag combinations a run refuses, before anything loads."""
    latent = vq_train.Group.VQ_LATENT in cfg.groups
    chunk = (0, "a chunk of positions, or 0 for whole rows")
    for flag, n, (low, want) in (
            ("--loss-chunk", cfg.loss_chunk, chunk), ("--attn-chunk", cfg.attn_chunk, chunk),
            ("--scan-chunk", cfg.scan_chunk, chunk), ("--mlp-chunk", cfg.mlp_chunk, chunk),
            ("--ckpt-every", cfg.ckpt_every,
             (1, "a step count of 1 or more (the last step always checkpoints)"))):
        if n < low:
            raise DistillError(f"{flag} {n}: give {want}")
    if cfg.loss == distill_train.Loss.REST and cfg.temperature != 1.0:
        raise DistillError("--loss rest is a temperature-1 KL (the teacher's rest of the "
                           "vocabulary cannot be tempered from its top-k); give --temp 1")
    if latent and cfg.stream == "disk" and a.parity_tokens > 0:
        raise DistillError("--stream disk with vq-latent pages the latents a layer at a "
                           "time, so the whole-model parity forward cannot run; give "
                           "--parity-tokens 0")
    if latent and cfg.groups & vq_train.PROBE_GROUPS:
        raise DistillError("vq-latent exports codes, a probe group exports plain "
                           "weights; train them in separate runs")
    if cfg.stream and cfg.groups & vq_train.PROBE_GROUPS:
        raise DistillError("a probe group's parameters (vq-offsets, "
                           "codebooks-per-expert) are no artifact tensors, so a "
                           "streamed run has no page to keep them in; train them "
                           "in memory")
    if a.canary_cache and not cfg.eval_every:
        raise DistillError("--canary-cache needs --eval-every N (the canary is off by "
                           "default)")
    if not latent and (cfg.latent_layers or cfg.latent_dtype != "fp32"
                       or cfg.latent_opt != "adam"):
        raise DistillError("--latent-dtype / --latent-opt / --latent-layers set a "
                           "vq-latent run; --train has no vq-latent")
    if cfg.page_dir and cfg.stream != "disk":
        raise DistillError("--page-dir is where --stream disk keeps its pages")
    if not cfg.lora_rank and any(v is not None for v in (a.lora_rank, a.lora_alpha,
                                                         a.lora_lr, a.lora_rank_experts)):
        raise DistillError("--lora-rank / --lora-alpha / --lora-lr / --lora-rank-experts set "
                           "a LoRA run; --train has no lora-* group")
    if cfg.lora_rank_experts and vq_train.Group.LORA_EXPERTS not in cfg.groups:
        raise DistillError("--lora-rank-experts sets lora-experts' rank; --train has no "
                           "lora-experts")
    if cfg.lora_rank and (latent or cfg.groups & vq_train.PROBE_GROUPS):
        raise DistillError("a LoRA run exports merged weights, vq-latent codes and a probe "
                           "materialized ones; train them in separate runs")
    _refuse_stage_alpha(cfg, a.stage_alpha_lr)


def _refuse_stage_alpha(cfg: distill_train.TrainConfig, lr: float | None = None) -> None:
    """stage-alpha beside a group that exports another form, or its
    granularity or its lr (`lr`, --stage-alpha-lr as given) without it."""
    staged = vq_train.Group.STAGE_ALPHA in cfg.groups
    other = cfg.groups & (vq_train.PROBE_GROUPS | {vq_train.Group.VQ_LATENT})
    if staged and (other or cfg.lora_rank):
        raise DistillError("stage-alpha exports a staged artifact's own stage tensors; "
                           "vq-latent, LoRA and probe groups export other forms: train "
                           "them in separate runs")
    if cfg.stage_alpha != "scalar" and not staged:
        raise DistillError("--stage-alpha sets stage-alpha's granularity; --train has no "
                           "stage-alpha")
    if lr is not None and not staged:
        raise DistillError("--stage-alpha-lr sets stage-alpha's lr; --train has no stage-alpha")


def _init_stage_alphas(model, cfg: distill_train.TrainConfig, artifact: Path) -> None:
    """stage-alpha's factors on every staged module (vq_train.init_stage_alphas,
    at cfg.stage_alpha); --stage-dropout refused on a model with no stages; a
    staged `artifact` whose model.py does not end with the current
    vq_stage.py refused (an older one lacks what training calls)."""
    from vqlab.core.artifacts import staged_bundle
    if read_json(artifact / "config.json").get("vq_stages") and not staged_bundle.split(
            (artifact / "model.py").read_text())[1]:
        raise DistillError(f"{artifact}/model.py is not bundled with the current "
                           "runtime/vq_stage.py; rebundle it (vqlab bundle moe) and train "
                           "on it")
    if vq_train.Group.STAGE_ALPHA in cfg.groups:
        n = vq_train.init_stage_alphas(model, cfg.stage_alpha)
        _log(f"stage-alpha: {cfg.stage_alpha} factors on {n} staged modules")
    if cfg.stage_dropout and not vq_train.staged_modules(model):
        raise DistillError("--stage-dropout drops refinement stages; this model has none "
                           "(config vq_stages)")


def _refuse_no_save(cfg: distill_train.TrainConfig, parity_tokens: int) -> None:
    """What a --no-save measurement cannot run."""
    if not cfg.no_save:
        return
    if cfg.stream == "disk":
        raise DistillError("--stream disk keeps its training state in pages written every "
                           "step, so it cannot run --no-save; measure --stream resident")
    if cfg.snapshot_every:
        raise DistillError("--snapshot-every keeps params, --no-save keeps none; give one")
    if not cfg.steps and parity_tokens <= 0:
        raise DistillError("--steps 0 --no-save runs the parity gate alone; give "
                           "--parity-tokens N > 0")


def _add_lora(model, cfg: distill_train.TrainConfig, art, held: int) -> None:
    """The run's adapters on `model` (vq_train.add_lora), refused when an
    adapted linear is not stored under the model's own path (a loader
    rename): export could not merge it. `held`: the adapter params priced."""
    wrapped = vq_train.add_lora(model, cfg.groups, cfg.lora_rank, cfg.lora_alpha, cfg.seed,
                                cfg.lora_rank_experts)
    unstored = [m for m in wrapped if m not in art.modules]
    if unstored:
        raise DistillError(f"{len(unstored)} adapted linears are not stored under the "
                           f"model's paths (e.g. {unstored[0]}; the loader renames them), "
                           f"so export could not merge them; train on an artifact in the "
                           f"runtime's layout")
    _log(f"LoRA: {len(wrapped)} linears, rank {cfg.lora_rank}, alpha {cfg.lora_alpha:g} "
         f"({held / 1e6:,.1f}M adapter params held)")


def _init_latents(model, cfg, cache: Path, deferred: bool) -> Callable | None:
    """vq-latent's latents on `model` (vq_train.init_latents; `deferred`: left
    empty for the disk pager), their lr checked against their magnitude
    (distill_train.check_latent_lr) -> the pager's latent source when
    deferred."""
    teacher = cfg.latent_teacher or targets.read_meta(cache).get("teacher")
    how = vq_train.LatentInit(cfg.latent_init)
    teacher = Path(teacher) if teacher else None
    dtype = vq_train.LATENT_DTYPES[cfg.latent_dtype]
    n = vq_train.init_latents(model, how, teacher, cfg.commit, defer=deferred, dtype=dtype,
                              layers=vq_train.parse_layers(cfg.latent_layers))
    _log(f"vq-latent: {n} {cfg.latent_dtype} latents"
         + (f" (layers {cfg.latent_layers})" if cfg.latent_layers else "")
         + f" from the {cfg.latent_init}"
         + (f" ({teacher})" if cfg.latent_init == "teacher" else "")
         + f", commit {cfg.commit:g}, {cfg.latent_opt}"
         + (f" ({cfg.latent_rounding} rounding)" if cfg.latent_dtype == "bf16" else "")
         + f", re-assigned every {cfg.reassign_every} steps"
         + (", paged a layer at a time" if deferred else ""))
    source = vq_train.latent_source(model, how, teacher, dtype) if deferred else None
    if deferred:
        # one module's latent stands in: the rest are never held at once
        first = next(name for name, _ in vq_train.latent_modules(model))
        sample = {first: source(first)}
    else:
        sample = vq_train.latent_params(model)
    distill_train.check_latent_lr(cfg, distill_train.latent_median(sample), _log)
    return source


def _latent_sizes(art, layers: frozenset[int] | None) -> tuple[distill_train.RunSizes, int]:
    """The vq-latent sizes of `art` from its config and shard headers
    (before anything loads): every VQ linear's weights (dense out x in, a
    switch module's experts x out x in; with `layers`, only that band's),
    their codes' bytes as the shards store them (Artifact.stored_bytes:
    packed at pack_bits, else the codes' own dtype; what a kept file
    writes) and their subvector count (params 0: the caller's) -> (those,
    the largest decoder layer's weights, what disk streaming holds at once)."""
    from vqlab.core.artifacts.artifact import layer_of
    by_layer: dict = {}
    code_count = 0
    coded = []
    for name, e in art.vq_entries.items():
        li = layer_of(name)
        if layers is not None and li not in layers:
            continue
        w = e.get("experts", 1) * e["out"] * e["in"]
        by_layer[li] = by_layer.get(li, 0) + w
        code_count += w // e["dim"]
        coded.append(f"{name}.codes")
    sizes = distill_train.RunSizes(0, sum(by_layer.values()), art.stored_bytes(coded),
                                   code_count)
    return sizes, max(by_layer.values(), default=0)


def _trained_sizes(art, cfg: distill_train.TrainConfig) -> distill_train.TrainedSizes:
    """The LoRA adapter parameters and full-linear weights run `cfg` trains
    on `art`, from its config and shard headers before anything loads
    (vq_train.linear_group names the modules, Artifact.linear sizes
    them; LoRA: r x (in + out) per linear and expert; the adapters' fp32
    input upcasts by in, x top-k for the routed experts) -> TrainedSizes,
    per layer for disk streaming. Text modules only (an MTP head
    or a tower is never adapted). A selected LoRA group no stored linear
    matches is refused here: the artifact keeps that block under another
    layout than the model's (a fused HF expert stack, `mlp.experts.
    gate_up_proj`), so its adapters could be trained but never merged."""
    from vqlab.core.artifacts.artifact import layer_of, tensor_class
    top_k = text_config(art.config).get("num_experts_per_tok", 1)
    lora: dict[int, int] = {}
    full: dict[int, int] = {}
    width: dict[int, int] = {}
    seen = set()
    for m in art.modules:
        group = vq_train.linear_group(m)
        lin = art.linear(m) if group and tensor_class(m) == "text" else None
        if lin is None:
            continue
        experts, out_d, in_d = lin.shape
        if group in cfg.groups:
            seen.add(group)
            width[layer_of(m)] = width.get(layer_of(m), 0) + in_d * (top_k if experts else 1)
            lora[layer_of(m)] = lora.get(layer_of(m), 0) \
                + max(experts, 1) * vq_train.group_rank(group, cfg.lora_rank,
                                                        cfg.lora_rank_experts) * (in_d + out_d)
        if vq_train.Group.FULL_LINEAR in cfg.groups and lin.kind == "plain" and not experts:
            full[layer_of(m)] = full.get(layer_of(m), 0) + out_d * in_d
    missing = sorted(g.value for g in cfg.groups & vq_train.LORA_GROUPS - seen)
    if missing:
        raise DistillError(f"{', '.join(missing)}: no linear this artifact stores under the "
                           f"model's own paths (a fused expert stack?); its adapters could "
                           f"not be merged. Train on an artifact in the runtime's layout")
    return distill_train.TrainedSizes(sum(lora.values()), max(lora.values(), default=0),
                                      sum(full.values()), max(full.values(), default=0),
                                      max(width.values(), default=0))


def _write_guard(cfg: distill_train.TrainConfig, sizes: distill_train.RunSizes, a) -> dict:
    """distill_train.check_writes on this run's estimate, logged -> its record."""
    rec = distill_train.check_writes(distill_train.write_estimate(cfg, sizes),
                                     a.max_write_gb, a.allow_heavy_writes)
    over = rec["total_bytes"] > a.max_write_gb * 1e9
    _log(f"writes: ~{rec['total_bytes'] / 1e9:,.1f} GB over the run (budget "
         f"{a.max_write_gb:g} GB{', OVERRIDDEN by --allow-heavy-writes' if over else ''}), "
         f"up to {rec['per_step_bytes'] / 1e9:,.2f} GB in one step")
    return rec


def cmd_targets_merge(a) -> int:
    """targets.merge_split: a separately built bucketed split (new
    conversations, any buckets) joins --into, moved inside it, no tensor
    rewritten; `train --targets` on --into then trains on both."""
    into, add = Path(a.into), Path(a.add)
    dest = targets.merge_split(into, add, a.name or add.name)
    m = read_json(into / targets.BUCKETS)
    _log(f"{add} -> {dest}; {into} rows per bucket {m['rows']}, "
         f"{len(m['sources'])} sources")
    if not targets.valid_split(dest):
        _log(f"{dest} has no {targets.VALID}/: {into}'s held-out split is as it was and "
             f"holds none of the added conversations")
    return 0


# ================================================================= export
def cmd_export(a) -> int:
    """distill_export.export: the run's tuned params into a NEW artifact,
    priced and refused over --max-write-gb first (the write guard every
    export takes), once the run and base pass export's own checks."""
    def guard() -> None:
        rec = distill_export.check_export_writes(
            Path(a.run), 1, a.max_write_gb, a.allow_heavy_writes,
            advice="Score the snapshot in place (vqlab score kl-snapshots)")
        over = rec["total_bytes"] > a.max_write_gb * 1e9
        _log(f"writes: ~{rec['total_bytes'] / 1e9:,.1f} GB (budget {a.max_write_gb:g} GB"
             f"{', OVERRIDDEN by --allow-heavy-writes' if over else ''})")
    distill_export.export(Path(a.run), Path(a.out), a.step, parser(), a, _log, a.init, guard)
    return 0


def cmd_eval(a) -> int:
    """distill_eval: the run's steps scored on held-out targets with its
    base loaded once, one table row per step and a JSON record."""
    from vqlab.family.model_loader import load_artifact
    run = Path(a.run)
    distill_train.require_saved(run)
    rec = read_json(run / distill_train.RUN_JSON)
    artifact = Path(a.artifact or rec["artifact"])
    stream = a.stream or ("disk" if rec["config"].get("stream") == "disk" else "resident")
    caches = [Path(c) for c in a.cache] or distill_eval.default_caches(rec)
    prefix = rec["config"].get("prefix", 0)
    rows = a.rows or rec["config"].get("canary_rows", distill_train.TrainConfig.canary_rows)
    batch = a.batch_size or distill_train.canary_batch(rec.get("data"),
                                                      rec["config"].get("batch_size", 1))
    steps = distill_eval.eval_steps(run, a.steps)
    canaries = distill_eval.open_canaries(caches, rows, prefix)
    distill_export.check_tuned(artifact, run)        # refuse before the load
    model, _ = load_artifact(artifact, lazy=stream == "disk")
    _, dtypes = distill_export.prepare_tuned(model, artifact, run)
    cfg = distill_eval.eval_config(rec)
    strategy, base = distill_eval.snapshot_strategy(model, artifact, cfg, dtypes, stream)
    canary = distill_train.Canaries(tuple(canaries), strategy, batch)
    _log(f"{run}: steps {','.join(map(str, steps))} on {len(caches)} cache(s), "
         f"{rows} rows, batch {batch}, {stream}")
    with strategy.graph():
        scored = distill_eval.score_steps(
            strategy, canary, distill_eval.snapshot_loader(run, dtypes, base), steps)
    out = Path(a.out) if a.out else run / distill_eval.EVAL_JSON
    write_json_atomic(out, distill_eval.record(
        scored, rec, run, caches, {"artifact": str(artifact.resolve()), "rows": rows,
                                   "batch_size": batch, "stream": stream, "prefix": prefix}))
    print(distill_eval.format_table(scored, [c.name for c in caches]))
    _log(f"-> {out}")
    return 0


def _eval_args(e: argparse.ArgumentParser) -> None:
    """`fit distill eval`'s flags."""
    e.add_argument("--run", required=True, help="run dir from `train` (its run.json)")
    e.add_argument("--steps", default=None,
                   help="comma-separated steps (each a snapshot or retained checkpoint); "
                        "default 0 and every kept snapshot. 0 is the base, unadapted")
    e.add_argument("--rows", type=int, default=None,
                   help="held-out rows per cache (default: the run's --canary-rows)")
    e.add_argument("--cache", action="append", default=[],
                   help="a held-out targets cache or bucketed split (repeatable; default: "
                        "the run's targets' valid/ split)")
    e.add_argument("--artifact", default=None,
                   help="the base (default: the run's; a pin of it is accepted by bytes)")
    e.add_argument("--stream", choices=["resident", "disk"], default=None,
                   help="disk pages one layer at a time from the base's shards (a base "
                        "larger than RAM); default: disk for a disk-mode run, else resident")
    e.add_argument("--batch-size", type=int, default=None,
                   help="rows per canary forward (default: the run's canary batch)")
    e.add_argument("--out", default=None,
                   help=f"JSON record (default: <run>/{distill_eval.EVAL_JSON})")
    e.add_argument("--device", choices=["gpu", "cpu"], default="gpu")


# =================================================================== main
# generate's temperature unless told: a sampled writer (calibration text, not a score)
GENERATE_TEMP = 0.7


def _generate_args(g: argparse.ArgumentParser) -> None:
    """`fit distill generate`'s flags."""
    g.add_argument("--model", required=True, help="the writer: any servable build")
    g.add_argument("--prompts", required=True,
                   help="JSONL of {id, messages, category?, holdout?}")
    g.add_argument("--out", required=True,
                   help="JSONL of answered token lists (resumes)")
    g.add_argument("--max-tokens", type=int, default=1024, help="answer length cap")
    g.add_argument("--continue-capped", metavar="ANSWERS.jsonl",
                   help="continue this answer file's answers that hit their cap (stop "
                        "'length') from their own ids until EOS or a whole answer of "
                        "--max-tokens; its finished answers are copied as they are. The "
                        "file must be finished (no run still writing it): --out records its "
                        "sha256 and a resume against a changed file is refused. --prompts "
                        "must be the prompt file it answers")
    g.add_argument("--tuned", default=None, metavar="RUN[:STEP]",
                   help="generate with a fit distill run's params (STEP: a snapshot or "
                        "retained checkpoint; default its final) applied in place to "
                        "--model, the base the run trained on; no export is written. "
                        "--out's record names it: a resume under another --tuned is refused")
    g.add_argument("--batch-size", type=int, default=32,
                   help="the most sequences decoded at once (refilled as each finishes)")
    g.add_argument("--kv-budget", type=float, default=None, metavar="GIB",
                   help="GiB the KV caches and recurrent state may take, a recycle's "
                        "copy included: a prompt starts only when every live sequence at "
                        "its prompt + --max-tokens still fits (default: what memory "
                        "available now leaves beside the weights)")
    g.add_argument("--kv-reserve-tokens", type=int, default=None, metavar="N",
                   help="price each live answer at its current length + N tokens (never "
                        "past its cap) instead of at the whole cap, the live caches checked "
                        "against the budget every step; size N from the answers' lengths "
                        "(e.g. their p90). Default: the whole cap")
    g.add_argument("--isolate-tokens", type=int, default=None, metavar="N",
                   help="at a recycle, set apart live answers longer than N tokens (prompt "
                        "included) so the rest stop attending over their padding; they "
                        "run as their own batch at the end, their held caches priced")
    selfgen.add_sampling_args(g, GENERATE_TEMP)
    g.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    g.add_argument("--force-memory", action="store_true",
                   help="skip the memory preflight, limit and watchdog (recorded in the "
                        "answer file's record)")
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
    t.add_argument("--seq-len", type=int, default=None,
                   help=f"row length (default {DEFAULT_SEQ_LEN}); not with --buckets")
    t.add_argument("--top-k", type=int, default=1024,
                   help="raise until captured_mass > 0.99")
    t.add_argument("--batch-size", type=int, default=1,
                   help="rows per teacher forward (the scoring pass's memory grows with it)")
    t.add_argument("--gen-batch-size", type=int, default=16,
                   help="sequences per self-generation batch (decode is bandwidth-bound, "
                        "so this mostly costs KV cache, not weights)")
    t.add_argument("--valid-frac", type=float, default=0.05,
                   help="held-out canary split, generated under seed+1 (0: none)")
    seeds = t.add_mutually_exclusive_group()
    seeds.add_argument("--seeds", choices=["builtin", "text"], default="builtin",
                       help="builtin = the 20 one-word seeds + bare BOS + empty chat turn; "
                            "text = the seeds only")
    seeds.add_argument("--seeds-file",
                       help="seeds instead, one per line ('<seed>\\t<weight>' repeats it; "
                            "blank and '#' lines skipped), cycled like the builtin ones")
    t.add_argument("--seed-framing", choices=["raw", "chat"], default="raw",
                   help="raw = each seed is a text prefix; chat = a user turn through the "
                        "chat template, so the teacher answers it")
    t.add_argument("--temp", type=float, default=selfgen.TEMP)
    t.add_argument("--max-per-seed", type=int, default=selfgen.MAX_PER_SEED)
    t.add_argument("--seed", type=int, default=1234,
                   help="generation seed; -1 = unseeded")
    t.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    t.add_argument("--dry-run", action="store_true",
                   help="print the plan, load nothing")
    t.add_argument("--force-memory", action="store_true",
                   help="skip the memory preflight, limit and watchdog (recorded in the "
                        "meta)")
    t.add_argument("--text",
                   help="score this `generate` file instead of self-generating "
                        "(training rows from its conversations, valid/ from its "
                        "held-out ones)")
    t.add_argument("--score-chunk", type=int, default=0, metavar="N",
                   help="score each row as a prefill of N-token pieces through the "
                        "teacher's own KV cache (memory: weights + the cache + one "
                        "piece's forward, not the whole row's); 0 = one pass. Part of the "
                        "cache's identity (a rerun into --out at another chunk is refused); "
                        "the same forward in pieces, so targets-merge joins any chunks")
    add_cross_args(t, "; --batch-size is the teacher's rows at the shortest, max(1, "
                      "batch x shortest // size) at the others")


def add_cross_args(t: argparse.ArgumentParser, batching: str = "") -> None:
    """The cross-template flags of `targets --text` (fit/cross_template.py),
    shared with `score stream-score --rows-from`, which writes the same
    caches from streamed teacher passes; `batching` ends --buckets' help
    with how the command batches the teacher per bucket."""
    t.add_argument("--buckets", default=None, metavar="S1,S2,...",
                   help="with --student-template: length-bucketed caches, one per row "
                        "length (replaces --seq-len); each conversation whole in the "
                        "smallest that holds it, longer than the largest dropped and "
                        "counted, never clipped" + batching)
    t.add_argument("--student-template",
                   help="with --text: a student model dir whose chat template the "
                        "cache's rows use (the teacher scores under its own; one "
                        "conversation per row, answer positions only weighted)")
    t.add_argument("--include-capped", action="store_true",
                   help="with --student-template: keep answers that stopped at their cap "
                        "(stop 'length'; skipped and counted by default, since a whole "
                        "conversation per row makes a capped answer an unfinished one; "
                        "without --student-template rows are --seq-len slices of the "
                        "packed text, which truncate answers anyway, and nothing is skipped)")
    t.add_argument("--drop-ids", default=None,
                   help="with --student-template: teacher ids (e.g. 248070-248076) to drop "
                        "from its top-k besides the ones the student's vocabulary lacks "
                        "or spells differently: ids both vocabularies list that the "
                        "student never trained on")


def _train_lr_args(r: argparse.ArgumentParser) -> None:
    """`fit distill train`'s lr and its schedule (distill_train.lr_multiplier)."""
    r.add_argument("--lr", type=float, default=1e-5)
    r.add_argument("--lr-schedule", choices=distill_train.LR_SCHEDULES, default="constant",
                   help="every group's lr after warmup: constant, or a linear / cosine "
                        "decay to --lr-min-frac at this run's last --steps step (a resume "
                        "keeps the curve; a run continued with --init-from starts its own)")
    r.add_argument("--warmup-steps", type=int, default=0,
                   help="linear lr warmup from 0 over the run's first N steps")
    r.add_argument("--lr-min-frac", type=float, default=0.1,
                   help="linear / cosine: the lr multiplier the decay reaches")


def _train_write_args(r: argparse.ArgumentParser) -> None:
    """`fit distill train`'s write guard, its measurement mode and the
    memory guard's named price."""
    r.add_argument("--price-from", metavar="RUN",
                   help="price the step from the peak RUN measured (x the measured margin) "
                        "instead of a sibling's or the seeds: RUN may be under any vqlab "
                        "commit and anywhere, but its artifact bytes, memory settings, step "
                        "shape and mlx versions must equal this run's, else refused")
    r.add_argument("--max-write-gb", type=float, default=distill_train.MAX_WRITE_GB,
                   help="refuse a run estimated to write more than this many GB in "
                        "total (checkpoints, pages, snapshots, final)")
    r.add_argument("--allow-heavy-writes", action="store_true",
                   help="run past --max-write-gb anyway (recorded in state.json)")
    r.add_argument("--no-save", action="store_true",
                   help="a measurement: run the steps, parity and memory guard as usual but "
                        "write only state.json (step_peak_bytes), run.json, loss.jsonl (and a "
                        "vq-latent run's codes.jsonl); no "
                        "checkpoint, snapshot, init, best or final, so nothing resumes, "
                        "exports or scores from it")


def _train_source_args(r: argparse.ArgumentParser) -> None:
    """`fit distill train`'s earlier runs it builds on: their params
    (--init-from) and the rows they drew (--skip-seen-from)."""
    r.add_argument("--allow-unvalidated-targets", action="store_true",
                   help="train on targets an unvalidated streamed scorer wrote (refused "
                        "by default; run.json carries unvalidated_targets: true)")
    r.add_argument("--init-from", metavar="RUN[:STEP]",
                   help="start from another run's trained params (its snapshot at STEP, "
                        "else its final) instead of the base's, on the same --artifact; "
                        "groups it did not train start from the base, Adam starts fresh")
    r.add_argument("--skip-seen-from", metavar="RUN[:STEP][,RUN[:STEP]...]",
                   help="train only on the target rows these earlier runs on the same "
                        "--targets did not draw (in their first STEP steps, default every "
                        "committed step of state.json, past a canary stop's best step "
                        "too: pin :STEP to count fewer), replayed from their run records; "
                        "an epoch is the unseen rows once")


def _train_pipeline_args(r: argparse.ArgumentParser) -> None:
    """`fit distill train`'s pipeline-parallel flags."""
    r.add_argument("--pipeline-cut", metavar="N[,N...]|auto",
                   help="pipeline-parallel: one rank per stage under mlx.launch (`fit "
                        "distill launch` starts it across [boxes]); the first layer of "
                        "every stage after the first, or auto: cut where each stage's "
                        "priced step bytes take the same share of its own machine's "
                        "free memory (a resume keeps the recorded cut)")
    r.add_argument("--micro-rows", type=int, default=1, metavar="N",
                   help="pipelined: rows per microbatch (the GPipe schedule's unit; "
                        "fewer rows, less memory per stage, more sends)")


def _train_stage_args(r: argparse.ArgumentParser) -> None:
    """`fit distill train`'s stage-alpha flags."""
    r.add_argument("--stage-alpha", choices=vq_train.STAGE_ALPHA_MODES, default="scalar",
                   help="stage-alpha's factors: one per (module, stage), refolded into the "
                        "stage codebook on export (scalar), or one per (stage, expert, "
                        "output row), stored as the stage's row alpha (row)")
    r.add_argument("--stage-alpha-lr", type=float,
                   help=f"stage-alpha's own lr (default {DEFAULT_STAGE_ALPHA_LR:g}: a factor "
                        "starts at 1.0 and moves ~lr a step, and --lr's codebook-sized 1e-5 "
                        "would move it about one fp16 ulp (under a bf16 one) in 100 steps; "
                        "0: --lr)")
    r.add_argument("--stage-dropout", type=float, default=0.0,
                   help="each step, per staged module, each refinement stage is off with "
                        "this probability, and every stage above it (seeded by --seed, the "
                        "step and the module), so the factors serve any loaded prefix")


def _train_args(r: argparse.ArgumentParser) -> None:
    """`fit distill train`'s flags."""
    r.add_argument("--artifact", required=True, help="base VQ artifact (never edited)")
    r.add_argument("--targets", required=True, help="cache dir from `targets`")
    r.add_argument("--out", required=True,
                   help="run dir (checkpoints, state); re-running resumes it")
    r.add_argument("--train", default="codebooks,scales",
                   help="trainable groups: codebooks,scales,affine (= affine-attn + "
                        "affine-mlp; never lm_head),affine-experts,norms,vq-latent "
                        "(straight-through code switching, dense and expert VQ); affine-8bit "
                        "lets the affine groups take 8-bit linears; low-rank adapters "
                        "(merged on export): lora-attn,lora-linear-attn,lora-mlp (dense "
                        "MLP),lora-shared (MoE shared expert),lora-experts (routed "
                        "experts); full-linear trains a small dense student's plain "
                        "linears whole; stage-alpha trains a staged artifact's "
                        "refinement-stage factors only (--stage-alpha, --stage-dropout); "
                        "probes that "
                        "export materialized only: vq-offsets, "
                        "codebooks-per-expert; +name adds to the default "
                        "(e.g. +affine-mlp)")
    _train_source_args(r)
    r.add_argument("--steps", type=int, default=200,
                   help="steps to train (0 with --no-save: the parity gate alone, recorded "
                        "in run.json; the memory guard still prices a full training step)")
    _train_lr_args(r)
    r.add_argument("--affine-lr", type=float, default=0.0,
                   help="the affine group's own lr (0: --lr); its scales are sharp "
                        "along Adam's step, so give it ~1e-7 to 3e-7 beside a 1e-5 --lr")
    r.add_argument("--codebook-lr", type=float, default=0.0,
                   help="the codebook groups' own lr (0: --lr); codebook entries are "
                        "O(0.3), so a scales lr can be tiny for them")
    r.add_argument("--attn-lr", type=float, default=0.0,
                   help="the attention scales' own lr (0: --affine-lr, else --lr); they "
                        "carry most of a skeleton's gain and code's swing")
    r.add_argument("--latent-init", choices=[i.value for i in vq_train.LatentInit],
                   default="teacher",
                   help="vq-latent: where each latent weight starts (teacher: the bf16 "
                        "weight the artifact was fit from; recon: scale*codebook[codes])")
    r.add_argument("--latent-teacher",
                   help="vq-latent: the bf16 teacher dir (default: the targets' teacher)")
    r.add_argument("--commit", type=float, default=0.0,
                   help="vq-latent: commitment beta, a pull of each latent toward its "
                        "quantized weight (mean square per module; 0: pure STE)")
    r.add_argument("--latent-lr", type=float, default=0.0,
                   help="vq-latent's own lr (0: --lr); a code flips only once its "
                        "latent crosses a codeword boundary")
    r.add_argument("--latent-dtype", choices=sorted(vq_train.LATENT_DTYPES), default="fp32",
                   help="vq-latent: the latents' storage (bf16 halves them; a teacher "
                        "start is the teacher's bf16 weight exactly)")
    r.add_argument("--latent-opt", choices=distill_train.LATENT_OPTS, default="adam",
                   help="vq-latent's optimizer: adam (two moments per latent weight), or "
                        "stateless sgd / sign at --latent-lr (each wants its own lr)")
    r.add_argument("--latent-rounding", choices=distill_train.LATENT_ROUNDINGS,
                   default="stochastic",
                   help="vq-latent: how an update lands in a bf16 latent")
    r.add_argument("--latent-layers",
                   help="vq-latent: only these decoder layers (a-b inclusive, or 0-3,7) get "
                        "latents; the rest keep their codes frozen")
    r.add_argument("--lora-rank", type=int,
                   help=f"the LoRA groups' rank (default {DEFAULT_LORA_RANK})")
    r.add_argument("--lora-rank-experts", type=int,
                   help="lora-experts' own rank (default --lora-rank): an expert stack "
                        "holds one adapter per expert")
    r.add_argument("--lora-alpha", type=float,
                   help="the LoRA update's alpha, scale alpha / --lora-rank for every "
                        "adapter (default 2 x --lora-rank)")
    r.add_argument("--lora-lr", type=float,
                   help=f"the LoRA adapters' own lr (default {DEFAULT_LORA_LR:g}; 0: --lr)")
    r.add_argument("--reassign-every", type=int, default=1,
                   help="vq-latent: re-choose the codes from the latents every N steps")
    r.add_argument("--batch-size", type=int, default=1)
    r.add_argument("--attn-chunk", type=int, default=0, metavar="N",
                   help="run full attention over query chunks of N rows (e.g. 2048), "
                        "each recomputed in backward: one chunk's scores alive, not the "
                        "row's T x T; equal to the whole row up to summation order. Each "
                        "chunk attends over every key under an explicit mask (no causal "
                        "block skip), so the scores cost ~2x the FLOPs of the whole "
                        "row's, and it saved no memory on the 35B resident (41.37 vs 41.31 "
                        "GiB at 8192): an exact opt-in, priced at no saving (0: whole "
                        "rows)")
    r.add_argument("--mlp-chunk", type=int, default=0, metavar="N",
                   help="run each layer's MLP / MoE block over position chunks of N, each "
                        "recomputed in backward: one chunk's routed activations alive; "
                        "equal to the whole row on the CPU, NOT on the GPU, likely as the MLP's "
                        "matmuls pick their kernel by row count (the 35B's step-1 loss "
                        "+2.3e-3 relative at 4096 in 1024s): an instrument change "
                        "(0: whole rows)")
    r.add_argument("--scan-chunk", type=int, default=0, metavar="N",
                   help="run linear attention's scan over segments of N positions (whole "
                        "recurrence chunks), each recomputed in backward: the state at each "
                        "boundary kept, one segment's intermediates alive; forward bit-equal "
                        "to the whole scan, gradients up to summation order (0: whole rows)")
    r.add_argument("--loss-chunk", type=int, default=0, metavar="N",
                   help="take the head and loss over chunks of N positions (e.g. 2048) "
                        "when a row is longer: one chunk's logits alive, not the row's; "
                        "equal to the whole row up to summation order (0: whole rows)")
    r.add_argument("--temp", type=float, default=2.0, help="distillation temperature")
    r.add_argument("--loss", choices=[x.value for x in distill_train.Loss],
                   default=distill_train.Loss.TEMPERED.value,
                   help="tempered = DWQ's KL renormalized over the top-k at --temp; rest = "
                        "the top-k plus one rest-of-vocabulary bucket (true KL of the "
                        "lumped distributions, --temp 1 only)"),
    r.add_argument("--seed", type=int, default=1234, help="data-order seed")
    r.add_argument("--anchor", type=float, default=0.0,
                   help="relative-L2 pull toward the run's start: the base values, or "
                        "the source's under --init-from (0: off)")
    r.add_argument("--ckpt-every", type=int, default=50, metavar="N",
                   help="checkpoint every N steps (N >= 1); the last step always "
                        "checkpoints")
    r.add_argument("--prefix", type=int, default=0,
                   help="train on each row's first N positions only (0: whole rows); "
                        "bounds a step's memory, and stays exact (the teacher saw that "
                        "prefix)")
    r.add_argument("--snapshot-every", type=int, default=0,
                   help="keep the tuned params every N steps (small; export --step N "
                        "later)")
    r.add_argument("--eval-every", type=int, default=0,
                   help="canary interval in steps (0, the default: no canary; the canary "
                        "is the training distribution and does not track the gate, so "
                        "score --snapshot-every snapshots with `vqlab score kl-snapshots`)")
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
    r.add_argument("--page-dir",
                   help="--stream disk: the dir for the per-layer pages (default "
                        "<out>/pages); any configured storage root, e.g. a faster "
                        "internal disk listed in vqlab.config's roots")
    r.add_argument("--cpu-stream-load", action="store_true",
                   help="--stream disk: bind the layer reads to the CPU stream "
                        "(FINDINGS IV.1; opt-in per family)")
    r.add_argument("--parity-tokens", type=int, default=16,
                   help="tokens for the graph-vs-runtime logit check (0: skip, e.g. on "
                        "CPU), raised past the student's own fused-kernel gates and the "
                        "widest chunk, up to the row; run.json's parity.arms names the "
                        "runtime arm each VQ module ran")
    r.add_argument("--parity-tol", type=float, default=1e-2,
                   help="max |logit diff| / max |logit| allowed")
    r.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    r.add_argument("--force-memory", action="store_true",
                   help="skip the memory preflight, limit and watchdog (recorded in "
                        "state.json)")
    for more in (_train_write_args, _train_pipeline_args, _train_stage_args):
        more(r)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vqlab fit distill",
                                 description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    _generate_args(sub.add_parser(
        "generate", help="answer a prompt file (any model writes the text)"))
    _targets_args(sub.add_parser(
        "targets", help="the teacher's top-k over its self-generations or --text"))
    g = sub.add_parser("targets-merge", help="join a bucketed targets split into another "
                                             "(moved inside it, no tensor rewritten)")
    g.add_argument("--into", required=True, help="the bucketed targets split to grow")
    g.add_argument("--add", required=True,
                   help="a bucketed split built with its own --out, same teacher, top-k "
                        "and student template; moved inside --into")
    g.add_argument("--name", default=None,
                   help="its folder name inside --into (default: its own name)")
    g.set_defaults(device="cpu")              # only files move; nothing is computed
    _train_args(sub.add_parser(
        "train", help="tune the selected groups against a targets cache"))
    e = sub.add_parser("export", help="write the tuned artifact into a NEW dir")
    e.add_argument("--run", required=True,
                   help="run dir from `train` (finished, or with --step)")
    e.add_argument("--out", required=True, help="new artifact dir (must not exist)")
    e.add_argument("--step", type=int, default=0,
                   help="export the params kept at this step (a snapshot or a retained "
                        "checkpoint) instead of the final params")
    e.add_argument("--init", action="store_true",
                   help="a materialized (probe) run only: export its step-0 params, "
                        "the plain-weight reference its steps pair against")
    e.add_argument("--max-write-gb", type=float, default=distill_train.MAX_WRITE_GB,
                   help="refuse an export estimated to write more than this many GB")
    e.add_argument("--allow-heavy-writes", action="store_true",
                   help="export past --max-write-gb anyway")
    e.set_defaults(device="gpu")              # export writes; it has no --device
    la = sub.add_parser("launch", help="start a pipelined `train` across [boxes] "
                                       "(mlx.launch, ring backend)")
    la.add_argument("--boxes", required=True, metavar="NAME,NAME[,...]",
                    help="the [boxes] that run the stages, in stage order")
    la.add_argument("--backend", default="ring", choices=["ring", "jaccl"],
                    help="ring: TCP over each box's ips (smokes); jaccl: RDMA over "
                         "Thunderbolt, each box's rdma devices (training runs)")
    la.add_argument("--dry-run", action="store_true",
                    help="write the hostfile and print the command; start nothing")
    la.add_argument("train_args", nargs=argparse.REMAINDER,
                    help="-- then the `train` args (with --pipeline-cut)")
    la.set_defaults(device="gpu")             # the ranks pick their own; launch has none
    _eval_args(sub.add_parser(
        "eval", help="score a run's snapshots on held-out targets (no export, no generation)"))
    sub.add_parser("selftest", help="CPU synthetic check (no model, no GPU)")
    return ap


def cmd_launch(a) -> int:
    """A pipelined `train` started on every box at once (pipeline_launch).
    mlx.launch exits 0 whatever its ranks did, so the exit is the run's own
    record: 0 once every stage is done, else 1 naming the stages that are
    not (a paused or killed rank; the same launch resumes them)."""
    import shlex
    import subprocess

    from vqlab.fit import pipeline_launch
    args = a.train_args[1:] if a.train_args[:1] == ["--"] else a.train_args
    argv = pipeline_launch.command(a.boxes.split(","), args,
                                   pipeline_launch.Backend(a.backend))
    _log(f"pipeline launch: {shlex.join(argv)}")
    if a.dry_run:
        return 0
    rc = subprocess.run(argv, check=False).returncode
    if rc:
        return rc
    run = Path(pipeline_launch.out_dir(args))
    undone = [sub.name for sub in distill_train.stage_runs(run)
              if not (distill_train.State.read(sub) or distill_train.State()).done]
    if undone:
        _log(f"pipeline: {run} is not finished (stages {', '.join(undone)}); rerun the same "
             f"launch to resume")
        return 1
    return 0


COMMANDS = {"generate": cmd_generate, "targets": cmd_targets,
            "targets-merge": cmd_targets_merge, "train": cmd_train, "export": cmd_export,
            "eval": cmd_eval,
            "launch": cmd_launch}


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    if a.cmd == "selftest":
        # the check is vqlab.selftest.distill_checks; the CLI routes
        # `vqlab fit distill selftest` there (commands.SELFTEST_ROUTES)
        sys.exit("distill's self-check is vqlab.selftest.distill_checks: run "
                 "`vqlab fit distill selftest` (or python -m "
                 "vqlab.selftest.distill_checks)")
    try:
        # `--device cpu` runs the command on the CPU (a smoke on a busy GPU
        # box; the runtime's Metal kernels cannot run there, so skip parity)
        with memory.exit_codes(), default_device(a.device):
            return COMMANDS[a.cmd](a)
    except DistillError as e:
        sys.exit(f"REFUSED: {e}")


if __name__ == "__main__":
    sys.exit(main())
