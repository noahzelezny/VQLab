#!/usr/bin/env python3
"""Quantization damage as KL divergence from the model's OWN bf16 output.

WHY THIS EXISTS. Perplexity is the project's quality instrument everywhere
else, and it is INVALID on gemma-4-it: the family is RL/distillation
sharpened until raw-text likelihood is meaningless (own greedy output ppl
1.42, plain English ~100, Austen ~700 — reproduced by HF transformers on
unquantized bf16, so it is the model, not the port. See
GEMMA4_PPL_ANOMALY.md). Without a working instrument there is no way to
choose a rung, so the ladder cannot start.

KL fixes this by changing the question. Perplexity asks "how surprised is
the model by this text", which a collapsed distribution cannot answer.
KL asks "how far did quantization move the model from itself":

    damage(rung) = mean_tokens KL( P_bf16(.|ctx) || P_rung(.|ctx) )

The sharpening is IDENTICAL in teacher and student, so it is common-mode
and cancels exactly. No notion of "correct" text is needed, which is the
whole reason ppl failed. And it is continuous and per-token, so it is far
more sensitive per unit of compute than accuracy over discrete items.

TOP-K TRUNCATION IS FAVOURED HERE, NOT MERELY TOLERATED. We store the
teacher's top-k and sum KL over those indices, which underestimates true KL
by the tail mass it omits. That error grows with how DIFFUSE the teacher
is — and gemma-4-it is pathologically CONCENTRATED. The same property that
destroyed perplexity makes this estimate tight. `captured_mass` is reported
every run so the assumption is checked rather than assumed; if it drops,
raise --top-k.

DIRECT FORWARD, NOT LAYER STREAMING. dwq_cache_teacher.py streams blocks
(`blk(a, mask=..., cache=None)`) because the 397B teacher cannot be
resident. gemma-4 cannot be run that way at all — its DecoderLayer returns
a tuple, threads per-layer inputs and shared KV, and alternates
sliding-window masks that a hand-rolled loop gets silently wrong. At
sidecar size the teacher fits, so we call the model and let upstream handle
its own architecture.

CHAT FRAMING IS THE DEFAULT, AND THIS IS A REAL CHOICE. gemma-4-it operates
inside its chat template; raw prose is out-of-distribution for it (scoring
raw made ppl 27, scoring inside a user turn made it 180 — the model behaves
differently there). Quantization damage measured OOD does not necessarily
predict damage in the regime the sidecar actually runs in. So chunks are
wrapped in the model's chat template by default; --raw disables it for
comparison or for base (non-instruct) models.

CACHE FORMAT is byte-compatible with dwq_cache_teacher.py
({indices int32 [N,S,k], logprobs float16 [N,S,k]}, tokens, meta.json) so
the DWQ tooling can consume these caches and vice versa.

    # 1. cache the bf16 teacher once (slow, one pass)
    ./kl_damage.py cache --model <bf16 dir> --out-dir kl_cache_gemma26b \
        --corpus referee/referee_corpus_literary.txt --num-samples 128

    # 2. score each rung against it (teacher NOT resident)
    ./kl_damage.py score --model <rung dir> --cache-dir kl_cache_gemma26b

CALIBRATION (2026-08-17, gemma-4-e2b-it, 16x384 chat-wrapped literary,
top-64, captured_mass 0.969). Our own mlx_lm conversions off the bf16
(see the E-SERIES NOTE below on why not mlx-community's quants).

    rung   size    mean KL (millinats/tok)   top-1 agreement
    bf16   5.2G    -0.002  <- noise floor    100.00%
    q8     4.6G     8.4                       95.69%
    q4     2.5G     635.8                     65.98%
    q2     1.4G     15437.1                    0.28%

Read those as: the self-KL noise floor is ~0.002 millinats (fp16 rounding
of the stored teacher logprobs), so anything above ~0.01 is real signal.
q8 is a mild perturbation; q4 costs a third of the argmax decisions; q2
destroys the model outright — which independently reproduces this lab's
own finding that dense models do not tolerate extreme quant
(EXPERIMENTS.md headline 4), from a completely different instrument.

TOP-1 AGREEMENT is the number to quote to a human. "This rung picks a
different next token than bf16 on 4% of positions" is legible in a way
that nats are not. KL is the sensitive one; agreement is the honest one.

E-SERIES NOTE. gemma-4 e2b/e4b quants ship k_proj/v_proj/k_norm for
KV-shared layers that mlx_lm 0.31.3 does not build, so most of them need
--allow-unmatched (e4b-6bit happens not to). Those tensors are provably
dead — mlx_vlm builds them, mlx_lm drops them, both give ppl 96.62 on
e2b-6bit — so the flag is safe HERE and must not be assumed safe elsewhere.
The calibration table above used our own bf16 conversions regardless, which
is what the methodology rule wants.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from vqlab.core.box import memory
from vqlab.core.source import topk_cache
from vqlab.core.source.topk_cache import forward_logprobs
from vqlab.util.fs import GIB, read_json


# --------------------------------------------------------------------------
def load_direct(path, allow_unmatched=False, cpu_stream=False):
    """Load whole (not lazy-streamed). See DIRECT FORWARD note above.

    cpu_stream reads the weights on the CPU stream and evaluates them there
    (load_for_family explains why the binding must happen at load): a whole
    bf16 teacher read from a slow volume otherwise outlasts the GPU watchdog
    inside one command buffer. Opt-in, since it is not arithmetic-neutral
    on every family."""
    if cpu_stream:
        with mx.stream(mx.cpu):
            model, tok = load_direct(path, allow_unmatched)
            mx.eval(model.parameters())
        return model, tok
    from vqlab.family.model_loader import load_artifact
    try:
        return load_artifact(path)
    except ValueError as e:
        if "not in model" not in str(e) or not allow_unmatched:
            # Refuse by default: a LIVE unmatched tensor degrades the model
            # and every number downstream still looks plausible. The gemma-4
            # E-series shared-KV k/v are the known-dead exception (see the
            # E-SERIES NOTE above) — verify before assuming it elsewhere.
            raise
        return load_artifact(path, strict=False)


def build_chunks(tokenizer, corpus_paths, num_samples, seq_len, chat, seed):
    """Tokenize corpus into [N, S] int32, optionally chat-wrapped.

    Chat mode wraps each chunk as a user turn so the measurement happens in
    the regime the sidecar actually runs in (see module docstring). The
    chunk is decoded back to text before wrapping so the template's own
    special tokens are applied by the tokenizer, not spliced in by hand.
    """
    from vqlab._layout import legacy_path
    text = "\n\n".join(Path(legacy_path(p)).read_text(errors="replace")
                         for p in corpus_paths)
    ids = tokenizer.encode(text)
    bos = getattr(tokenizer, "bos_token_id", None)

    rows, i = [], 0
    # Take a FULL seq_len slice and truncate AFTER wrapping. Wrapping only
    # ever adds tokens, so the result is always >= seq_len and the trim
    # below yields exactly seq_len. (Reserving headroom instead left every
    # wrapped row a few tokens short, and the exact-length check silently
    # discarded all of them.)
    raw_len = seq_len
    while len(rows) < num_samples and i + raw_len < len(ids):
        chunk = ids[i:i + raw_len]
        i += raw_len
        if chat:
            body = tokenizer.decode(chunk)
            wrapped = tokenizer.apply_chat_template(
                [{"role": "user", "content": body}],
                add_generation_prompt=True, tokenize=False)
            row = tokenizer.encode(wrapped)
        else:
            row = list(chunk)
        if bos is not None and (not row or row[0] != bos):
            row = [bos] + row          # gemma degenerates without BOS
        row = row[:seq_len]
        if len(row) < seq_len:
            continue                   # skip short tails rather than pad
        rows.append(row)

    if len(rows) < num_samples:
        raise SystemExit(
            f"corpus yielded {len(rows)} chunks of {seq_len} tokens, "
            f"need {num_samples}. Use a bigger --corpus or fewer samples.")
    rng = np.random.default_rng(seed)
    arr = np.array(rows[:num_samples], dtype=np.int32)
    rng.shuffle(arr)
    return arr


def _build(model_dir, model):
    """The numerics build (family.version_stamp) this direct forward runs under. The
    variant is None: load_direct calls the model as mlx-lm builds it and
    applies no family scorer variant."""
    from vqlab.family import version_stamp as numerics
    return numerics.build(model_dir=model_dir, model=model, variant=None)


# --------------------------------------------------------------------------
def cmd_cache(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] teacher: {args.model}", flush=True)
    model, tok = load_direct(args.model, args.allow_unmatched)
    build = _build(args.model, model)

    print(f"[2/3] corpus: {args.num_samples} x {args.seq_len} "
          f"({'chat-wrapped' if not args.raw else 'raw'})", flush=True)
    arr = build_chunks(tok, args.corpus, args.num_samples, args.seq_len,
                       not args.raw, args.seed)
    print(f"[3/3] teacher forward, top-{args.top_k}", flush=True)
    t0 = time.time()

    def progress(done, total):
        print(f"  {done}/{total} ({time.time() - t0:.0f}s wall, peak "
              f"{mx.get_peak_memory() / GIB:.1f}G)", flush=True)

    top = topk_cache.teacher_topk(model, arr, args.top_k, args.batch_size, progress)
    topk_cache.write(out, arr, top, {
        "teacher": args.model, "corpus": args.corpus,
        "num_samples": args.num_samples, "seq_len": args.seq_len,
        "batch_size": args.batch_size, "seed": args.seed,
        "chat_wrapped": not args.raw, "numerics": build,
    })
    idx, captured = top.indices, top.captured_mass
    print(f"\ndone -> {out}  indices {idx.shape}")
    print(f"captured_mass {captured:.4f}  "
          f"(top-{args.top_k} holds this fraction of the teacher's "
          f"probability; >0.99 means the truncated KL below is tight)")


def _weighted_only(kl: mx.array, ag: mx.array, weights: np.ndarray | None
                   ) -> tuple[mx.array, mx.array]:
    """A batch's per-position KL and argmax match, flattened to the
    positions with nonzero loss weight (none: unchanged)."""
    if weights is None:
        return kl, ag
    keep = mx.array(np.flatnonzero(weights.reshape(-1) > 0))
    return kl.reshape(-1)[keep], ag.reshape(-1)[keep]


def memory_need(model_dir, batch_size: int, seq_len: int) -> int:
    """Bytes `cmd_score` peaks at: the student's weights plus one batch's
    full-vocab logits, priced as the targets pass prices its teacher
    (mem_estimate.topk_forward_bytes: the same forward over the same rows)."""
    from vqlab.core.artifacts.artifact import Artifact
    from vqlab.core.source import mem_estimate
    from vqlab.family.model_loader import vocab_size
    art = Artifact.open(model_dir)
    return mem_estimate.topk_forward_bytes(art.size(), batch_size, seq_len,
                                           vocab_size(art.config))


def _memory_preflight(args, shapes: list[tuple[int, int]]):
    """memory.guard on `memory_need` at the dearest of `shapes` ((batch,
    row length): one per bucket) before the student loads -> (its record,
    the per-batch pressure check or None under --force-memory)."""
    what = "this KL score"
    mem = memory.guard(max(memory_need(args.model, b, s) for b, s in shapes), what,
                       args.force_memory, print)
    return mem, memory.step_watchdog(what, args.force_memory, mem, print)


# --------------------------------------------------------------------------
class Sums:
    """Running KL / top-1 agreement sums over scored positions (and their
    per-position arrays when kept): a bucketed split pools its buckets'
    sums, so its mean is weighted by each bucket's scored positions."""

    def __init__(self, keep: bool) -> None:
        self.kl = self.agree = 0.0
        self.n = 0
        self.keep = keep
        self.weighted = False          # scored under a cache's loss weights
        self.per_kl: list[np.ndarray] = []
        self.per_ag: list[np.ndarray] = []

    def add(self, kl: mx.array, ag: mx.array) -> None:
        self.kl += float(mx.sum(kl).item())
        self.agree += float(mx.sum(ag).item())
        self.n += kl.size
        if self.keep:
            self.per_kl.append(np.array(kl * 1000.0, dtype=np.float32))
            self.per_ag.append(np.array(ag, dtype=np.uint8))

    def merge(self, other: Sums) -> None:
        """Pool `other`'s positions into these (its arrays after ours)."""
        self.kl += other.kl
        self.agree += other.agree
        self.n += other.n
        self.weighted |= other.weighted
        self.per_kl += other.per_kl
        self.per_ag += other.per_ag

    @property
    def mean_kl(self) -> float:
        return self.kl / self.n


def cmd_score(args):
    from vqlab.fit import targets
    cache = Path(args.cache_dir)
    # a length-bucketed targets split (fit/targets.py) scores bucket by
    # bucket into one pool; its per-position arrays run in bucket order
    caches = targets.cache_dirs(cache)
    metas = [read_json(c / topk_cache.META) for c in caches]
    meta = metas[0]
    # each bucket at its own batch: --batch-size is rows at the shortest
    # (targets.rows_for), else the batch its teacher pass ran at
    batches = (targets.rows_for(args.batch_size, [m["seq_len"] for m in metas])
               if args.batch_size else [m["batch_size"] for m in metas])

    print(f"cache: {meta['teacher']}")
    for c, m in zip(caches, metas, strict=True):
        print(f"  {m['num_samples']}x{m['seq_len']} top-{m['top_k']}, "
              f"{'chat-wrapped' if m.get('chat_wrapped') else 'raw'}, "
              f"captured_mass {m.get('captured_mass')}"
              + (f" ({c.name})" if len(caches) > 1 else ""))
    print(f"student: {args.model}\n", flush=True)

    mem, check = _memory_preflight(args, list(zip(batches, (m["seq_len"] for m in metas),
                                                  strict=True)))
    model, _ = load_direct(args.model, args.allow_unmatched, args.cpu_stream_load)
    from vqlab.fit import distill_export
    tuned = distill_export.apply_tuned_spec(model, Path(args.model), args.tuned)
    if tuned:
        print(f"tuned params applied: {tuned}", flush=True)
    from vqlab.family import version_stamp as numerics
    build = _build(args.model, model)
    # every bucket is checked; they share one teacher build, so one is reported
    checks = [numerics.check_cache(m, build, allow=args.allow_build_mismatch) for m in metas]
    build_check = checks[0]

    total, buckets = Sums(bool(args.per_position)), []
    for c, m, b in zip(caches, metas, batches, strict=True):
        part = _score_cache(model, c, b, check, bool(args.per_position))
        buckets.append({"cache_dir": str(c), "seq_len": m["seq_len"], "batch_size": b,
                        "tokens_scored": part.n,
                        "mean_kl_millinats": round(part.mean_kl * 1000, 3)})
        total.merge(part)
    weighted = total.weighted
    mean_kl, n_tok, agree = total.mean_kl, total.n, total.agree
    result = {
        "student": args.model,
        "teacher": meta["teacher"],
        "cache_dir": str(cache),
        "mean_kl_nats": round(mean_kl, 6),
        "mean_kl_millinats": round(mean_kl * 1000, 3),
        "top1_agreement": round(agree / n_tok, 6),
        "tokens_scored": int(n_tok),
        "loss_weighted": weighted,
        "top_k": meta["top_k"],
        "captured_mass": meta.get("captured_mass"),
        "chat_wrapped": meta.get("chat_wrapped"),
        "numerics_check": build_check,
        "cpu_stream_load": args.cpu_stream_load,
        "tuned": tuned,
        "memory": mem,
    }
    if targets.is_bucketed(cache):
        result["buckets"] = buckets      # the pool is their scored-position-weighted mean
    from vqlab.records import provenance
    result.update(provenance.scorer_record(args.model, build))
    print("\n" + json.dumps(result, indent=1))
    print(f"\nmean KL {mean_kl * 1000:.3f} millinats/token   "
          f"top-1 agreement {agree / n_tok:.2%}")
    print("LOWER KL = less damage. Compare rungs at matched size; the knee "
          "is where KL starts climbing faster than bytes are saved.")
    per_kl, per_ag = total.per_kl, total.per_ag
    if targets.is_bucketed(cache):       # rows of different lengths: one flat array
        per_kl, per_ag = [a.reshape(-1) for a in per_kl], [a.reshape(-1) for a in per_ag]
    _write_outputs(args, result, per_kl, per_ag)


def _score_cache(model, cache: Path, B: int, check, keep: bool) -> Sums:
    """One cache's sums. A weighted cache (cross-template targets) scores
    only its weighted positions, in the means and the per-position arrays
    alike."""
    toks, t_idx, t_lp, _ = topk_cache.read(cache)
    weights = topk_cache.read_weights(cache)
    sums = Sums(keep)
    sums.weighted = weights is not None
    t0 = time.time()
    for s in range(0, len(toks), B):
        e = min(s + B, len(toks))
        s_lp_full = forward_logprobs(model, toks[s:e])
        ti = t_idx[s:e]
        tl = t_lp[s:e].astype(mx.float32)
        kl = topk_cache.topk_kl(s_lp_full, ti, tl)
        # secondary, directly interpretable: does the student still rank the
        # teacher's argmax first?
        s_top = mx.argmax(s_lp_full, axis=-1)
        t_top = mx.take_along_axis(
            ti, mx.argmax(tl, axis=-1)[..., None], axis=-1)[..., 0]
        ag = (s_top == t_top)
        mx.eval(kl, ag)
        kl, ag = _weighted_only(kl, ag, None if weights is None else weights[s:e])
        sums.add(kl, ag)
        del s_lp_full, kl, ag
        gc.collect()
        mx.clear_cache()
        print(f"  {e}/{len(toks)} ({time.time() - t0:.0f}s wall)", flush=True)
        if check is not None:
            check()
    return sums


def _write_outputs(args, result: dict, per_kl: list, per_ag: list) -> None:
    """--per-position (every position's KL and argmax match, so a caller can
    split them by span or pair two students without re-scoring) and --out."""
    if args.per_position:
        Path(args.per_position).parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(args.per_position, {
            "kl_millinats": mx.array(np.concatenate(per_kl)),
            "top1_agree": mx.array(np.concatenate(per_ag))})
        print(f"wrote {args.per_position}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(f"wrote {args.out}")


# --------------------------------------------------------------------------
def main():
    from vqlab import _layout
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cache", help="cache bf16 teacher top-k logprobs")
    c.add_argument("--model", required=True, help="bf16 teacher dir")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--corpus", nargs="+",
                   default=[str(_layout.corpus("lit"))])
    c.add_argument("--num-samples", type=int, default=128)
    c.add_argument("--seq-len", type=int, default=512)
    c.add_argument("--batch-size", type=int, default=4)
    c.add_argument("--top-k", type=int, default=64)
    c.add_argument("--seed", type=int, default=123)
    c.add_argument("--raw", action="store_true",
                   help="do NOT chat-wrap; measures the OOD regime instead")
    c.add_argument("--allow-unmatched", action="store_true")
    c.set_defaults(func=cmd_cache)

    s = sub.add_parser("score", help="score a rung against a teacher cache")
    s.add_argument("--model", required=True, help="quantized rung dir")
    s.add_argument("--cache-dir", required=True)
    s.add_argument("--batch-size", type=int, default=None)
    s.add_argument("--out", default=None, help="write result JSON here")
    s.add_argument("--allow-unmatched", action="store_true")
    s.add_argument("--per-position", default=None,
                   help="write each position's KL (millinats) and top-1 match "
                        "here (safetensors, [N, S] each)")
    s.add_argument("--allow-build-mismatch", action="store_true",
                   help="score against a cache built with different numerics "
                        "(mlx, mlx-lm, arch file); recorded in the result")
    s.add_argument("--cpu-stream-load", action="store_true",
                   help="read the weights on the CPU stream (a big model on a "
                        "slow volume times the GPU out at load); recorded")
    s.add_argument("--tuned", default=None, metavar="RUN[:STEP]",
                   help="a `fit distill train` run of --model: its params at STEP "
                        "(0/none: final; a snapshot step) loaded onto the model, as "
                        "its export would hold them, without writing the export")
    s.add_argument("--force-memory", action="store_true",
                   help="skip the memory preflight, the MLX limit and the pressure "
                        "watchdog (recorded)")
    s.set_defaults(func=cmd_score)

    args = ap.parse_args()
    with memory.exit_codes():
        args.func(args)


if __name__ == "__main__":
    main()
