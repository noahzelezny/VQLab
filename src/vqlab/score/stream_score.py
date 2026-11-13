"""Streaming referee: score a model that cannot be RESIDENT on any box.

Layer-streamed forward over a frozen corpus — embed once, then materialize
one DecoderLayer at a time (weights eval'd on the CPU stream, so nothing
hits Metal until the layer runs), advance the activations, free the layer.
Flat memory: peak is one layer + activations, so a 598 GiB bf16 teacher
scores on a 96 GB box. The per-layer release pattern (slot = None, del,
gc, clear_cache) is the E18 machinery from the 397B teacher cache.

Two outputs from one pass:
  - referee perplexity over the corpus (the ladder number), and
  - optionally --save-topk K: the model's top-k logprobs per position, in
    the same {indices, logprobs, tokens} safetensors layout the KL scorer
    reads — so a single teacher pass arms every later KL comparison.

FAMILY SUPPORT IS EXPLICIT. A streamed loop re-implements the model's
forward; a family whose per-layer signature it does not know is a silent
wrong answer waiting to happen, so unknown model_type is a hard error.
  qwen4_exp: layers take (h, rope, mask, conv_mask, cache, idx_cache,
    ids, prev_ctx) — ids/prev_ctx feed each layer's own n-gram PLE lookup,
    which is why a hidden-state-only loop (kl_damage.py's warning) would
    silently starve the PLE path. h is tiled x hc before the stack and
    resolved by hyper_connection_mixer after it; there is no final norm.

    vqlab stream-score --model <dir> --corpus <txt> [--tokens N]
        [--save-topk K --out <dir>]
    vqlab stream-score --model <dir> --rows-from <generate.jsonl>
        --save-topk K --out <dir> [--student-template <dir>] [--buckets ...]

SEVERAL ROWS PER PASS (qwen3_5 / qwen3_5_moe / qwen4_exp / glm5_next /
deepseek_v4, "multi_row" in SCORERS; any other family refuses more than one
row a pass). The scorer
takes a list of rows and yields each row's logits; mem_budget.stream_rows
passes every row through a layer before the next one loads, so
`--rows-from` reads the weights once per --rows-per-pass rows (a 751 GB
teacher at ~9 min a read) and each row's numbers are its one-row pass's,
bit for bit. Each pass's top-k is written to <out>.passes/ as it finishes,
every row under its row_key (teacher, numerics, chunk, top-k, the applied
--tuned record and its ids), and a rerun scores only the rows no pass file
holds; parts already in the cache are not scored at all.
`--check-rows K` proves the bit-identity on the real teacher before the
run: its first K rows in one pass, then each alone, refused unless every
row's top-k indices and logprobs match exactly (check_rows).
"""
import argparse
import gc
import hashlib
import json
import math
import pathlib
import shutil
from collections.abc import Callable, Iterator, Sequence

import mlx.core as mx
import numpy as np

from vqlab.core.artifacts.artifact import read_header, text_layer_bytes
from vqlab.core.box import memory
from vqlab.core.source import clamps, mem_estimate, topk_cache
from vqlab.core.source.mem_budget import (
    qwen3_5_chunks,
    row_logits,
    stream_rows,
)
from vqlab.family import CORE_SCORER_VALIDATED, qwen4_exp, variant_for
from vqlab.family import model_loader as runtime_load
from vqlab.fit import distill, distill_export
from vqlab.score import routing
from vqlab.util.fs import read_json

STREAM_LOGIT_COPIES = 2   # the fp32 [S, V] logits and their normalized copy (s_lp_all)
FULL_CACHE = "teacher_full.safetensors"


TOPK_ROW_BYTES = 4 + 2      # a stored top-k entry: int32 index, fp16 logprob


def memory_need(model_dir, tokens: int | Sequence[int], kl_cache=None, save_full: bool = False,
                tuned: str | None = None, stream_ple: bool = False, top_k: int = 0) -> int:
    """Bytes one streamed score peaks at: the top-level weights plus the
    LARGEST layer whole, the KV cache and recurrent state of the longest
    row's positions (mem_estimate.cache_bytes), that row's fp32 logits
    STREAM_LOGIT_COPIES times (a third with --save-full), a full-vocabulary
    --kl-cache's teacher array (it loads whole) and a --tuned snapshot's
    tensors (distill_export.tuned_bytes).

    `tokens` is one row's positions or every row's (one pass over the
    weights, `--rows-from`). The rows go through each layer one at a time
    and each row's layer cache is dropped once it has passed, so the cache
    and logits terms are the longest row's; what more rows add is the
    activations every OTHER row holds between layers
    (mem_estimate.hidden_bytes_per_token over all positions but the
    longest row's, which the one-row price already carried) and, with
    `top_k`, every row's stored top-k (TOPK_ROW_BYTES an entry), held
    until the cache is written, and every row's ids where the family keeps
    them for the walk (mem_estimate.row_ids_bytes_per_token: qwen4_exp's
    PLE lookup, deepseek_v4's hash-routed layers). A row's recurrent and
    KV state is its layer cache, dropped once the row has passed that
    layer, so only the row in flight holds one. One row prices as it
    always has, plus the ids of a family that keeps them.

    The layer is priced whole, not at the --lazy-over-gb eager budget: a
    tensor left lazy is still materialised by the forward that reads it, so
    the budget bounds the eval, not the peak. F120's lesson is the same one
    seen from the other side: where a read is bound decides what it costs,
    and a lazy read is not a free one.

    The exception is a tensor the forward never holds: with `stream_ple`
    the PLE n-gram tables (qwen4_exp's ~100 GiB layer 1, F115) are gathered
    row by row from disk (core.source.ple_stream), so they leave the layer
    term; the gathered rows are about a megabyte and are not priced. Without
    it every touched shard is materialised and the layer stays priced whole."""
    fixed, cfg = fixed_need(model_dir, kl_cache, tuned, stream_ple)
    return fixed + rows_need(cfg, [tokens] if isinstance(tokens, int) else list(tokens),
                             save_full, top_k)


def streamed_tables(stream_ple: bool) -> Callable[[str], bool] | None:
    """The tensors a --stream-ple forward never holds (ple_stream's
    row-gathered PLE shards), or None without it: one matcher for what
    memory_need prices and what the layer walk evaluates eagerly."""
    if not stream_ple:
        return None
    from vqlab.core.source import ple_stream
    return ple_stream.is_streamed_table


def fixed_need(model_dir, kl_cache=None, tuned: str | None = None,
               stream_ple: bool = False) -> tuple[int, dict]:
    """memory_need's row-independent part (the top-level weights, the
    largest layer, a full-vocabulary --kl-cache, a --tuned snapshot) and the
    config rows_need prices from: read once, however many groupings of the
    rows are priced."""
    layers = text_layer_bytes(model_dir, streamed_tables(stream_ple))
    layer = max((n for li, n in layers.items() if li >= 0), default=0)
    cfg = read_json(pathlib.Path(model_dir) / "config.json")
    full = pathlib.Path(kl_cache) / FULL_CACHE if kl_cache else None
    return (layers.get(-1, 0) + layer
            + (full.stat().st_size if full is not None and full.exists() else 0)
            + distill_export.tuned_bytes(model_dir, tuned)), cfg


def rows_need(cfg: dict, lengths: Sequence[int], save_full: bool = False,
              top_k: int = 0) -> int:
    """memory_need's part for one pass over rows of `lengths` positions:
    the longest row's cache and logits, the other rows' activations and
    every row's stored top-k and held ids (qwen4_exp's PLE lookup,
    deepseek_v4's hash-routed layers)."""
    if not lengths:
        raise ValueError("rows_need: no rows to price")
    longest = max(lengths)
    vocab = runtime_load.vocab_size(cfg)
    held = ((sum(lengths) - longest) * mem_estimate.hidden_bytes_per_token(cfg)
            + sum(lengths) * (top_k * TOPK_ROW_BYTES + mem_estimate.row_ids_bytes_per_token(cfg)))
    return (mem_estimate.cache_bytes(cfg, 1, longest)
            + mem_estimate.logits_bytes(longest, vocab, copies=STREAM_LOGIT_COPIES + save_full)
            + held)


def _chunk(args) -> int:
    """The --chunk positions per block (512 when unset or 0)."""
    return max(1, int(getattr(args, "chunk", 512) or 512))


def score_qwen4_exp(model, rows: list[list[int]], args) -> Iterator[mx.array]:
    """Streamed qwen4_exp scorer — CHUNKED, with per-layer recurrent state.

    Rule 5 (F111): the earlier version pushed the WHOLE sequence through each
    layer in one call and no cache. On this architecture that is not the same
    computation as the house standard: qwen4_exp's linear-attention layers
    carry recurrent state, so the metric is chunk-DEPENDENT, and every
    published number on this family was measured at chunk 512
    (score_streaming.py's own note). The unchunked pass read 5.8857 against a
    direct chunk-512 forward's 5.9056 at 2048 tokens, and degraded
    monotonically with length -- 6.18 at 3072, 7.10 at 6144, 274 at 12288
    (F109).

    So: layers stay streamed (one materialised at a time, the whole point),
    but each layer now walks the sequence in --chunk blocks carrying its OWN
    cache, which is exactly the per-layer state the resident chunked forward
    maintains. prev_ctx (the PLE n-gram history) depends only on `ids`, so it
    is derived per chunk directly rather than threaded through a cache.

    SEVERAL ROWS PER PASS, as score_qwen3_5_moe: `rows` is a list of token
    rows and each row's logits are yielded after one walk over the weights
    (mem_budget.stream_rows / row_logits). Each row keeps its own ids, PLE
    n-gram history and make_cache() list (the gated-delta conv and state,
    the PLE conv window, the attention KV and its QSA indexer keys), so it
    computes exactly its one-row walk and N rows change no rounding.
    """
    from mlx_lm.models.qwen4_exp import create_attention_mask, create_ssm_mask

    core = model.model
    C = _chunk(args)
    with mx.stream(mx.cpu):
        mx.eval(core.embed_tokens.parameters())
    ids = [mx.array([r[:-1]]) for r in rows]
    prev_ctxs = [qwen4_exp.ple_contexts(core, i, C) for i in ids]
    hs = []
    for i in ids:
        h = qwen4_exp.embed(core, i)
        mx.eval(h)
        hs.append(h)
    # make_cache reads the config only, but is built before any layer drops
    caches = [model.make_cache() for _ in rows]

    # Budgeted (in stream_layers): this family's layer 1 is 100.3 GiB of PLE
    # tables in bf16 and no eager eval of it fits (F115). With --stream-ple
    # those tables are never read and leave the budget (streamed_tables), so
    # the expert stacks are read eagerly, not inside the forward. See mem_budget.
    def forward(blk, c, h, r):
        S = h.shape[1]
        parts = []
        for k, s0 in enumerate(range(0, S, C)):
            e0 = min(s0 + C, S)
            hc_ = h[:, s0:e0]
            ids_c = ids[r][:, s0:e0]
            # Each layer consumes only the mask its own type needs, and each
            # mask is built from THAT layer's cache (a linear-attention cache
            # has no make_mask, so it must never reach create_attention_mask).
            is_lin = blk.layer_type == "linear_attention"
            mask = None if is_lin else create_attention_mask(hc_, c)
            conv_mask = create_ssm_mask(hc_, c) if is_lin else None
            pc = prev_ctxs[r][k] if prev_ctxs[r] is not None else None
            # Re-read the indexer EVERY chunk: the reference reads it once per
            # __call__, and one __call__ is one chunk. Hoisting it out of the
            # loop holds a stale object if the cache replaces rather than
            # mutates it.
            idx_c = c.indexer if (c is not None and
                                  hasattr(c, "indexer")) else None
            parts.append(blk(hc_, core.rope, mask, conv_mask, c, idx_c,
                             ids_c, pc))
        return parts

    hs = stream_rows(core, caches, hs, getattr(args, "lazy_over_gb", 8.0),
                     forward, getattr(args, "memory_check", None),
                     streamed_tables(getattr(args, "stream_ple", False)))

    mixer = core.hyper_connection_mixer
    proj, owner = qwen4_exp.head(model)
    with mx.stream(mx.cpu):
        mx.eval(mixer.parameters(), owner.parameters())
    # Head in CHUNKS too (mem_budget.row_logits). vocab is 248320 here, so a
    # whole-sequence projection is 9.5 GiB of fp32 logits at 10240 tokens --
    # the largest length-scaling op in the pass, and the resident scorer
    # never builds it (it accumulates NLL per chunk). Chunking keeps each
    # matmul the size the model is normally run at.
    yield from row_logits(hs, C, lambda h: proj(mixer(h)))


def score_glm5_next(model, rows: list[list[int]], args) -> Iterator[mx.array]:
    """GLM-5.3-Flash streamed scorer. RULE-5 RUN IS STALE — see F113.

    The 2026-08-29 validation below was run on the UNCHUNKED version at 33
    tokens, where chunking cannot matter. The qwen4_exp twin carried the same
    structure and was wrong by 0.03 at 2048 and catastrophically above 8192
    (F112); this function has now been given the same fix (per-layer cache
    across --chunk blocks, chunked head projection) but has NOT been re-run
    against a direct forward. Re-validate before any GLM number from it enters
    a ladder or a card: `vqlab score validate-scorer --model <a GLM-5.3-Flash
    build that fits resident>` (score/validate_scorer.py) is that run.


    Written 2026-08-29; LINE-VERIFIED the same day against the installed
    release (mlx-vlm 0.6.17, venv glm5vlm) — every step below mirrors
    Glm5NextModel.__call__ / LanguageModel.__call__ one-to-one: masks built
    on the pre-broadcast h (attention mask with return_array=True),
    broadcast to hc_mult + mx.contiguous, per-layer mask picked by the
    layer's own `is_linear`, h.mean(axis=2), model.norm, then lm_head or
    tied as_linear. Still NEVER EXECUTED. Validation standard before the
    flag comes off (house rule 5 / III.11): the streamed pass must
    reproduce a direct full-model forward to all printed decimals — on a
    small resident model or a known artifact — and the DSA-indexer-with-
    fresh-cache question must be answered by that same run.

    Shape of the glm5_next text stack:
      - text stack one level deeper: model.language_model.model.layers
      - layer signature is (x, mask, cache) — no ids/prev_ctx (no PLE)
      - hc bookends: broadcast h to (B, S, hc_mult, D) BEFORE the stack,
        h.mean(axis=2) AFTER — hc mixing itself lives inside each layer
      - final norm EXISTS (core.norm) — opposite of qwen4_exp
      - KDA layers take an ssm mask, DSA layers an attention mask; helper
        names are resolved from the model's own module (III.13: score with
        the copy that loaded, never a parallel import).

    SEVERAL ROWS PER PASS, as score_qwen3_5_moe (mem_budget.stream_rows /
    row_logits): each row keeps its own make_cache() list -- the KDA
    layers' ArraysCache (conv window, recurrent state), the DSA layers'
    CacheList of the MLA latent cache and the indexer's key cache, whose
    pooled keys (`_pool`, `_no_pad`) live on that cache object -- so it
    computes exactly its one-row walk. sanitize drops the MTP head (`mtp.`),
    so no other state exists.

    The attention mask is built from the CacheList's LATENT cache
    (`c[0]`), as Glm5NextModel.__call__ builds it from `fa_cache[0]`: the
    CacheList itself has no make_mask, and passing it built an offset-free
    causal mask the size of the chunk, which the installed knurlogic
    refused at the second chunk (broadcast_shapes (4,4) vs (1,2,4,8) at
    chunk 4): the old path raised rather than scored, so it produced no
    multi-chunk glm5_next numbers, wrong or otherwise.
    """
    # VALIDATED 2026-08-29 (rule 5): streamed pass vs direct forward on a
    # tiny random-init glm5_next LanguageModel (4 layers = 3 KDA + 1 DSA,
    # dense+sparse MLP, hc_mult=4, 33 tokens; glm5vlm venv, Metal):
    # logits BITWISE IDENTICAL (max|diff| 0.0), ppl equal to all printed
    # decimals. Same run answered the open unknown: the DSA indexer
    # accepts cache=None at full-sequence prefill. Scope: tiny geometry,
    # random weights — the first REAL-model score should still be
    # cross-checked against another instrument once one exists.
    lm = getattr(model, "language_model", model)
    core = lm.model
    C = _chunk(args)
    import importlib
    lang = importlib.import_module(type(core).__module__)
    make_attn = getattr(lang, "create_attention_mask", None)
    make_ssm = getattr(lang, "create_ssm_mask", None)
    if make_attn is None or make_ssm is None:
        raise SystemExit("FAIL: create_attention_mask / create_ssm_mask not found in "
                         f"{type(core).__module__} — the runtime's helper "
                         "names moved; update score_glm5_next against the "
                         "resolved module before scoring.")
    with mx.stream(mx.cpu):
        mx.eval(core.embed_tokens.parameters())
    hs = []
    for r in rows:
        h = core.embed_tokens(mx.array([r[:-1]]))
        h = mx.contiguous(mx.broadcast_to(h[:, :, None, :],
                                          (*h.shape[:2], core.hc_mult, h.shape[-1])))
        mx.eval(h)
        hs.append(h)
    caches = [lm.make_cache() for _ in rows]   # before any layer is dropped

    def forward(blk, c, h, _r):
        S = h.shape[1]
        parts = []
        for s0 in range(0, S, C):
            hc_ = h[:, s0:min(s0 + C, S)]
            # masks rebuilt per chunk against THIS layer's cache, on the
            # pre-broadcast h, as Glm5NextModel.__call__ builds them per call
            hp = hc_[:, :, 0, :]
            m = (make_ssm(hp, c) if blk.is_linear
                 else make_attn(hp, c[0], return_array=True))
            parts.append(blk(hc_, mask=m, cache=c))
        return parts

    hs = stream_rows(core, caches, hs, getattr(args, "lazy_over_gb", 8.0),
                     forward, getattr(args, "memory_check", None))

    head = None if lm.args.tie_word_embeddings else lm.lm_head
    with mx.stream(mx.cpu):
        mx.eval(core.norm.parameters(),
                head.parameters() if head is not None
                else core.embed_tokens.parameters())
    # hc bookend #2 (the unweighted stream mean), the final norm and the head
    # in CHUNKS (mem_budget.row_logits); all three are per-position.
    proj = head if head is not None else core.embed_tokens.as_linear
    yield from row_logits(hs, C, lambda h: proj(core.norm(h.mean(axis=2))))


def score_qwen3_5_moe(model, rows, args):
    """Streamed qwen3_5_moe scorer (Qwen3.5-397B-A17B, Qwen3.6-35B-A3B).

    VALIDATED 2026-09-17 (rule 5), on a REAL shipped artifact rather than a
    random-init toy: Qwen3.6-35B-A3B-VQ-3.4bpw (same qwen3_5_moe
    architecture, 40 layers, 14 GB so it fits resident), prose referee,
    chunk 512, this streamed pass vs a DIRECT full-model resident forward
    with one shared cache list (scratch/direct_qwen35.py):

        2048 tokens   direct 4.842402   streamed 4.842402
        12288 tokens  direct 5.414175   streamed 5.414175

    Both lengths matter and 12288 is the load-bearing one: F111/F112 showed
    this class of error is length-GROWING (qwen4_exp's broken pass was off
    by 0.02 at 2048 and read 274 at 12288), and 12288 is the length the KL
    caches and every ladder cell use. Scope: 40 layers, VQ weights, one
    corpus; the 60-layer 397B is the same module tree by config and the
    same code path, but the first 397B number should still be sanity-checked
    against another instrument if one appears.

    LINE-MIRRORED against mlx_lm.models.qwen3_5 (Qwen3_5TextModel.__call__ /
    TextModel.__call__), each step below in the reference's order:
      - embed_tokens, then layers with `mask=` chosen by the layer's own
        `is_linear` (GatedDeltaNet gets create_ssm_mask, full attention gets
        create_attention_mask); layer signature is (x, mask=, cache=).
      - A FINAL NORM EXISTS (`return self.norm(hidden_states)`) -- opposite
        of qwen4_exp, same as glm5_next. RMSNorm is per-position, so applying
        it per chunk is identical to applying it to the whole sequence.
      - head: tied -> embed_tokens.as_linear, else lm_head.
      - no PLE, no hyper-connection bookends: h is NOT tiled or averaged.

    CHUNKED, and it must be. `is_linear = (layer_idx + 1) %
    full_attention_interval != 0` puts GatedDeltaNet recurrent state on most
    layers, so this metric is chunk-DEPENDENT exactly as qwen4_exp's is
    (F111/F112: an unchunked pass on that family read 5.8857 against 5.9056
    and degraded to 274 at 12288 tokens). Each layer walks the sequence in
    --chunk blocks carrying its OWN cache.

    MASK EQUIVALENCE, the one place this is not a literal transcription: the
    reference builds fa_mask/ssm_mask ONCE per __call__ from a representative
    layer of each type (`cache[self.fa_idx]`, `cache[self.ssm_idx]`) and
    shares them across every layer of that type. Streaming runs one layer per
    pass, so each mask is built from THAT layer's cache. Equivalent because
    every layer walks the same chunks in the same order, so all caches of a
    type sit at the same offset when their mask is built -- and it keeps a
    linear-attention cache (ArraysCache, no make_mask) out of
    create_attention_mask, which is what the qwen4_exp scorer does too.
    """
    lm = getattr(model, "language_model", model)
    core = lm.model
    C = _chunk(args)
    with mx.stream(mx.cpu):
        mx.eval(core.embed_tokens.parameters())
    hs = []
    for r in rows:
        h = core.embed_tokens(mx.array([r[:-1]]))
        mx.eval(h)
        hs.append(h)

    # Built BEFORE any layer is dropped: make_cache walks lm.layers, which is
    # a property over core.layers.
    caches = [lm.make_cache() for _ in rows]

    # pipeline_layers is a property over core.layers, so stream_layers'
    # dropping the entry drops the only persistent reference to the block.
    hs = stream_rows(core, caches, hs, getattr(args, "lazy_over_gb", 8.0),
                     lambda blk, c, h, _r: qwen3_5_chunks(blk, c, h, C),
                     getattr(args, "memory_check", None))

    head = None if lm.args.tie_word_embeddings else lm.lm_head
    with mx.stream(mx.cpu):
        mx.eval(core.norm.parameters(),
                head.parameters() if head is not None
                else core.embed_tokens.parameters())
    # Norm + head in CHUNKS (mem_budget.row_logits): a whole-sequence fp32
    # projection over this family's vocab is the largest length-scaling
    # allocation in the pass, and the resident scorer never builds one.
    proj = head if head is not None else core.embed_tokens.as_linear
    yield from row_logits(hs, C, lambda h: proj(core.norm(h)))


# family -> scorer entry. `fn(model, ids, args)` scores one token row (its
# last id the final target) -> fp32 [len - 1, V] logits; with
# "multi_row": True it takes a list of rows instead and yields each row's
# logits after ONE streamed walk over all of them (row_logits_of). `runtime`
# names the loader (runtime_load), and
# `validated` is house rule 5: a scorer is validated only once its streamed
# pass has reproduced the model's own chunked forward within
# validate_scorer's float64 bounds on a real artifact (not "to all printed
# decimals", which was bitwise-or-luck). Unvalidated scorers refuse without
# --allow-unvalidated and stamp "unvalidated": true into every record and
# per-position sidecar; kl-ladder, kl-snapshots and route-probe pass the
# flag through and kl-ladder / kl-pair refuse to pair a stamped array with
# an unstamped one.
# The evidence for flipping it comes from `vqlab score validate-scorer
# --model <real artifact of the family>` (score/validate_scorer.py): a PASS
# record under <records>/scorer-validations/ at 2048 and 12288 tokens, cited
# in the entry's comment. The command never edits this table. An optional
# `prepare(model)` applies the scorer's numerics variant to the whole model
# for that command's reference forward (deepseek_v4's).
SCORERS = {
    # multi_row: a tiny random qwen4_exp (gated-delta and QSA layers, two PLE
    # layers, hc 2) scores each row identically in one pass and alone, and
    # one row exactly as the one-row scorer before it (tests/test_stream_score).
    "qwen4_exp": {"fn": score_qwen4_exp, "family": "qwen4_exp",
                  "validated": CORE_SCORER_VALIDATED["qwen4_exp"], "multi_row": True},
    # F113: the 2026-08-29 rule-5 run predates the chunking fix and was done
    # at 33 tokens, where chunking cannot matter. Re-validate before trusting.
    # multi_row: a tiny random glm5_next (KDA and DSA layers, the indexer
    # selecting past its budget, hc 4) scores each row identically in one
    # pass and alone, and one row exactly as the model's own chunked forward
    # (tests/test_stream_score); that is the tiny model, not rule 5.
    "glm5_next": {"fn": score_glm5_next, "family": "glm5_next",
                  "validated": CORE_SCORER_VALIDATED["glm5_next"], "multi_row": True},
    # Registry key is the checkpoint's model_type; "family" names the
    # runtime_load loader (qwen3_5 -> mlx_lm). Rule-5 run 2026-09-17 on the
    # 35B-A3B twin at 2048 AND 12288 tokens, exact to all printed decimals.
    # cpu_stream_load: 12.2 GiB blocks on the 397B teacher cannot be read
    # inside a GPU command buffer without tripping the watchdog. Neutral on
    # this family's numbers (35B-3.4 @12288 reads 5.414175 either way).
    "qwen3_5_moe": {"fn": score_qwen3_5_moe, "family": "qwen3_5",
                    "validated": CORE_SCORER_VALIDATED["qwen3_5_moe"],
                    "cpu_stream_load": True, "multi_row": True},
    # The DENSE variant (Qwen3.8-27B) is the SAME mlx_lm module: qwen3_5's
    # DecoderLayer picks SparseMoeBlock or MLP on `num_experts > 0`, and that
    # choice lives inside `.mlp`, which this scorer never touches -- it walks
    # embed_tokens, the layers with the is_linear mask dispatch, the final
    # norm and the head. Same GatedDeltaNet on 3 layers in 4, so the same
    # chunked cache is required. cpu_stream_load stays on so the whole
    # qwen3_5 architecture is measured through one load path (its blocks are
    # small enough not to need it; consistency is the reason).
    # Rule-5 run 2026-09-17 on Qwen3.8-27B-VQ-4.5bpw (dense, 64 layers,
    # 14.5 GB so it fits resident) vs a direct full-model forward, chunk 512:
    # 5.227517/5.227517 at 2048 and 5.829932/5.829932 at 12288, exact.
    "qwen3_5": {"fn": score_qwen3_5_moe, "family": "qwen3_5",
                "validated": CORE_SCORER_VALIDATED["qwen3_5"],
                "cpu_stream_load": True, "multi_row": True},
}


# Families that live as plugins (vqlab/family/) add their scorers here.
from vqlab.family import scorers as _plugin_scorers

SCORERS.update(_plugin_scorers())

MULTI_ROW_ONLY = ("FAIL: multi-row passes are validated on the scorers marked multi_row "
                  f"({'/'.join(sorted(mt for mt, e in SCORERS.items() if e.get('multi_row')))}) "
                  "only; pass --rows-per-pass 1 for this family")


def row_logits_of(entry: dict, model, rows: list[list[int]], args) -> Iterator[mx.array]:
    """Each row's fp32 logits from one streamed walk over `rows`: a
    multi-row scorer's own, or a one-row scorer's single row (more rows
    refused: its walk has only been validated one row at a time)."""
    if entry.get("multi_row"):
        yield from entry["fn"](model, rows, args)
        return
    if len(rows) != 1:
        raise SystemExit(MULTI_ROW_ONLY)
    yield entry["fn"](model, rows[0], args)


def model_type_of(mp: pathlib.Path) -> str:
    """The checkpoint's model_type (its own, else its text_config's), refused
    when no streamed scorer knows it: a generic loop would mis-run it."""
    cfg = read_json(mp / "config.json")
    mt = cfg.get("model_type") or cfg.get("text_config", {}).get("model_type")
    if mt not in SCORERS:
        raise SystemExit(f"FAIL: no streaming scorer for model_type={mt!r}. "
                         f"Supported: {sorted(SCORERS)}. A generic loop "
                         f"would silently mis-run this family.")
    return mt


def ppl_of(logits: mx.array, ids: list[int], lse: mx.array | None = None) -> float:
    """Perplexity of fp32 [len - 1, V] logits over a row's next tokens
    (`lse`: their logsumexp, when the caller already holds it)."""
    tgt = mx.array(ids[1:])
    lse = mx.logsumexp(logits, axis=-1) if lse is None else lse
    pk = mx.take_along_axis(logits, tgt[:, None].astype(mx.int64), axis=-1)[:, 0]
    return math.exp(float(mx.mean(lse - pk).item()))


def main():
    """`score`, with a memory pause exiting PAUSED_EXIT (kl-ladder and a
    queue rerun it; kl-ladder resumes the cells it finished)."""
    with memory.exit_codes():
        score()


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--corpus")
    src.add_argument("--rows-from", metavar="JSONL",
                     help="score a `fit distill generate` file's conversations instead "
                          "of a corpus, all of them in ONE pass over the weights (each "
                          "row through each layer in turn, exactly its one-row "
                          "arithmetic), into a `fit distill targets --text "
                          "--student-template` cache under --out (num_samples = the "
                          "rows; training rows, then valid/). Needs --save-topk")
    ap.add_argument("--seq-len", type=int, default=None,
                    help="with --rows-from: the cache's row length (answers truncated "
                         "to it; default fit distill's), or --buckets")
    distill.add_cross_args(ap)
    ap.add_argument("--rows-per-pass", type=int, default=0,
                    help="with --rows-from: rows per read of the weights (0: the most "
                         "memory_need admits on this machine, printed); each pass's "
                         "top-k is written as it finishes and a rerun keeps the passes "
                         "already written")
    ap.add_argument("--check-rows", type=int, default=0, metavar="K",
                    help="with --rows-from: before the run, score the first K rows to "
                         "score in one pass and then each alone, and refuse the run unless "
                         "every row's top-k indices and logprobs match exactly (K + 1 "
                         "reads of the weights; the one-pass result is kept as a pass). "
                         "Recorded in the cache identity (rows_check)")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=512,
                    help="prefill chunk. qwen4_exp carries recurrent state, so "
                         "the metric is NOT chunk-invariant; 512 is what every "
                         "published number on this family used (F111).")
    ap.add_argument("--save-topk", type=int, default=None,
                    help="also dump top-k logprobs per position (teacher "
                         "cache for KL) to --out")
    ap.add_argument("--save-full", action="store_true",
                    help="with --save-topk: ALSO store the teacher's FULL "
                         "log-distribution (fp32, [1,S,V]) as "
                         "teacher_full.safetensors. A --kl-cache that holds "
                         "one is scored over the whole vocabulary, not the "
                         "top-k (2026-09-23, paper v5).")
    ap.add_argument("--kl-cache", default=None,
                    help="teacher top-k cache dir (from --save-topk): also "
                         "report KL-to-teacher in millinats + top-1 "
                         "agreement. Token ids must match the cache exactly.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lazy-over-gb", type=float, default=8.0,
                    help="per-BLOCK budget for the eager parameter eval; the "
                         "rest is left lazy, largest first (F115). With "
                         "--stream-ple the PLE tables are outside it (F200).")
    ap.add_argument("--kl-per-position", default=None,
                    help="write the per-position KL (millinats) here, so two "
                         "rungs on the same cache can be compared PAIRED.")
    ap.add_argument("--stream-ple", action="store_true",
                    help="stream the PLE n-gram gather instead of holding the "
                         "tables resident. REQUIRED to run this family's bf16 "
                         "teacher: its tables are 96 GiB. Changes no "
                         "arithmetic, only when buffers are freed; costs a "
                         "re-read of the tables per call, so put the teacher "
                         "on fast storage first.")
    ap.add_argument("--allow-unvalidated", action="store_true",
                    help="run a scorer that has NOT yet reproduced a direct "
                         "forward (rule 5). The output record is stamped "
                         "\"unvalidated\": true; such a number must never "
                         "enter a ladder or a card.")
    ap.add_argument("--allow-build-mismatch", action="store_true",
                    help="score against a --kl-cache built with different numerics "
                         "(mlx, mlx-lm, arch file, scorer variant). REFUSED by "
                         "default; when allowed, the mismatch is recorded in the "
                         "result (numerics_check).")
    ap.add_argument("--route-record", default=None,
                    help="record every MoE layer's top-k expert indices and router "
                         "probabilities per position here (safetensors); the output "
                         "is unchanged (vqlab route-probe)")
    ap.add_argument("--route-replay", default=None,
                    help="force every MoE layer's routing to the indices recorded "
                         "in this --route-record file (vqlab route-probe)")
    ap.add_argument("--route-weights", choices=[w.value for w in routing.Weights],
                    default=routing.Weights.OWN.value,
                    help="with --route-replay: own = this model's gate weights "
                         "renormalized over the forced experts; recorded = the "
                         "recorded probabilities")
    ap.add_argument("--tuned", default=None, metavar="RUN[:STEP]",
                    help="a `fit distill train` run of --model: its params at STEP "
                         "(0/none: final) loaded onto the model as its export would "
                         "hold them, so a snapshot scores without an export")
    ap.add_argument("--force-memory", action="store_true",
                    help="skip the memory preflight, the MLX limit and the per-layer "
                         "pressure watchdog (recorded)")
    return ap


def row_topk(logits: mx.array, lse: mx.array, k: int, chunk: int, full: bool = False
             ) -> tuple[mx.array, mx.array, mx.array, list[mx.array]]:
    """One row's [S, V] logits (and their logsumexp) -> its top-k indices
    (int32 [S, k]), logprobs (fp16 [S, k]), each position's captured mass
    (fp32 [S]: the share of the probability the stored top-k holds; KL over
    top-k omits the rest, so this says how much the truncation matters) and,
    with `full`, the fp32 [S, V] logprobs as their position chunks (joined
    by the caller once it has let the logits go, so the two never coexist
    with a third whole copy).

    Every quantity is per position, so it is computed `chunk` positions at a
    time: done whole, the log-probs, the top-k partition and the float32
    full copy were each a [positions x vocab] array at once (12288 x 248320
    on the 397B, 6-12 GB apiece) and ran a 96 GB box out of memory after the
    forward (2026-10-13). Row-wise, so exact."""
    idx_c, top_c, cap_c, full_c = [], [], [], []
    for s0 in range(0, logits.shape[0], chunk):
        lp = logits[s0:s0 + chunk] - lse[s0:s0 + chunk, None]
        i = mx.argpartition(-lp, kth=k - 1, axis=-1)[:, :k]
        t = mx.take_along_axis(lp, i, axis=-1)
        c = mx.exp(t.astype(mx.float32)).sum(-1)
        parts = [i.astype(mx.int32), t.astype(mx.float16), c]
        if full:
            parts.append(logits[s0:s0 + chunk].astype(mx.float32) - lse[s0:s0 + chunk, None])
        mx.eval(*parts)
        idx_c.append(parts[0])
        top_c.append(parts[1])
        cap_c.append(parts[2])
        if full:
            full_c.append(parts[3])
        del lp, i, t, c, parts
    idx, top, cap = (mx.concatenate(x, axis=0) for x in (idx_c, top_c, cap_c))
    return idx, top, cap, full_c


def guard_memory(a, need: int, what: str = "this streamed score") -> dict:
    """The cell's memory preflight (refused or paused before any load) and
    the per-layer pressure watchdog the streamed walk runs (a.memory_check);
    `what` names the job in the refusal and pause lines."""
    mem = memory.guard(need, what, a.force_memory, lambda m: print(m, flush=True))
    a.memory_check = memory.step_watchdog(what, a.force_memory, mem,
                                          lambda m: print(m, flush=True))
    return mem


def load_model(a, mp: pathlib.Path, entry: dict):
    """The model, lazily, through the family's declared runtime, with a
    --tuned snapshot applied and --stream-ple installed -> (model, the
    tuned record or None).

    runtime_load: mlx_lm families behave exactly as before, incl. the
    in-checkpoint model.py bundle (both runtimes honour model_file).
    III.13: print what resolved. cpu_stream_load: only families whose
    blocks are too big for the read to finish inside a GPU command buffer
    (see runtime_load). It is NOT arithmetic-neutral, so it stays off for
    families whose published numbers were measured without it."""
    model, _ = runtime_load.load_for_family(
        entry["family"], mp, lazy=True,
        cpu_stream=entry.get("cpu_stream_load", False))
    print(runtime_load.resolved_runtime_note(model), flush=True)
    tuned = distill_export.apply_tuned_spec(model, mp, a.tuned)
    if tuned:
        print(f"tuned params applied: {tuned}", flush=True)
    if a.stream_ple:
        from vqlab.core.source import ple_stream
        if not ple_stream.install_ple_stream(model, str(mp)):
            # Nothing is gathered on the host, so the forward reads every
            # shard: the walk must eval them (streamed_tables(False)), and a
            # price that left them out (memory_need ran before this load)
            # is wrong, so that case is refused.
            if text_layer_bytes(mp) != text_layer_bytes(mp, ple_stream.is_streamed_table):
                raise SystemExit(f"FAIL: --stream-ple bound no table on {mp}, but "
                                 "its index holds PLE shard weights the memory "
                                 "price left out; rerun without --stream-ple")
            print("[ple_stream] no sharded n-gram tables found; "
                  "scoring as without --stream-ple", flush=True)
            a.stream_ple = False
    return model, tuned


def _score_rows(a, mp: pathlib.Path, mt: str, entry: dict) -> None:
    """--rows-from: a `generate` file's conversations through the teacher in
    streamed passes of --rows-per-pass rows each and into the cache `fit
    distill targets --text --student-template` writes (distill.cross_plan /
    write_cross: the same rows, masks, dropped ids, buckets and valid/
    split). A teacher larger than RAM reads its weights once per pass
    instead of once per row. Each row is scored without its padding (its
    length is its own) through each layer in turn, so its top-k is exactly
    the one a pass over that row alone writes; the cache pads it to its row
    length with loss weight 0, as every targets cache does. Every row
    computes alone, so the identity's teacher batch is 1 (F87), and the
    identity carries `streamed` (targets.MERGE_KEYS: never merged with a
    resident split).

    RESUME. A part (a split, or a bucket of one) an earlier run finished
    under this identity is not scored again (CrossPlan.done). Every scored
    row is kept under <out>.passes/ by its row_key, so a rerun after a
    kill, with another --rows-per-pass or with rows
    reordered or appended scores only the rows no pass file holds, as long
    as the teacher and any --tuned run are at the same paths (row_key)."""
    from mlx_lm.utils import load_tokenizer

    from vqlab.family import version_stamp as numerics
    from vqlab.fit import targets
    buckets = targets.parse_buckets(a.buckets) if a.buckets else ()
    if buckets and a.seq_len:
        raise SystemExit("FAIL: --buckets gives the row lengths: drop --seq-len")
    a.seq_len = a.seq_len or distill.DEFAULT_SEQ_LEN
    a.student_template = a.student_template or str(mp)
    a.top_k, a.batch_size, a.seed = a.save_topk, 1, None
    plan = distill.cross_plan(a, load_tokenizer(mp), load_tokenizer(pathlib.Path(
        a.student_template)), pathlib.Path(a.rows_from), pathlib.Path(a.out), None,
        {"teacher": str(mp), "seed": None, "chat_wrapped": True, "streamed": True,
         "score_chunk": _chunk(a)}, buckets)
    lengths = [len(r) - 1 for _, r in plan.teacher_rows()]
    if not lengths:
        raise SystemExit(f"FAIL: {a.rows_from} has no conversation to score")
    fixed, cfg = fixed_need(mp, tuned=a.tuned, stream_ple=a.stream_ple)
    n = rows_per_pass(a, entry, lengths, fixed, cfg)
    mem = guard_memory(a, fixed + rows_need(cfg, sorted(lengths)[-n:], top_k=a.save_topk))
    model, tuned = load_model(a, mp, entry)          # the numerics build and --tuned record
    variant = variant_for(mt)
    plan.source.update(numerics=numerics.build(mt, family=entry["family"], model=model,
                                               variant=variant), scorer_variant=variant)
    del model
    if tuned:
        plan.source["tuned"] = tuned
    if not entry["validated"]:
        plan.source["unvalidated"] = True           # rule 5: never a training target
    stamp = {"teacher": str(mp), "numerics": plan.source["numerics"],
             "score_chunk": _chunk(a), "top_k": a.save_topk, "tuned": tuned}
    work = pathlib.Path(a.out).with_name(pathlib.Path(a.out).name + PASSES_SUFFIX)
    if a.check_rows:
        # identity chosen before done(): stamped while a check may still back it
        plan.source["rows_check"] = ROWS_CHECKED
    rows, keys, todo = _rows_to_score(a, plan, stamp, work)
    ids, todo_keys = [rows[i][1] for i in todo], [keys[i] for i in todo]
    checked = check_rows(a, mp, entry, ids, todo_keys, n, work)
    if a.check_rows and not checked and not (checked_passes(work) or _cache_checked(plan)):
        # no check ran, and nothing on disk shows one did: the flag alone
        # never stamps the cache
        print("--check-rows: no pass or cache part carries a passed check; the "
              "cache is written without rows_check", flush=True)
        del plan.source["rows_check"]
        rows, keys, todo = _rows_to_score(a, plan, stamp, work)
        ids, todo_keys = [rows[i][1] for i in todo], [keys[i] for i in todo]
    _score_passes(a, mp, entry, ids[checked:], todo_keys[checked:], n, work)
    store = RowStore(scored_rows(work))
    by_row = {padded.tobytes(): k for (padded, _), k in zip(rows, keys, strict=True)}

    def topk(_start: int, batch: np.ndarray, _k: int):
        """A teacher batch of one padded row -> its scored top-k, padded
        to the row (the transform keeps only its answer span)."""
        idx, top, mass, npos = store.get(by_row[batch[0].tobytes()])
        pad = [(0, batch.shape[1] - idx.shape[0]), (0, 0)]
        return mx.pad(idx, pad)[None], mx.pad(top, pad)[None], mass, npos

    distill.write_cross(a, None, plan, mem, topk)
    if work.exists():
        shutil.rmtree(work)                # every row is in the cache now
    from vqlab.records import provenance
    print(json.dumps({"model": str(mp), "rows_from": a.rows_from, "rows": len(rows),
                      "rows_per_pass": n, "out": a.out, "memory": mem,
                      **provenance.scorer_record(mp, plan.source["numerics"])}), flush=True)


ROWS_CHECKED = "exact"     # a --check-rows cache's rows_check: a shared pass matched alone


def _rows_to_score(a, plan, stamp: dict, work: pathlib.Path
                   ) -> tuple[list[tuple[np.ndarray, list[int]]], list[str], list[int]]:
    """The rows the cache still needs under plan.source's identity (the
    parts done() does not hold), their row_keys, and the indices of the
    distinct ones no pass file under `work` holds yet (printed)."""
    rows = plan.teacher_rows(plan.done(a.top_k))
    keys = [row_key(stamp, r) for _, r in rows]
    held = scored_rows(work)
    # one forward per distinct row: duplicate conversations share a key
    first = {k: i for i, k in reversed(list(enumerate(keys)))}
    todo = sorted(i for k, i in first.items() if k not in held)
    print(f"{len(rows)} rows to cache, {len(rows) - len(todo)} already scored, "
          f"{len(todo)} to score", flush=True)
    return rows, keys, todo


def _cache_checked(plan) -> bool:
    """Whether a part an earlier run finished carries rows_check (its pass
    files are gone once the cache is whole; the part's meta keeps it)."""
    return any((part / topk_cache.META).exists()
               and read_json(part / topk_cache.META).get("rows_check") == ROWS_CHECKED
               for sp in plan.splits for part, *_ in sp.parts)


def rows_per_pass(a, entry: dict, lengths: list[int], fixed: int, cfg: dict) -> int:
    """--rows-per-pass, or by default: 1 for a one-row scorer, else the
    most rows whose dearest pass (the N longest rows together) memory_need
    prices within this machine (its RAM less the guard's headroom, capped
    at the GPU's working set), printed. Pricing the N longest bounds every
    pass of N rows, whichever rows a resume leaves, and grows with N, so a
    binary search finds it. 1 when even one row is over (the guard then
    refuses it, naming the price). More than one row for a one-row scorer
    is refused. `fixed`, `cfg`: fixed_need's, read once by the caller."""
    if a.rows_per_pass:
        if a.rows_per_pass > 1 and not entry.get("multi_row"):
            raise SystemExit(MULTI_ROW_ONLY)
        return a.rows_per_pass
    if not entry.get("multi_row") or not lengths:
        return 1
    room = min(memory.ram_bytes() - memory.HEADROOM_BYTES, memory.gpu_working_set_bytes())
    desc = sorted(lengths, reverse=True)
    lo, hi = 1, len(desc)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        fits = fixed + rows_need(cfg, desc[:mid], top_k=a.save_topk) <= room
        lo, hi = (mid, hi) if fits else (lo, mid - 1)
    print(f"--rows-per-pass {lo}: the most memory_need admits on this machine", flush=True)
    return lo


PASSES_SUFFIX = ".passes"   # <out>.passes/: scored rows' top-k until the cache is whole
PASS_GLOB = "pass_*.safetensors"
PENDING = ".pending.safetensors"   # a --check-rows pass not yet proven: never read


def row_key(stamp: dict, ids: list[int]) -> str:
    """What one row's stored top-k was computed from (sha256): the teacher
    PATH, its numerics build, the chunk, the top-k, the applied --tuned
    record (what was loaded, with the run's path, not the spec that named
    it) and the row's ids. Paths, not content hashes: a row is kept by a
    rerun on the same paths (another machine mounting them identically
    included), and a teacher or run moved elsewhere scores again.
    --stream-ple is left out: it changes when PLE buffers are freed, not
    the arithmetic (its help), so a row scored either way is the same row."""
    h = hashlib.sha256(json.dumps(stamp, sort_keys=True, default=str).encode())
    h.update(np.asarray(ids, np.int64).tobytes())
    return h.hexdigest()


def scored_rows(work: pathlib.Path) -> dict[str, pathlib.Path]:
    """Every row key a finished pass file under `work` holds -> that file
    (a partial file, a killed save, is not read)."""
    held = {}
    for f in sorted(work.glob(PASS_GLOB)) if work.exists() else ():
        if not f.name.endswith((".partial.safetensors", PENDING)):
            for k in json.loads(read_header(f, metadata=True)["__metadata__"]["rows"]):
                held[k] = f
    return held


def _score_passes(a, mp: pathlib.Path, entry: dict, ids: list[list[int]],
                  keys: list[str], n: int, work: pathlib.Path) -> None:
    """`ids` through streamed passes of `n` rows, each pass's top-k written
    to its own file under `work` as it finishes (write_pass), so a kill
    loses at most the pass in flight. Every pass loads the model itself (a
    pass drops every layer it walks); nothing else holds it."""
    work.mkdir(parents=True, exist_ok=True)
    passes = range(0, len(ids), n)
    for p, g in enumerate(passes):
        model = load_model(a, mp, entry)[0]
        print(f"pass {p + 1}/{len(passes)}: {len(ids[g:g + n])} rows", flush=True)
        write_pass(work, keys[g:g + n], row_logits_of(entry, model, ids[g:g + n], a),
                   a.save_topk, _chunk(a), n)
        del model
        gc.collect()


def check_rows(a, mp: pathlib.Path, entry: dict, ids: list[list[int]], keys: list[str],
               n: int, work: pathlib.Path) -> int:
    """--check-rows K on the model itself: k = the least of K, the rows
    still to score (`ids`) and the pass size `n` (what memory_need priced);
    the first k rows through one streamed pass, written as a PENDING pass
    file (scored_rows does not read it), then each row through a pass of
    its own. Only once every row's top-k indices and logprobs from the
    shared pass equal its own pass's exactly is the file renamed into an
    ordinary pass, carrying `checked` in its metadata (checked_passes); a
    mismatch removes it and exits, and a kill leaves only the pending file,
    removed by the next check. The tiny-model tests show the walk is
    row-independent; this shows it for the teacher, its kernels and its
    lengths. Returns how many of `ids` it scored (0: fewer than 2 rows to
    check, so no check ran)."""
    for f in work.glob(f"pass_*{PENDING}") if work.exists() else ():
        f.unlink()                         # a check killed before it finished
    k = min(a.check_rows, len(ids), n)
    if k < 2:
        if a.check_rows:
            print(f"--check-rows: {len(ids)} rows left to score, nothing to check",
                  flush=True)
        return 0
    print(f"--check-rows {k}: {k} rows in one pass, then each alone", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    pending = write_pass(work, keys[:k], row_logits_of(entry, load_model(a, mp, entry)[0],
                                                       ids[:k], a),
                         a.save_topk, _chunk(a), k, checked=True)
    gc.collect()
    shared = RowStore(dict.fromkeys(keys[:k], pending))
    for r, key in enumerate(keys[:k]):
        model = load_model(a, mp, entry)[0]
        (lg,) = row_logits_of(entry, model, [ids[r]], a)
        del model
        idx, top, _, _ = row_topk(lg, mx.logsumexp(lg, axis=-1), a.save_topk, _chunk(a))
        del lg
        s_idx, s_top, _, _ = shared.get(key)
        if not (np.array_equal(np.array(idx), np.array(s_idx))
                and np.array_equal(np.array(top), np.array(s_top))):
            pending.unlink()               # never reused by a one-row rerun
            raise SystemExit(f"FAIL: --check-rows: row {r} ({len(ids[r]) - 1} positions) "
                             f"scored in a pass of {k} differs from its own pass; "
                             "multi-row passes are not exact on this model: pass "
                             "--rows-per-pass 1")
        gc.collect()
        print(f"--check-rows: row {r + 1}/{k} exact", flush=True)
    pending.rename(pending.with_name(pending.name.removesuffix(PENDING) + ".safetensors"))
    return k


def checked_passes(work: pathlib.Path) -> bool:
    """Whether a finished pass file under `work` carries a passed
    --check-rows (check_rows renames one into place only then)."""
    return any(read_header(f, metadata=True)["__metadata__"].get("checked") == "true"
               for f in set(scored_rows(work).values()))


def write_pass(work: pathlib.Path, keys: list[str], logits: Iterator[mx.array],
               top_k: int, chunk: int, n: int, checked: bool = False) -> pathlib.Path:
    """One pass's rows' top-k (row_topk) saved whole as one file named for
    its rows (topk_cache.save_safetensors_atomic): each row's indices and
    logprobs under its own key (no concatenated copy), the row keys, each
    row's captured-mass sum and positions, the pass's --rows-per-pass and
    `checked` in the metadata. A `checked` pass is written PENDING (the
    name scored_rows skips) for check_rows to rename once it has passed.
    Returns the file."""
    arrays, mass, pos = {}, {}, {}
    for k, lg in zip(keys, logits, strict=True):
        i, t, cap, _ = row_topk(lg, mx.logsumexp(lg, axis=-1), top_k, chunk)
        arrays[f"indices.{k}"], arrays[f"logprobs.{k}"] = i, t
        mass[k], pos[k] = float(cap.sum().item()), cap.size
        del lg, cap
    name = hashlib.sha256("".join(keys).encode()).hexdigest()[:24]
    path = work / f"pass_{name}{PENDING if checked else '.safetensors'}"
    topk_cache.save_safetensors_atomic(
        path, arrays,
        {"rows": json.dumps(keys), "mass": json.dumps(mass), "positions": json.dumps(pos),
         "rows_per_pass": str(n), "checked": str(checked).lower()})
    return path


class RowStore:
    """Scored rows read back one pass file at a time: `get(key)` opens the
    file holding the row (closing the one before), so the whole dataset's
    top-k is never held; write_cross asks in plan order, which is pass
    order for the rows one run scored."""

    def __init__(self, where: dict[str, pathlib.Path]) -> None:
        self.where = where
        self.path: pathlib.Path | None = None
        self.tensors: dict[str, mx.array] = {}
        self.meta: dict = {}

    def get(self, key: str) -> tuple[mx.array, mx.array, float, int]:
        """(indices, logprobs, captured-mass sum, positions) of one row:
        what a topk_cache.BatchTopK returns for it."""
        f = self.where[key]
        if f != self.path:
            self.tensors = {}
            self.path, self.tensors = f, mx.load(str(f))
            md = read_header(f, metadata=True)["__metadata__"]
            self.meta = {"mass": json.loads(md["mass"]), "positions": json.loads(md["positions"])}
        return (self.tensors[f"indices.{key}"], self.tensors[f"logprobs.{key}"],
                self.meta["mass"][key], self.meta["positions"][key])


# flags a --rows-from pass refuses: each reads or writes ONE corpus row
ROWS_REFUSE = ("kl_cache", "save_full", "kl_per_position", "route_record", "route_replay")


def score():
    # A 335 GiB teacher streamed through a 96 GB box sits at the edge: MLX's
    # buffer cache holding freed allocations is enough to push it into swap,
    # where the GPU command buffer then times out waiting on paging. Cap the
    # cache so freed layer weights go back to the OS promptly.
    mx.set_cache_limit(2 << 30)
    a = _parser().parse_args()
    if a.route_record and a.route_replay:
        raise SystemExit("FAIL: --route-record and --route-replay are one each per run")
    if a.rows_from:
        bad = [f"--{f.replace('_', '-')}" for f in ROWS_REFUSE if getattr(a, f)]
        if bad:
            raise SystemExit("FAIL: --rows-from writes a targets cache; "
                             + ", ".join(bad) + " read or write one corpus row")
        if not a.save_topk or not a.out:
            raise SystemExit("FAIL: --rows-from writes a targets cache: give --save-topk "
                             "and --out")
    elif (a.student_template or a.buckets or a.seq_len or a.include_capped or a.drop_ids
          or a.rows_per_pass or a.check_rows):
        raise SystemExit("FAIL: --seq-len, --buckets, --student-template, --include-capped, "
                         "--drop-ids, --rows-per-pass and --check-rows shape --rows-from's "
                         "rows; give "
                         "--rows-from")
    if a.check_rows < 0 or a.check_rows == 1:
        raise SystemExit("FAIL: --check-rows: give 0 (no check) or at least 2 rows")
    if a.rows_per_pass < 0:
        raise SystemExit("FAIL: --rows-per-pass: give 0 (the most that fits) or a row count")

    from mlx_lm.utils import load_tokenizer
    mp = pathlib.Path(a.model)
    mt = model_type_of(mp)
    entry = SCORERS[mt]
    if not entry["validated"] and not a.allow_unvalidated:
        raise SystemExit(f"FAIL: the {mt!r} scorer is UNVALIDATED (rule 5: "
                         "it has never reproduced a direct forward). Pass "
                         "--allow-unvalidated to run it anyway; the record "
                         "will be stamped.")
    if a.rows_from:
        from vqlab.fit.vq_train import DistillError
        try:
            _score_rows(a, mp, mt, entry)
        except DistillError as e:
            raise SystemExit(f"FAIL: {e}") from e
        return
    mem = guard_memory(a, memory_need(mp, a.tokens, a.kl_cache, a.save_full, a.tuned,
                                a.stream_ple))
    model, tuned = load_model(a, mp, entry)
    probe = None
    if a.route_record or a.route_replay:
        probe = routing.Probe(
            mode=routing.Mode.RECORD if a.route_record else routing.Mode.REPLAY,
            weights=routing.Weights(a.route_weights),
            routes=routing.load_routes(a.route_replay) if a.route_replay else {})
        print(f"[route probe] {probe.mode.value}: "
              f"{routing.install(model, probe)} MoE blocks", flush=True)
    tok = load_tokenizer(mp)
    ids = clamps.corpus_ids(tok, a.corpus, a.tokens)

    # THE NUMERICS BUILD (F194), resolved and checked BEFORE the forward: a
    # cache made by another mlx / mlx-lm / arch file / scorer variant is
    # refused before the first GPU minute, not after the last.
    from vqlab.family import version_stamp as numerics
    variant = variant_for(mt)
    build = numerics.build(mt, family=entry["family"], model=model, variant=variant)
    build_check = None
    if a.kl_cache:
        cmeta = pathlib.Path(a.kl_cache) / "meta.json"
        build_check = numerics.check_cache(
            json.loads(cmeta.read_text()) if cmeta.exists() else {}, build,
            allow=a.allow_build_mismatch)

    logits = next(row_logits_of(entry, model, [ids], a))
    if probe is not None and a.route_replay:
        probe.check_consumed()
    if probe is not None and a.route_record:
        probe.save(a.route_record, {"model": str(mp), "corpus": a.corpus,
                                    "tokens": str(len(ids) - 1),
                                    "chunk": str(_chunk(a))})
    lse = mx.logsumexp(logits, axis=-1)
    ppl = ppl_of(logits, ids, lse)
    rec = {"model": str(mp), "corpus": a.corpus,
           "tokens": len(ids) - 1, "ppl": round(ppl, 6)}
    if variant:
        rec["scorer_variant"] = variant
    if probe is not None:
        rec["route_probe"] = {"record": a.route_record, "replay": a.route_replay,
                              "weights": a.route_weights if a.route_replay else None}
    rec["memory"] = mem
    # what the price above assumed: a streamed PLE leaves its tables out
    rec["memory_budget"] = {"stream_ple": bool(a.stream_ple),
                            "lazy_over_gb": a.lazy_over_gb}
    if tuned:
        rec["tuned"] = tuned
    if build_check is not None:
        rec["numerics_check"] = build_check
    if not entry["validated"]:
        rec["unvalidated"] = True           # rule 5: never enters a ladder

    if a.kl_cache:
        cd = pathlib.Path(a.kl_cache)
        rec["kl_cache"] = numerics.cache_identity(cd)
        cache_tok = mx.load(str(cd / "tokens.safetensors"))["tokens"][0]
        if cache_tok.tolist() != ids:
            raise SystemExit("FAIL: token ids differ from the cache — the "
                             "KL would compare different positions. Same "
                             "corpus, same --tokens, same tokenizer required.")
        full_f = cd / FULL_CACHE
        kl_top = None
        if full_f.exists():
            # FULL-VOCABULARY KL (paper v5). Exact KL(teacher || student)
            # summed over all V tokens, fp32 end to end. Blocked over
            # positions so the teacher [S,V] and the student's normalized
            # logprobs are never both resident whole. Also reports the
            # top-64 truncated KL on the SAME positions, so the new
            # instrument can be checked against the old one directly.
            # CPU STREAM (Metal rule IV). The cache is 12 GB and loads lazily;
            # evaluated on the GPU, its disk read lands inside a command buffer
            # and the watchdog kills it (first overnight run, 2026-09-24 02:38).
            # The model forward already ran on the GPU; this is only the
            # per-position KL arithmetic, cheap on CPU.
            mx.eval(logits, lse)
            _cpu = mx.stream(mx.cpu)
            _cpu.__enter__()
            t_full = mx.load(str(full_f))["logprobs"][0]    # [S, V] fp32
            S_ = t_full.shape[0]
            kls, kltops, agrees = [], [], []
            BLK = 1024
            for b0 in range(0, S_, BLK):
                b1 = min(b0 + BLK, S_)
                tl = t_full[b0:b1].astype(mx.float32)
                sl = logits[b0:b1].astype(mx.float32) - lse[b0:b1, None]
                pt = mx.exp(tl)
                kls.append(mx.sum(pt * (tl - sl), axis=-1))
                ti = mx.argpartition(-tl, kth=63, axis=-1)[:, :64]
                tt = mx.take_along_axis(tl, ti, axis=-1)
                st = mx.take_along_axis(sl, ti, axis=-1)
                kltops.append(mx.sum(mx.exp(tt) * (tt - st), axis=-1))
                # teacher argmax taken EXPLICITLY, never from index order
                agrees.append((mx.argmax(sl, axis=-1) ==
                               mx.argmax(tl, axis=-1)).astype(mx.float32))
                mx.eval(kls[-1], kltops[-1], agrees[-1])
            kl = mx.concatenate(kls)
            kl_top = mx.concatenate(kltops)
            top1 = mx.mean(mx.concatenate(agrees))
            mass = mx.array(1.0)
            mx.eval(kl, kl_top, top1)
            _cpu.__exit__(None, None, None)
        else:
            t = mx.load(str(cd / "teacher_topk.safetensors"))
            t_idx = t["indices"][0].astype(mx.int64)          # [S, k]
            t_lp = t["logprobs"][0].astype(mx.float32)        # [S, k]
            s_lp_all = logits - lse[:, None]
            s_lp = mx.take_along_axis(s_lp_all, t_idx, axis=-1)
            # truncated KL(teacher || student) over the teacher's top-k
            kl = mx.sum(mx.exp(t_lp) * (t_lp - s_lp), axis=-1)
            top1 = mx.mean(
                (mx.argmax(s_lp_all, axis=-1) == t_idx[:, 0]).astype(mx.float32))
            mass = mx.mean(mx.sum(mx.exp(t_lp), axis=-1))
        # ERROR BARS, because a KL mean without one cannot answer the only
        # question anyone asks of it: is this rung DIFFERENT from that rung.
        # The 2026-09-16 Flash-3.2 sweep had four arms inside 3 mnats of each
        # other and no way to say whether that meant anything (F116); F51
        # asked for this and it never got built. Positions are the sample:
        # S of them, so the standard error of the mean is sd/sqrt(S). They are
        # not independent -- adjacent tokens share context -- so this is a
        # LOWER BOUND on the true uncertainty, and it is reported as such.
        n_pos = int(kl.size)
        kl_mn = kl * 1000.0
        mean_mn = float(mx.mean(kl_mn).item())
        sd_mn = float(mx.sqrt(mx.var(kl_mn, ddof=1)).item())
        sem = sd_mn / math.sqrt(n_pos)
        if getattr(a, "kl_per_position", None):
            # EXPORT THE PER-POSITION KL. Two rungs scored against the same
            # cache see the SAME positions and the SAME teacher, so their
            # comparison is PAIRED -- and a paired test cancels the
            # position-to-position variance that dominates this SEM. Without
            # this array the only available test is the unpaired one, which
            # on a 10 mnat difference between arms whose own spreads are
            # ~3 mnat cannot resolve what a paired test resolves easily.
            mx.eval(kl_mn)
            arrs = {"kl_millinats": kl_mn}
            if kl_top is not None:
                arrs["kl_top64_millinats"] = kl_top * 1000.0
            mx.save_safetensors(a.kl_per_position, arrs)
        rec.update(mean_kl_millinats=round(mean_mn, 4),
                   kl_sem_millinats=round(sem, 4),
                   kl_ci95_millinats=[round(mean_mn - 1.96 * sem, 4),
                                      round(mean_mn + 1.96 * sem, 4)],
                   kl_sd_millinats=round(sd_mn, 4),
                   kl_positions=n_pos,
                   kl_sem_note="sd/sqrt(n) over positions; positions are "
                               "correlated, so this UNDERSTATES the true "
                               "uncertainty",
                   top1_agreement=round(float(top1.item()), 4),
                   captured_mass=round(float(mass.item()), 4),
                   kl_support="full_vocab" if kl_top is not None else "topk")
        if kl_top is not None:
            rec["mean_kl_top64_millinats"] = round(
                float(mx.mean(kl_top).item()) * 1000.0, 4)
    if a.stream_ple:
        from vqlab.core.source import ple_stream as _ps
        st = _ps.STATS
        print(f"[ple_stream] {st['calls']} calls, {st['rows']} rows, "
              f"{st['secs']:.1f}s in the gather", flush=True)
    from vqlab.records import provenance
    rec.update(provenance.scorer_record(mp, build))   # what this number is a number OF
    print(json.dumps(rec), flush=True)
    if a.kl_cache and getattr(a, "kl_per_position", None):
        # The array's MANIFEST: rung, artifact fingerprint, cache identity and
        # numerics build travel beside it, so kl-pair verifies a pairing from
        # these instead of trusting two file names (kl-ladder rewrites this
        # file with the same record plus its own bookkeeping).
        side = pathlib.Path(a.kl_per_position + ".json")
        side.write_text(json.dumps(rec))

    if a.save_topk:
        C_ = _chunk(a)
        outd = pathlib.Path(a.out or (mp.name + "_topk"))
        outd.mkdir(parents=True, exist_ok=True)
        idx, top, cap, full_c = row_topk(logits, lse, a.save_topk, C_, a.save_full)
        captured = float(cap.mean())
        mx.save_safetensors(str(outd / "teacher_topk.safetensors"),
                            {"indices": idx[None], "logprobs": top[None]})
        if a.save_full:
            del logits                               # the chunks hold all it is still needed for
            full = mx.concatenate(full_c, axis=0)[None]
            del full_c
            mx.save_safetensors(str(outd / "teacher_full.safetensors"),
                                {"logprobs": full})
            del full
        mx.save_safetensors(str(outd / "tokens.safetensors"),
                            {"tokens": mx.array([ids])})
        # CURRENT kl_damage SCHEMA, not the 2026-08 one. The pre-existing
        # flashnext cache was written with {model, tokens} and kl_damage
        # reads {teacher, seq_len, num_samples, batch_size}; it therefore
        # could not be read at all without a shim, and the shim was deleted
        # in a disk cleanup (F51, and it cost an hour on 2026-09-16). Write
        # what the reader wants, and keep the old keys as aliases so nothing
        # that consumed the old format breaks.
        # teacher_ppl is the whole point of storing this: a ppl ladder is
        # only ordered correctly while every rung sits on the SAME SIDE of
        # the teacher, and quantization damage can push a student BELOW bf16
        # on finite text -- at which point "lower ppl" and "closer to the
        # teacher" point opposite ways and the ranking inverts (F125: 8 of 9
        # cells predicted by this one comparison). The number was always
        # printed here and never kept, so the test needed a build log.
        (outd / "meta.json").write_text(json.dumps(
            {"teacher": str(mp), "corpus": a.corpus, "top_k": a.save_topk,
             "num_samples": 1, "seq_len": len(ids) - 1, "batch_size": 1,
             "chunk": C_, "streamed": True, "teacher_ppl": round(ppl, 6),
             "model": str(mp), "tokens": len(ids),
             "captured_mass": round(captured, 6),
             "full_vocab": bool(a.save_full),
             "scorer_variant": variant,
             "numerics": build,
             "teacher_measured": rec["measured"]}, indent=1))
        print(f"top-{a.save_topk} cache -> {outd}  captured_mass "
              f"{captured:.4f}", flush=True)


if __name__ == "__main__":
    main()
