"""The memory pricing primitives every stage's estimate is built from.

WHY. Five estimators (targets, selfgen, distill_train, stream_score, score
kl) each priced weights, logits and KV caches with their own constants, and
two `LOGIT_COPIES` meant different things. The shared pieces live here; each
stage composes its own peak from them (its formula, its measured seeds) and
`core/box/memory.guard` refuses what does not fit. `mem_budget.py` beside it
is the other half: how much of a layer a streamed pass may evaluate eagerly.
"""
from __future__ import annotations

from collections.abc import Sequence

from vqlab.core.artifacts.artifact import moe_layout, text_config
from vqlab.core.source import topk_cache

FP32_BYTES = 4
BF16_BYTES = 2
KV_DTYPE_BYTES = BF16_BYTES          # KV cache and conv state in the bf16 activations' dtype
RECURRENT_STATE_BYTES = FP32_BYTES   # mlx-lm keeps the gated-delta state in fp32
TOKEN_ID_BYTES = 4                   # an mx.array of python ints is int32
PLE_ID_COPIES = 2                    # qwen4_exp: a row's ids and its EOS-padded n-gram history
KV_STEP = 256                        # tokens: mlx-lm's KV caches grow in steps of this many
# a top-k forward's fp32 position-slice work (topk_cache._batch_topk), all
# alive at the slice's eval beside the batch's bf16 logits: the fp32 cast,
# its logprobs, their negation and argpartition's index array of the same
# size (2 until 2026-10-29, which left two out)
TOPK_SLICE_COPIES = 4
# bf16 [tokens, MLP width] arrays a top-k forward holds beside its logits
# (the last layer's activations, still in MLX's buffer cache when the head
# writes the logits): set by the 27B dense teacher's targets pass at 32768
# tokens x 1 row, priced 67.9 GiB with no such term and TOPK_SLICE_COPIES 2,
# measured 71.6 and swapped a 96 GB box (2026-10-24). The two slice copies
# left out explain 0.95 GiB of the 3.7; the rest is 0.79 of a copy of the
# MLP width (5120 + 3 x 17408) over 32768 tokens, rounded up to one
FORWARD_MLP_COPIES = 1


ADAM_MOMENTS = 2                     # Adam's m and v, each in its master's dtype
# full-vocabulary arrays a training head holds per position under the
# tempered loss: its logits and their gradient, both in the model dtype
# (topk_kl_tempered gathers the top-k before its fp32 cast; --loss rest
# casts the whole row and is priced by its own REST_LOGIT_COPIES)
HEAD_LOGIT_COPIES = 2


def adam_param_bytes(n_params: int, storage_bytes: int, in_weights: bool) -> int:
    """Resident bytes of `n_params` parameters trained by fit distill's Adam
    (distill_train: fp32 masters): the master, Adam's two fp32 moments,
    adam_step's fp32 output tree, the gradient in the storage dtype
    (`storage_bytes` per element), and the stored copy itself unless the
    weights already count it (`in_weights`: an artifact tensor, not a new
    adapter)."""
    per = FP32_BYTES * (2 + ADAM_MOMENTS) + storage_bytes
    return n_params * (per + (0 if in_weights else storage_bytes))


def logits_bytes(positions: int, vocab: int, dtype_bytes: int = FP32_BYTES,
                 copies: int = 1) -> int:
    """`copies` full-vocabulary arrays over `positions` positions."""
    return copies * positions * vocab * dtype_bytes


def topk_forward_bytes(weights_bytes: int, batch_size: int, seq_len: int, vocab: int,
                       cfg: dict, chunk: int = 0) -> int:
    """A batched top-k forward's peak (the targets pass over its teacher,
    score kl over its student: the same forward over the same rows): the
    weights, one forward's bf16 logits, its MLP activations beside them
    (FORWARD_MLP_COPIES of `mlp_width`, `cfg` a config.json dict) and
    topk_cache's fp32 position slices (POSITION_SLICE x vocab,
    TOPK_SLICE_COPIES). With `chunk` > 0 (a prefill, topk_cache._batch_topk)
    one forward is `chunk` positions, plus the cache at the whole row's
    length (`batch_cache_bytes`: KV and a hybrid's recurrent state)."""
    step = min(chunk, seq_len) if chunk else seq_len
    tokens = batch_size * step
    held = batch_cache_bytes(cfg, [seq_len] * batch_size) if chunk else 0
    return (weights_bytes + held + logits_bytes(tokens, vocab, BF16_BYTES)
            + FORWARD_MLP_COPIES * tokens * mlp_width(cfg) * BF16_BYTES
            + logits_bytes(batch_size * min(step, topk_cache.POSITION_SLICE), vocab,
                           copies=TOPK_SLICE_COPIES))


# fp32 [heads, T, T] arrays one full-attention layer holds under a gradient
# transform, where mx.fast sdpa falls back to the materialized path
# (vq_train.traced_forward): the scores, their softmax, and its gradient
ATTN_SCORE_COPIES = 3


def attention_scores_bytes(cfg: dict, rows: int, seq: int, layers_live: int = 1,
                           copies: float = ATTN_SCORE_COPIES, queries: int = 0) -> int:
    """The materialized attention of `layers_live` full-attention layers
    over `rows` rows of `seq` positions: rows x heads x queries x seq fp32,
    `copies` times, `queries` the query rows alive at once (0: all seq of
    them; a query chunk under `--attn-chunk`). Quadratic in seq when whole:
    past a few thousand tokens it is the largest single term of a step."""
    heads = text_config(cfg)["num_attention_heads"]
    return int(copies * layers_live * rows * heads * (queries or seq) * seq * FP32_BYTES)


# fp32 [Hv, Dk + Dv] arrays per token a whole-sequence gated-delta scan's
# backward keeps that a segmented one (fit/vq_train.segmented_scan) does
# not: measured by `python -m vqlab.selftest.chunk_bytes` on a PLAIN fp32
# 35B-shaped linear-attention layer (Hv 32, Dk = Dv = 128, random weights,
# no VQ, the CPU) under the training graph, 822 KiB a token whole and 515
# segmented at 128 (2026-10-25): 307 KiB = ~10 copies. The GPU A/B on the
# real artifact (a 128 GB box, VQ-3.4 35B, resident) then measured NO saving at 4096 or
# 8192 tokens: a per-segment mx.checkpoint let mlx schedule every segment's
# recompute at once. With the segments chained (segmented_scan, 2026-11-01)
# the GPU measured, on a bf16 35B-shaped hybrid layer pair streamed with its
# linear attention adapted, 18.16 GiB whole against 4.77 at segment 512 at
# 16384 tokens: 885 KiB a token = 27.6 copies, floored
SCAN_SAVED_COPIES = 27


def scan_bytes_per_token(cfg: dict) -> int:
    """Bytes per token per linear-attention layer that segmenting the scan
    saves (SCAN_SAVED_COPIES); 0 for a model without linear attention."""
    t = text_config(cfg)
    if "linear_num_value_heads" not in t:
        return 0
    width = t["linear_num_value_heads"] * (t["linear_key_head_dim"]
                                           + t["linear_value_head_dim"])
    return SCAN_SAVED_COPIES * width * FP32_BYTES


# fp32 [per-token MLP width] arrays per token a whole-row MLP / MoE's
# backward keeps that a position-chunked one (fit/vq_train.chunked_mlp)
# does not, the width being every routed expert's input and three
# projections plus the shared expert's: measured by `python -m
# vqlab.selftest.chunk_bytes` on a PLAIN fp32 35B-shaped MoE block (top-8 of
# 512-wide experts, a 512-wide shared expert, random weights, no VQ, the
# CPU) under the training graph, 465 KiB a token whole and 24 chunked at
# 128 (2026-10-25): 441 KiB = ~3.5 copies of its 126 KiB width, floored.
# Chunking adds a fixed cost the per-token term does not: one fp32 copy of
# the block's trainable parameters (the running gradient sum) and one
# chunk's parameter gradient. A GPU A/B on a real artifact is owed before
# it is trusted
MLP_SAVED_COPIES = 3


def mlp_bytes_per_token(cfg: dict) -> int:
    """Bytes per token per layer that chunking the MLP / MoE saves
    (MLP_SAVED_COPIES of its fp32 `mlp_width`)."""
    return MLP_SAVED_COPIES * mlp_width(cfg) * FP32_BYTES


def mlp_width(cfg: dict) -> int:
    """Elements per token one MLP / MoE layer's activations span: a dense
    MLP's input and three projections, or each of the top-k experts' plus
    the shared expert's."""
    t = text_config(cfg)
    h = t["hidden_size"]
    moe = moe_layout(t)
    if moe is None:
        width = h + 3 * t["intermediate_size"]
    else:
        width = moe.top_k * (h + 3 * moe.intermediate)
        if moe.shared_intermediate:
            width += h + 3 * moe.shared_intermediate
    return width


def hidden_bytes_per_token(cfg: dict) -> int:
    """Bytes one position of the residual stream holds between layers: the
    hidden size times the hyper-connection streams (qwen4_exp `hc_count`
    tiles it, glm5_next / deepseek_v4 `hc_mult` broadcast it, mistral5's
    wide residual has `num_residuals`; 1 without), in the activations' dtype."""
    t = text_config(cfg)
    streams = t.get("hc_count") or t.get("hc_mult") or t.get("num_residuals") or 1
    return t["hidden_size"] * streams * KV_DTYPE_BYTES


def row_ids_bytes_per_token(cfg: dict) -> int:
    """Bytes a streamed row's token ids hold per position through the
    whole layer walk: qwen4_exp's PLE layers read each row's ids and its
    n-gram history at every PLE layer (PLE_ID_COPIES int32 arrays),
    deepseek_v4's hash-routed layers (`num_hash_layers`) its ids alone; a
    family that reads ids only at the embedding holds none."""
    t = text_config(cfg)
    if t.get("ple_layer_ids"):
        return PLE_ID_COPIES * TOKEN_ID_BYTES
    return TOKEN_ID_BYTES if t.get("num_hash_layers") else 0


def full_attention_layers(cfg: dict) -> int:
    """Decoder layers holding a KV cache that grows with the sequence: all of
    them, except a hybrid's linear-attention layers (`layer_types`, or every
    `full_attention_interval`-th layer full as qwen3_5 builds it). A
    sliding-window layer counts as full (its cache is bounded, so this
    overstates it). `cfg` is a config.json dict (a VLM's text_config is used)."""
    t = text_config(cfg)
    n = t["num_hidden_layers"]
    if t.get("layer_types"):
        return sum(k != "linear_attention" for k in t["layer_types"][:n])
    if t.get("full_attention_interval"):
        return n // t["full_attention_interval"]
    return n


def kv_bytes_per_token(cfg: dict) -> int:
    """KV-cache bytes one token of one sequence adds: keys and values over
    the full-attention layers, in the activations' dtype. mistral5 caches its
    indexer's key (`dsa`, one head) beside each attention key."""
    t = text_config(cfg)
    heads = t["num_attention_heads"]
    head_dim = t.get("head_dim") or t["hidden_size"] // heads
    kv_heads = t.get("num_key_value_heads") or heads
    width = 2 * kv_heads * head_dim + (t.get("dsa") or {}).get("head_dim", 0)
    return full_attention_layers(t) * width * KV_DTYPE_BYTES


def recurrent_bytes_per_sequence(cfg: dict) -> int:
    """A hybrid's fixed per-sequence state over its linear-attention layers:
    the conv window (activations' dtype) and the gated-delta state, fp32
    [value heads, key dim, value dim] (mlx-lm's ArraysCache; mistral5 keeps
    the same pair, sized by its `gdp`, a key per Householder factor). 0
    otherwise."""
    t = text_config(cfg)
    linear = t["num_hidden_layers"] - full_attention_layers(t)
    gdp = t.get("gdp")
    if not linear or not (gdp or "linear_num_value_heads" in t):
        return 0
    if gdp:
        kd, vd, vh = gdp["qk_head_dim"], gdp["v_head_dim"], gdp["n_v_heads"]
        conv_dim = vh * (kd + gdp["num_householder"] * (kd + vd))
        window = gdp["conv_kernel_size"]
    else:
        kd, vd = t["linear_key_head_dim"], t["linear_value_head_dim"]
        vh = t["linear_num_value_heads"]
        conv_dim = 2 * t["linear_num_key_heads"] * kd + vh * vd
        window = t.get("linear_conv_kernel_dim", 4)
    conv = (window - 1) * conv_dim * KV_DTYPE_BYTES
    return linear * (conv + vh * kd * vd * RECURRENT_STATE_BYTES)


def cache_bytes(cfg: dict, sequences: int, tokens: int) -> int:
    """The KV cache of `sequences` sequences of `tokens` tokens each, plus
    their recurrent state."""
    return sequences * (tokens * kv_bytes_per_token(cfg) + recurrent_bytes_per_sequence(cfg))


def batch_cache_bytes(cfg: dict, lengths: Sequence[int]) -> int:
    """mlx-lm's batched cache (BatchKVCache) holding sequences of `lengths`
    tokens: every row is left-padded to the LONGEST one and the capacity
    grows in KV_STEP steps, so it is len(lengths) rows of the longest
    length rounded up, plus each sequence's recurrent state. 0 for none."""
    if not lengths:
        return 0
    padded = -(-max(lengths) // KV_STEP) * KV_STEP
    return cache_bytes(cfg, len(lengths), padded)


def held_cache_bytes(cfg: dict, lengths: Sequence[int]) -> int:
    """Caches extracted from a batch and held apart (a deferred runaway
    answer waiting for its own generator): each its own one-row cache of its
    length rounded up to KV_STEP, no row padded to another's."""
    return sum(batch_cache_bytes(cfg, [n]) for n in lengths)
