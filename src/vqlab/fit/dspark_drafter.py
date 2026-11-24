"""The DSpark block drafter of a qwen3_5_moe trunk, as VQ Lab trains it.

The serving contract is knurlogic's (docs/design/qwen-dspark.md section 2;
the reference forward is DeepSeek's heads/deepseek_v4_dspark.py), with
qwen3_5_moe-shaped stages. The bytes live in the `vqlab mtp-dspark-init`
sidecar layout (build/dspark_sidecar.py owns the key names, shapes and
metadata, `dspark_window` and the target layers included; this module only
fills them):

    main_h   the OUTPUT of each trunk layer in dspark_target_layer_ids,
             concatenated: [S, n * D] per committed position (any n)
    main_x   main_norm(main_proj(main_h))           stage 0's, shared; with
             dspark_target_norm each target's D-slice of main_h first
             goes through its own target_norms.<i> RMSNorm
    window   per stage, k_norm(k_proj(main_x)) roped at its position and
             v_proj(main_x): the last `dspark_window` committed positions
    block    [t, noise x (K-1)] (t the token at p+1, p the last committed
             position), embedded with the trunk's table; each stage is a
             full-attention layer in the trunk's own Attention class (q_proj
             gate half, q/k norms, the trunk's RoPE) plus a dense SwiGLU, its
             queries (roped p+1..p+K) attending to the window AND the whole
             block, no causal mask inside it
    logits   lm_head(norm(x))[k] + markov_w2(markov_w1(id_k)), id_0 = t and
             id_{k+1} the token drafted at k (teacher-forced in training)
    conf     confidence_head.proj([x, markov_w1(id_k)]) per drafted position

Training and eval run a GROUP of anchors per forward: one shared slice of
context keys (the union of the group's windows, computed once per stage)
and every anchor's block, all flattened into one [G*K, L + G*K] attention
whose mask (`context_mask`) gives each query its own window and its own
block only. A 4096 window costs one slice of ~G + 4096 keys per group, not
G copies of it. fit/dspark_qwen3.py's published head runs the same
attention with its own window rule.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Protocol, cast, runtime_checkable

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.core.source.topk_cache import topk_kl
from vqlab.fit.distill_train import save_tensors
from vqlab.mtp import dspark_sidecar

# ---- what knurlogic's Qwen DSpark head MUST agree on (it does not exist yet;
# tests/test_dspark_drafter.py::test_parity_with_knurlogic runs both forwards
# once it does). Change one only together with the serving head.
# The window is `dspark_window` (default dspark_sidecar.DEFAULT_WINDOW): a
# block query sees the committed positions p-W+1..p, the same set at every
# block depth (DeepSeek's DSparkCache window).
# The window's keys/values project main_x DIRECTLY (no input_layernorm), as
# DeepSeek's main_kv projects main_x with wkv; the block's go through the
# stage's input_layernorm first, as a trunk layer's do.
WINDOW_SKIPS_INPUT_NORM = True
# RoPE: the trunk's own full-attention rope module (partial rotary, its
# theta), window keys at their absolute positions, the block at p+1..p+K.
# --------------------------------------------------------------------------

DEPTH_DECAY = 0.8      # loss weight of depth k is DEPTH_DECAY**k (an early miss ends the run)
TOP_K = 64             # the trunk's soft targets per position (plan: top-64)


@dataclass(frozen=True)
class Spec:
    """The drafter's shape, read off a sidecar's `__metadata__`."""
    block_size: int
    target_layers: tuple[int, ...]
    rank: int
    noise_id: int
    intermediate: int
    n_stages: int
    window: int
    target_norm: bool = False

    @classmethod
    def of(cls, meta: Mapping[str, str]) -> Spec:
        """A key added after sidecars were written reads as its default when
        absent (`dspark_window`, `dspark_target_norm` off)."""
        return cls(int(meta["dspark_block_size"]),
                   tuple(json.loads(meta["dspark_target_layer_ids"])),
                   int(meta["dspark_markov_rank"]), int(meta["dspark_noise_token_id"]),
                   int(meta["dspark_intermediate_size"]), int(meta["dspark_num_stages"]),
                   int(meta.get("dspark_window", dspark_sidecar.DEFAULT_WINDOW)),
                   meta.get("dspark_target_norm") == "true")


class Trunk(NamedTuple):
    """The frozen trunk's pieces a drafter uses (never its parameters)."""
    text: nn.Module            # the text model (mlx-lm TextModel: .model, .args, lm_head)

    @classmethod
    def of(cls, model: nn.Module) -> Trunk:
        return cls(cast(nn.Module, getattr(model, "language_model", model)))

    @property
    def core(self) -> nn.Module:
        return self.text.model

    @property
    def args(self):  # the arch's TextModelArgs
        return self.text.args

    def attention_class(self) -> type:
        """The class of the trunk's first full-attention layer's attention."""
        return type(next(lay for lay in self.core.layers if not lay.is_linear).self_attn)

    def embed(self, ids: mx.array) -> mx.array:
        return self.core.embed_tokens(ids)

    def head(self, h: mx.array) -> mx.array:
        if getattr(self.args, "tie_word_embeddings", False):
            return self.core.embed_tokens.as_linear(h)
        return self.text.lm_head(h)

    def capture_paths(self, targets: tuple[int, ...]) -> list[str]:
        """Where each target layer's OUTPUT is captured (mtp/capture.py): the
        next layer's input, the last layer's is the final norm's."""
        n = self.args.num_hidden_layers
        return [f"layers.{i + 1}" if i + 1 < n else "norm" for i in targets]


class Markov(nn.Module):
    def __init__(self, vocab: int, rank: int) -> None:
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab, rank)
        self.markov_w2 = nn.Linear(rank, vocab, bias=False)

    def bias(self, prev: mx.array) -> tuple[mx.array, mx.array]:
        """prev ids -> (fp32 logit bias [..., V], embedding [..., R])."""
        e = self.markov_w1(prev.astype(mx.int32))
        return self.markov_w2(e).astype(mx.float32), e


class Confidence(nn.Module):
    def __init__(self, n: int, bias: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(n, 1, bias=bias)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------- attention

def context_mask(anchors: mx.array, start: int, length: int, window: int, block: int,
                 per_query: bool = False) -> mx.array:
    """The [G*K, L + G*K] mask (True = attend) of a group's flattened
    attention: query (g, k) sees context position j (start <= j < start+L)
    iff j <= p_g and j > p_g - window (+ 1 + k with `per_query`, the DFlash
    rule: the window ends `window` tokens before the QUERY's own position),
    and every key of its own block, none of another anchor's."""
    kv = start + mx.arange(length)[None, None, :]
    p = anchors[:, None, None]
    lower = p - window
    if per_query:
        lower = lower + 1 + mx.arange(block)[None, :, None]
    ctx = (kv <= p) & (kv > lower)
    G = anchors.shape[0]
    own = (mx.arange(G * block) // block)[None, None, :] == mx.arange(G)[:, None, None]
    ctx = mx.broadcast_to(ctx, (G, block, length))
    own = mx.broadcast_to(own, (G, block, G * block))
    return mx.concatenate([ctx, own], axis=-1).reshape(G * block, length + G * block)


def heads(x: mx.array, proj: Callable, norm: Callable, head_dim: int) -> mx.array:
    """[B, L, D] -> [B, heads, L, head_dim] through one projection + norm."""
    B, L, _ = x.shape
    return norm(proj(x).reshape(B, L, -1, head_dim)).transpose(0, 2, 1, 3)


def _same(t: mx.array) -> mx.array:
    return t


class Ctx(NamedTuple):
    """One layer's context keys and values, [kv, L, hd], positions start.."""
    keys: mx.array
    values: mx.array


def context_kv(attn: nn.Module, rope: Callable, ctx: mx.array, start: int) -> Ctx:
    """The context slice [1, L, D] through attn's k/v projections and k_norm,
    keys roped at their absolute positions."""
    hd = attn.head_dim
    k = rope(heads(ctx, attn.k_proj, attn.k_norm, hd), offset=start)
    return Ctx(k[0], heads(ctx, attn.v_proj, _same, hd)[0])


def attend(attn: nn.Module, rope: Callable, x: mx.array, kv: Ctx, mask: mx.array,
           pos: mx.array) -> mx.array:
    """Every anchor's block x [G, K, D] (positions pos..pos+K-1, [G]) against
    the shared context `kv` and its own block, through `mask`
    (context_mask): q/k norms before RoPE and the q_proj output gate when
    the projection carries one, as the trunk's Attention does."""
    G, K, _ = x.shape
    H, hd = attn.num_attention_heads, attn.head_dim
    q = attn.q_proj(x).reshape(G, K, H, -1)
    gated = q.shape[-1] == 2 * hd
    if gated:
        q, gate = mx.split(q, 2, axis=-1)
    q = rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=pos)
    kb = rope(heads(x, attn.k_proj, attn.k_norm, hd), offset=pos)
    vb = heads(x, attn.v_proj, _same, hd)

    def flat(t: mx.array) -> mx.array:   # [G, h, K, hd] -> [1, h, G*K, hd]
        return t.transpose(1, 0, 2, 3).reshape(1, t.shape[1], G * K, hd)
    keys = mx.concatenate([kv.keys[None].astype(kb.dtype), flat(kb)], axis=2)
    values = mx.concatenate([kv.values[None].astype(vb.dtype), flat(vb)], axis=2)
    o = mx.fast.scaled_dot_product_attention(flat(q), keys, values, scale=attn.scale,
                                             mask=mask[None, None])
    o = o.reshape(H, G, K, hd).transpose(1, 2, 0, 3).reshape(G, K, H * hd)
    return attn.o_proj(o * mx.sigmoid(gate.reshape(G, K, -1)) if gated else o)


def greedy_markov(base: mx.array, markov: Markov, first: mx.array) -> mx.array:
    """The serving draft at temperature 0: block base logits [G, K, V] plus
    the Markov bias chained on the drafter's own picks -> [G, K] ids."""
    prev, out = first.astype(mx.int32), []
    for k in range(base.shape[1]):
        bias, _ = markov.bias(prev)
        prev = mx.argmax(base[:, k].astype(mx.float32) + bias, axis=-1).astype(mx.int32)
        out.append(prev)
    return mx.stack(out, axis=1)


def block_ids(first: mx.array, block: int, fill: int) -> mx.array:
    """[G] tokens at p+1 -> the block's input ids [G, K]: [t, fill, ...]."""
    G = first.shape[0]
    return mx.concatenate([first[:, None].astype(mx.int32),
                           mx.full((G, block - 1), fill, dtype=mx.int32)], axis=1)


class Batch(NamedTuple):
    """One anchor group of one row, every array on the row's own positions."""
    main_h: mx.array      # [L, n*D] trunk captures at positions start..
    start: int
    anchors: mx.array     # [G] int32
    first: mx.array       # [G] the token at p+1
    prev: mx.array        # [G, K] teacher-forced id_k = token at p+1+k
    t_idx: mx.array       # [G, K, top_k] trunk top-k at position p+1+k
    t_lp: mx.array
    valid: mx.array       # [G, K] float32


class BlockDrafter(Protocol):
    """A drafter eval scores an anchor group at a time: its shape and its
    greedy block draft."""
    block_size: int
    target_layers: tuple[int, ...]
    window: int

    def draft(self, trunk: Trunk, b: Batch) -> mx.array: ...


@runtime_checkable
class RowDrafter(Protocol):
    """A drafter eval scores a whole row at a time (its context is every
    earlier position, not a window): fit/dspark_mtp.py."""
    block_size: int
    target_layers: tuple[int, ...]

    def draft_row(self, trunk: Trunk, main_h: mx.array, ids: np.ndarray,
                  anchors: np.ndarray) -> mx.array: ...


Scored = BlockDrafter | RowDrafter      # what `fit dspark eval` scores


# ---------------------------------------------------------------- the drafter

class Stage(nn.Module):
    """One drafter stage: the trunk's attention + a dense SwiGLU; the first
    also reads main_h, the last also drafts (dspark_sidecar's layout)."""

    def __init__(self, args, attn_cls: type, spec: Spec, stage: int) -> None:
        super().__init__()
        D, eps = args.hidden_size, args.rms_norm_eps
        self.input_layernorm = nn.RMSNorm(D, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(D, eps=eps)
        self.self_attn = attn_cls(args)
        self.mlp = SwiGLU(D, spec.intermediate)
        if stage == 0:
            self.main_proj = nn.Linear(len(spec.target_layers) * D, D, bias=False)
            self.main_norm = nn.RMSNorm(D, eps=eps)
            if spec.target_norm:
                self.target_norms = [nn.RMSNorm(D, eps=eps) for _ in spec.target_layers]
        if stage == spec.n_stages - 1:
            self.norm = nn.RMSNorm(D, eps=eps)
            self.markov_head = Markov(args.vocab_size, spec.rank)
            self.confidence_head = Confidence(D + spec.rank)

    def __call__(self, h: mx.array, kv: Ctx, mask: mx.array, pos: mx.array) -> mx.array:
        a = self.self_attn
        h = h + attend(a, a.rope, self.input_layernorm(h), kv, mask, pos)
        return h + self.mlp(self.post_attention_layernorm(h))


class Drafter(nn.Module):
    """The sidecar's stages; its parameter tree IS the sidecar's key set."""

    def __init__(self, trunk: Trunk, spec: Spec) -> None:
        super().__init__()
        self.spec = spec
        self.block_size, self.target_layers, self.window = (
            spec.block_size, spec.target_layers, spec.window)
        cls = trunk.attention_class()
        self.mtp = [Stage(trunk.args, cls, spec, s) for s in range(spec.n_stages)]

    def main_x(self, main_h: mx.array) -> mx.array:
        s0 = self.mtp[0]
        if self.spec.target_norm:
            parts = mx.split(main_h, len(s0.target_norms), axis=-1)
            main_h = mx.concatenate([n(x) for n, x in zip(s0.target_norms, parts, strict=True)],
                                    axis=-1)
        return s0.main_norm(s0.main_proj(main_h))

    def block(self, trunk: Trunk, b: Batch) -> mx.array:
        """The group's blocks -> the last stage's output x [G, K, D]. The
        main_h slice starts at max(0, min(p) - window + 1) (dspark.groups)."""
        K = self.block_size
        ctx = self.main_x(b.main_h[None])
        mask = context_mask(b.anchors, b.start, b.main_h.shape[0], self.window, K)
        h = trunk.embed(block_ids(b.first, K, self.spec.noise_id))
        pos = (b.anchors + 1).astype(mx.int32)
        for st in self.mtp:
            h = st(h, context_kv(st.self_attn, st.self_attn.rope, ctx, b.start), mask, pos)
        return h

    def logits(self, trunk: Trunk, x: mx.array, prev: mx.array) -> tuple[mx.array, mx.array]:
        """x [G, K, D], prev [G, K] (id_k) -> (fp32 logits [G, K, V] with the
        Markov term, markov embeddings [G, K, R])."""
        last = self.mtp[-1]
        bias, e = last.markov_head.bias(prev)
        return trunk.head(last.norm(x)).astype(mx.float32) + bias, e

    def confidence(self, x: mx.array, e: mx.array) -> mx.array:
        z = mx.concatenate([x, e.astype(x.dtype)], axis=-1)
        return self.mtp[-1].confidence_head.proj(z).squeeze(-1).astype(mx.float32)

    def draft(self, trunk: Trunk, b: Batch) -> mx.array:
        last = self.mtp[-1]
        base = trunk.head(last.norm(self.block(trunk, b)))
        return greedy_markov(base, last.markov_head, b.first)


# ---------------------------------------------------------------- loss

def trunk_top1(t_idx: mx.array, t_lp: mx.array) -> mx.array:
    """The trunk's argmax id from an unsorted top-k: [..., k] -> [...]."""
    best = mx.argmax(t_lp.astype(mx.float32), axis=-1)[..., None]
    return mx.take_along_axis(t_idx, best, axis=-1)[..., 0]


def depth_weights(block_size: int) -> mx.array:
    return mx.power(mx.array(DEPTH_DECAY, dtype=mx.float32), mx.arange(block_size))


def depth_kl(logits: mx.array, t_idx: mx.array, t_lp: mx.array, valid: mx.array) -> mx.array:
    """sum over anchors and depths of DEPTH_DECAY**k * KL(trunk || draft_k),
    restricted to the trunk's top-k (topk_kl), invalid depths weighing 0."""
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    kl = topk_kl(lp, t_idx, t_lp)
    return mx.sum(kl * valid * depth_weights(logits.shape[1]))


def run_agree(logits: mx.array, t_idx: mx.array, t_lp: mx.array, valid: mx.array) -> mx.array:
    """1 where draft k's argmax equals the trunk's AND every earlier one
    did (the confidence head's target), else 0: [G, K] float32."""
    match = mx.logical_and(mx.equal(mx.argmax(logits, axis=-1), trunk_top1(t_idx, t_lp)),
                           mx.greater(valid, 0))
    return mx.cumprod(match.astype(mx.float32), axis=1)


def loss_sum(drafter: Drafter, trunk: Trunk, b: Batch, conf_weight: float) -> mx.array:
    """The group's summed loss: depth_kl + conf_weight * BCE of the
    confidence head on run_agree. The confidence term sees x and the Markov
    embedding through stop_gradient, so it trains only its own proj and can
    never pull the drafts."""
    x = drafter.block(trunk, b)
    logits, e = drafter.logits(trunk, x, b.prev)
    loss = depth_kl(logits, b.t_idx, b.t_lp, b.valid)
    if conf_weight:
        target = mx.stop_gradient(run_agree(logits, b.t_idx, b.t_lp, b.valid))
        conf = drafter.confidence(mx.stop_gradient(x), mx.stop_gradient(e))
        bce = nn.losses.binary_cross_entropy(conf, target, with_logits=True, reduction="none")
        loss = loss + conf_weight * mx.sum(bce * b.valid)
    return loss


# ---------------------------------------------------------------- sidecar I/O

def read_sidecar(path: Path) -> tuple[dict[str, mx.array], dict[str, str]]:
    """(tensors, `__metadata__`) of a DSpark sidecar."""
    tensors, meta = cast(tuple[dict[str, mx.array], dict[str, str]],
                         mx.load(str(path), return_metadata=True))
    return dict(tensors), dict(meta)


def load_into(drafter: Drafter, tensors: Mapping[str, mx.array]) -> None:
    """Sidecar tensors -> the drafter (fp32), every key and shape checked."""
    own = dict(tree_flatten(drafter.parameters()))
    if set(own) != set(tensors):
        raise ValueError(f"sidecar keys differ from the drafter's: missing "
                         f"{sorted(set(own) - set(tensors))[:3]}, extra "
                         f"{sorted(set(tensors) - set(own))[:3]}")
    bad = [k for k, v in tensors.items() if v.shape != own[k].shape]
    if bad:
        raise ValueError(f"sidecar shapes differ from the drafter's: {bad[:3]}")
    drafter.update(tree_unflatten([(k, v.astype(mx.float32)) for k, v in tensors.items()]))


def from_sidecar(trunk: Trunk, path: Path) -> Drafter:
    """A drafter holding a sidecar's bytes, shaped by its metadata."""
    tensors, meta = read_sidecar(path)
    drafter = Drafter(trunk, Spec.of(meta))
    load_into(drafter, tensors)
    return drafter


def save_sidecar(path: Path, params: Mapping[str, mx.array], dtypes: Mapping[str, mx.Dtype],
                 meta: Mapping[str, str]) -> None:
    """The mtp-dspark-init layout with learned bytes: each tensor in the
    init file's dtype (linears bf16, norm gains F32)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_tensors(path, {k: v.astype(dtypes[k]) for k, v in params.items()}, dict(meta))


def trained_metadata(init_meta: Mapping[str, str], step: int,
                     warm_start: str | None) -> dict[str, str]:
    """The init sidecar's metadata (dspark_sidecar.dspark_metadata, its
    window and target layers kept) marked trained at `step`."""
    return {**init_meta, "built_by": "vqlab fit dspark", "trained": "true", "step": str(step),
            "warm_start": warm_start or "none"}


# ---------------------------------------------------------------- warm start

MTP_PREFIXES = ("block.self_attn.", "mtp.layers.0.self_attn.")   # vqlab sidecar / raw upstream
# raw upstream mtp.* norms are HF deltas (docs/MTP.md 2a); a vqlab sidecar's are gains
RAW_NORM_SHIFT = 1.0


def mtp_attention(path: Path) -> dict[str, mx.array]:
    """An MTP head's attention as fp32 {`q_proj.weight`, ..., `k_norm.weight`}:
    a vqlab head sidecar (mtp_head_qwen35.save, shift baked, maybe
    quantized) or raw upstream `mtp.layers.0.*` tensors (+1 on the norms)."""
    from vqlab.mtp.graft import read_sidecar as read_mtp
    w, cfg, bits, gs = read_mtp(path)
    prefix = next((p for p in MTP_PREFIXES if any(k.startswith(p) for k in w)), None)
    if prefix is None:
        raise ValueError(f"{path}: no {' / '.join(MTP_PREFIXES)} tensors")
    out = {}
    for k, stored in w.items():
        if not k.startswith(prefix) or k.endswith((".scales", ".biases")):
            continue
        name, base = k[len(prefix):], k.removesuffix(".weight")
        full = (mx.dequantize(stored, w[f"{base}.scales"], w.get(f"{base}.biases"),
                              group_size=gs, bits=cfg.get("bits", bits))
                if f"{base}.scales" in w else stored).astype(mx.float32)
        raw_norm = prefix.startswith("mtp.") and name.endswith("norm.weight")
        out[name] = full + RAW_NORM_SHIFT if raw_norm else full
    return out


def warm_start(drafter: Drafter, mtp: Mapping[str, mx.array] | None) -> None:
    """The plan's start: each stage's attention from the MTP head (when
    given), main_proj the average of the n targets ([I/n ... I/n]),
    markov_w2 and the confidence proj zero (the Markov term and confidence
    start as no-ops). Everything else keeps the init sidecar's seeded bytes."""
    s0, last = drafter.mtp[0], drafter.mtp[-1]
    D = s0.main_norm.weight.shape[0]
    n = s0.main_proj.weight.shape[1] // D
    s0.main_proj.weight = mx.concatenate([mx.eye(D) / n] * n, axis=1)
    last.markov_head.markov_w2.weight = mx.zeros_like(last.markov_head.markov_w2.weight)
    last.confidence_head.proj.weight = mx.zeros_like(last.confidence_head.proj.weight)
    if not mtp:
        return
    for st in drafter.mtp:
        own = dict(tree_flatten(st.self_attn.parameters()))
        if set(own) != set(mtp) or any(own[k].shape != mtp[k].shape for k in own):
            raise ValueError(f"MTP attention {sorted(mtp)} does not match the stage's "
                             f"{ {k: v.shape for k, v in own.items()} }")
        st.self_attn.update(tree_unflatten(list(mtp.items())))


def init_sidecar(model: Path, out: Path, seed: int, block_size: int, targets: tuple[int, ...],
                 window: int, noise_id: int = dspark_sidecar.DEFAULT_NOISE_TOKEN_ID,
                 rank: int = dspark_sidecar.DEFAULT_MARKOV_RANK,
                 intermediate: int = dspark_sidecar.DEFAULT_INTERMEDIATE,
                 stages: int = dspark_sidecar.DEFAULT_STAGES,
                 target_norm: bool = False) -> Path:
    """The seeded untrained sidecar a run starts from, written once into the
    run dir by mtp-dspark-init's own build (the layout has one home)."""
    if not out.exists():
        dspark_sidecar.build(model, out, seed=seed, block_size=block_size, targets=targets,
                              rank=rank, noise_id=noise_id, intermediate=intermediate,
                              window=window, stages=stages, target_norm=target_norm)
    return out
