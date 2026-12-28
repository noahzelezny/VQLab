"""Making a loaded model trainable: which parameters train (VQ, affine and
norm groups, LoRA adapters on any linear), and the differentiable forward
they train through.

The ONLY place that knows how to train VQ modules. runtime/** is spliced
verbatim into every bundle, so no training code may live there; this module
swaps the runtime classes' __call__ for a graph-only decode while a
`train_graph` block is open and restores it on exit.

THE TRAINING GRAPH. A VQ weight is `codebook[codes] * scales` (the
runtime's own `vq_dense._decode`, pure mx ops); codes are frozen (under
`vq-latent` they are re-chosen between steps, never differentiated). Each VQ
linear is one custom function: its forward is the decode-then-GEMM arm
(dense: the whole weight, the runtime's large-N arm; switch: only the
experts the batch routes to, then `gather_mm`, so an unrouted expert's
scales get exactly zero gradient), and its vjp forms dX, d codebook and
d scales from X, dY and the codes in TILES of output rows (dense) or
CHUNKS of routed experts with their own (token, expert) pairs only
(switch, segmented_mm), so neither the dense weight nor dW ever exists
whole. The codebook gradient is a float32 scatter-add (fp16's atomics
are a compare-and-swap loop that serialised ~11 s of a 12 s step on the
hot codes of a skewed histogram). Under a gradient transformation mlx
keeps every traced array's inputs alive until the step is released, so a
lazy tile loop alone frees nothing: tiles, VQ outputs and (`eager_layer`)
each decoder layer's boundary are evaluated and cut (`detached`). On
Qwen3.6-35B-A3B that took one gradient at 1024 tokens from ~151 GB to a
31 GB peak. The fused Metal kernels are never differentiable and never
run in train mode: every fused entry point of the runtime module raises
while the block is open (`FusedKernelCalled`).
The model is also put in training mode for the span: mlx-lm's own switch
from kernels with no vjp to plain mx ops (linear attention's gated delta,
`use_kernel=not self.training`). That ops path is a per-token loop (~27 s
a forward+backward on a 2B model at 256 tokens, past Metal's buffer limit
at 1024), so for the span it is rerouted to the runtime's chunked form of
the same rule (`runtime/gated_delta_chunked.py`, WY/UT, T/C sequential
steps, pure mx ops and so differentiable; equal to the ops to float32
rounding, forward and gradient). Only this block reroutes; serving keeps
its kernels.
A SKIP-ZERO expert stack (row table, docs/SKIPZERO.md) is always frozen:
train mode expands its routed experts' rows to the plain layout (dead row
= code 0, scale +0, what the row-table kernels are byte-equal to) and the
backward forms dX only, so the skeleton around it trains; every group that
would train it (codebooks, scales, vq-offsets, codebooks-per-expert,
vq-latent, lora-experts) is refused by name (`refuse_skipzero`).

TRAINABLE GROUPS (`--train`, Group):
  codebooks  VQ codebooks [K, d] (VQLinear, VQSwitchLinear, a staged
             stack's base codebook: `is_switch`)
  scales     VQ per-group scales (vq_scales)
  vq-offsets a per-group additive offset the VQ format does not carry,
             W = scales*codebook[codes] + offset (affine's scale*q + bias),
             shaped like vq_scales and zero-initialised (step 0 is the
             base). A PROBE: the runtime kernels do not read it, so a run
             with it exports only MATERIALIZED (`export` writes plain
             weights) and refuses `--stream`.
  codebooks-per-expert  a PROBE likewise (refused on a staged stack, as
             vq-offsets is: `refuse_staged_probe`): each VQSwitchLinear's shared
             codebook [K, d] untied into a private per-expert stack
             `expert_codebooks` [E, K, d], E identical copies (step 0 is the
             base), each expert decoding through its own; it replaces
             `codebooks` on switch modules (dense VQ linears keep theirs).
             Materialized export only, no `--stream`; its own `--codebook-lr`.
  vq-latent  QUANTIZATION-AWARE CODE SWITCHING (straight-through): each
             VQ linear (or, with `--latent-layers`, one decoder band's)
             gets a trainable fp32 or bf16 latent weight `vq_latent`
             ([out, in] dense, [E, out, in] for a switch module's expert
             stack; from the bf16 teacher by default, `init_latents`), and
             its CODES follow the latent: every `--reassign-every` steps
             each d-subvector of latent / scale takes its nearest codebook
             entry (`nearest_codes`, the fitters' `kmeans.assign_mx`), the
             forward runs that
             W_q = scale * codebook[codes], and the backward passes dL/dW_q
             to the latent unchanged (STE), optionally plus a commitment
             pull 2*beta*(latent - W_q)/numel (`--commit`). Scales (and the
             codebook, if selected) train through W_q as usual. Export
             writes argmin codes of the final latent, packed as a fitter
             packs them, so the artifact needs no materialization. A switch
             module's latent gets dW only for the experts a batch routes to
             (the switch backward's own per-expert dW, `_switch_backward`),
             and its commitment pull likewise covers the routed experts.
             Streamed (stream_train) the latents live in each layer's page;
             disk mode never holds them all at once (`init_latents(defer=True)`
             + `latent_source`). A snapshot, best or final keeps a latent as
             its codes (`latents_as_codes`), never the latent.
  affine     scales/biases of affine-quantized NON-expert linears below
             8 bits: affine-attn + affine-mlp, what mlx-lm's DWQ tunes
             minus the lm_head and the expert stacks. Embeddings, the
             lm_head and 8-bit linears (routers, as DWQ leaves them) stay
             frozen.
             Its loss is sharp along Adam's step: give it its own
             `--affine-lr` (~1e-7 to 3e-7; TrainConfig.lr_scale).
  affine-attn  the attention and linear-attention projections only
             (under `self_attn` / `linear_attn`)
  affine-mlp   every other affine non-expert linear (a quantized shared
             expert, dense MLP projections). Training the attention and
             linear-attention scales swings code KL in large, coherent
             steps (reverting them at one snapshot removed about two thirds
             of a +61% swing), so `+affine-mlp` trains the rest without them.
  affine-experts  scales/biases of affine expert stacks
             (QuantizedSwitchLinear) below 8 bits; with `affine` it is the
             whole of what DWQ tunes except the lm_head.
  norms      RMSNorm/LayerNorm weights, and linear attention's gated
             output norm (RMSNormGated, qwen3_5)
  lora-attn, lora-linear-attn, lora-mlp, lora-shared, lora-experts
             LOW-RANK ADAPTERS (`LoRALinear`, `LoRASwitchLinear`): each
             selected linear is wrapped in place (its own module path; the
             frozen base moves under `.lora_base`), y = base(x) +
             (alpha/r) * (x A^T) B^T with A [r, in] seeded uniform
             +-1/sqrt(in) and B [out, r] ZERO, so step 0 is the base bit
             for bit and the parity gate stays exact. The base may be a
             plain, affine or VQ linear: it runs its own forward (its train
             graph under `train_graph`), only A and B take gradients, and the
             adapters are fp32 (their own masters). Groups by module path
             (`linear_group`): self_attn, linear_attn, a dense MLP, the MoE
             shared expert, the routed experts (switch modules: per-expert
             A [E, r, in] and B [E, out, r] through `gather_mm` on the
             batch's routing, so an unrouted expert's adapter gets exactly
             zero gradient). Routers, gates, norms, convolutions,
             embeddings and the lm_head are never wrapped. Export MERGES
             them (`distill_export.merge_lora`); `--tuned` scores them in
             place (`add_lora` on the scorer's model).
  stage-alpha REFINEMENT-STAGE SCALES of a staged artifact (config
             `vq_stages`, runtime/vq_stage.py), and nothing else of those
             modules: a train-only `stage_alpha` per staged module, fp32,
             ones at step 0 (the base bit for bit), multiplying each stage's
             OUTPUT. `--stage-alpha scalar` (the default) is one factor per
             (module, stage), [S], what the stage's folded codebook
             alpha_k * C carries, so export refolds it into
             {p}.stage{k}.codebook; `--stage-alpha row` is one per (stage,
             expert, output row), [S, E, out], which export stores as
             {p}.stage{k}.row_alpha (the runtime's ROW ALPHA). Stage codes,
             codebooks, the base and the skeleton stay frozen; a skip-zero
             base is fine (the stages' outputs are scaled, not its rows).
             STAGE DROPOUT (`--stage-dropout P`, `stage_dropout`): each step,
             per staged module, stage k is off with probability P and with
             it every stage above (states stay nested: a module serves its
             first n stages), seeded by (seed, step, module path), so the
             trained factors serve any loaded prefix, not only all-on.
  full-linear every plain (bf16/fp) nn.Linear the LoRA groups would wrap,
             trained whole (a small dense student; Adam priced by the
             memory guard, mem_estimate.adam_param_bytes).
VQEmbedding, routers and bf16 weights are always frozen (but for
full-linear); codes too, except through vq-latent's re-assignment.

NUMERICS. The graph computes in fp16 where the runtime does (its decode is
`vq_dense._decode`'s fp16 gather times fp16 scales; the routed arm's
gather_mm runs in fp16 on the GPU, `_compute_dtype`), while the model's
activations and the runtime's I/O stay in their own dtype (bf16 on the
Qwen families): every VQ output is cast back to its input's dtype, as the
runtime's kernels do. `parity` measures what is left, under the gradient
transform the step runs in.

SIDE EFFECT. `train_graph` finds linear attention's scan through the
modules the model's code calls into and imports them if they are not
loaded yet (`_recurrence_namespaces`: knurlogic's vendored arch reaches
`knurlogic.engine.gated_delta` by an import inside its call).
"""
from __future__ import annotations

import contextlib
import dis
import enum
import functools
import importlib
import itertools
import logging
import re
import sys
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.core.artifacts.artifact import Artifact
from vqlab.core.artifacts.codepack import refuse_trellis
from vqlab.core.source import expert_src, topk_cache
from vqlab.core.source.topk_cache import topk_kl
from vqlab.family.registry import FAMILY, dense_fitter_names
from vqlab.fit.kmeans import assign_mx
from vqlab.runtime import gated_delta_chunked as gdn_chunked
from vqlab.runtime import vq_pack, vq_stage
from vqlab.runtime.vq_dense import _unpack_rows
from vqlab.util.ranges import parse_ranges

log = logging.getLogger(__name__)


class Group(enum.Enum):
    """A set of parameters `--train` can select."""
    CODEBOOKS = "codebooks"
    SCALES = "scales"
    VQ_OFFSETS = "vq-offsets"
    CODEBOOKS_PER_EXPERT = "codebooks-per-expert"
    VQ_LATENT = "vq-latent"
    AFFINE = "affine"              # both of the two below
    AFFINE_ATTN = "affine-attn"
    AFFINE_MLP = "affine-mlp"
    AFFINE_EXPERTS = "affine-experts"
    NORMS = "norms"
    LORA_ATTN = "lora-attn"
    LORA_LINEAR_ATTN = "lora-linear-attn"
    LORA_MLP = "lora-mlp"
    LORA_SHARED = "lora-shared"
    LORA_EXPERTS = "lora-experts"
    FULL_LINEAR = "full-linear"
    STAGE_ALPHA = "stage-alpha"
    # a modifier, no parameters of its own: the selected affine groups also
    # take linears at AFFINE_MAX_BITS and above (a probe on an 8-bit base,
    # which DWQ's rule would leave with nothing to train)
    AFFINE_8BIT = "affine-8bit"


DEFAULT_GROUPS = frozenset({Group.CODEBOOKS, Group.SCALES})
# the runtime's top-k the parity KL is taken over when no cache names one
PARITY_TOP_K = 64
# the groups an affine scale/bias belongs to (`key_group` names the finer one)
AFFINE_GROUPS = frozenset({Group.AFFINE_ATTN, Group.AFFINE_MLP, Group.AFFINE_EXPERTS})
# a module under one of these path segments is attention for `affine-attn`
_ATTENTION = ("self_attn", "linear_attn")
# DWQ's rule: an affine linear at this many bits or more is left as it is
# (routers and their gates ship at 8)
AFFINE_MAX_BITS = 8
# the training-graph-only parameter `vq-offsets` adds to a VQ module
OFFSETS = "vq_offsets"
# the training-graph-only per-expert codebook stack `codebooks-per-expert` adds
EXPERT_CODEBOOKS = "expert_codebooks"
# the straight-through latent weight `vq-latent` adds to a dense VQ module;
# export turns it into codes, so it is no artifact tensor either
LATENT = "vq_latent"
# a latent module's training-graph state (instance attributes, never
# parameters): the codes the forward runs and beta (the artifact's own codes
# are re-read from its packed `codes` when needed, never held twice)
_CODES, _COMMIT = "_ste_codes", "_ste_commit"
# a latent's storage dtype (`--latent-dtype`): bf16 halves it, and a teacher
# start is the teacher's own bf16 weight, exactly
LATENT_DTYPES = {"fp32": mx.float32, "bf16": mx.bfloat16}
# parameters no artifact carries: a run training one exports materialized
PROBE_PARAMS = (OFFSETS, EXPERT_CODEBOOKS)
PROBE_GROUPS = frozenset({Group.VQ_OFFSETS, Group.CODEBOOKS_PER_EXPERT})
# the groups `--codebook-lr` sets the lr of
CODEBOOK_GROUPS = frozenset({Group.CODEBOOKS, Group.CODEBOOKS_PER_EXPERT})
# the groups that train a VQ module's own tensors (unfreeze counts the VQ
# modules they leave untouched)
VQ_TENSOR_GROUPS = frozenset({Group.CODEBOOKS, Group.SCALES, Group.VQ_OFFSETS,
                              Group.CODEBOOKS_PER_EXPERT, Group.VQ_LATENT})
# the low-rank adapter groups (`--lora-rank`, `--lora-alpha`, `--lora-lr`)
LORA_GROUPS = frozenset({Group.LORA_ATTN, Group.LORA_LINEAR_ATTN, Group.LORA_MLP,
                         Group.LORA_SHARED, Group.LORA_EXPERTS})
# a LoRA wrapper's trainable pair, and the child its frozen base moves under
LORA_A, LORA_B = "lora_a", "lora_b"
LORA_PARAMS = (LORA_A, LORA_B)
LORA_BASE = "lora_base"
# parameters a run trains that are no artifact tensor (export turns each into
# something the artifact does carry: materialized weights, codes, a merge)
# a staged module's train-only stage factors (`stage-alpha`; export refolds or
# stores them) and the class runtime/vq_stage.py serves a staged stack as
STAGE_ALPHA = "stage_alpha"
STAGED_SWITCH = vq_stage.STAGED_SWITCH
# a routed VQ expert stack's runtime class; a staged one is one too
SWITCH = "VQSwitchLinear"
STAGE_ALPHA_MODES = ("scalar", "row")
UNSTORED_PARAMS = (*PROBE_PARAMS, LATENT, *LORA_PARAMS, STAGE_ALPHA)

# the runtime entry points that dispatch a Metal kernel; any of them running
# inside a train step means the graph is not the one being differentiated
FUSED_ENTRIES = ("_fused", "_prefill", "_dense_fused", "_resolve_kernel", "wdec_decode",
                 "_expand_weights", "_decode_chunk", "_gemmseg_prefill")


# the runtime's fused gates, by the constants its module bakes: a dense
# VQLinear's per-geometry row cutoff (or, before it, the packed / plain
# constants), a VQSwitchLinear's (token, expert) pair cutoff
DENSE_GATES = ("_fused_max_n", "_DENSE_FUSED_MAX_N_PACKED")
SWITCH_GATE = "VQ_FUSED_MAX_N"
# the arm each VQ module runs at a parity forward's N, named by the
# runtime's own dispatch: the graph models ARM_GRAPH alone
ARM_FUSED_DENSE = "fused-decode"      # vq_dense's fused kernel (N <= rows)
ARM_FUSED_WALK = "fused-walk"         # vq_switch's _fused (N <= pairs)
ARM_GEMMSEG = "gemmseg2"              # vq_switch's _prefill -> _gemmseg_prefill
ARM_GEMMSEG1 = "gemmseg1"             # the same under VQ_MOE_FUSED_GEMM=1
ARM_VINTAGE = "fused-walk-or-prefill (vintage)"  # a skip-zero band no constant settles
ARM_EXPAND = "expand-"                # + VQ_PREFILL_EXPAND's mode: requantized gather
ARM_GRAPH = "decode-gemm"             # decode the weights, then a GEMM


class FusedGates(NamedTuple):
    """The widest call a runtime still sends to a fused kernel: a dense
    VQLinear's rows, a VQSwitchLinear's (token, expert) pairs (0: that
    runtime is absent)."""
    rows: int
    pairs: int

    def tokens(self, top_k: int = 0) -> int:
        """The most tokens of a one-row batch at which some VQ module still
        runs fused: the dense gate, and for a MoE student (`top_k` routed
        experts per token) the expert gate over pairs."""
        return max(self.rows, self.pairs // top_k if top_k else 0)


def class_globals(classes: Iterable[type], mro: bool = False) -> list[dict]:
    """The globals of the code that defines each class's __call__, once
    each: where a class's own runtime names live (a bundle's model.py, not
    vqlab.runtime). With `mro`, every class in its MRO that defines one
    (VQStagedSwitchLinear's call is vq_stage's, its gates vq_switch's)."""
    found: dict[int, dict] = {}
    for cls in classes:
        calls = ([c.__dict__["__call__"] for c in cls.__mro__ if "__call__" in c.__dict__]
                 if mro else [cls.__call__])
        for g in (c.__globals__ for c in calls if hasattr(c, "__globals__")):
            found.setdefault(id(g), g)
    return list(found.values())


def model_classes(model: nn.Module,
                  keep: Callable[[nn.Module], bool] = lambda _m: True) -> list[type]:
    """The classes of the model's modules that `keep` keeps, once each."""
    return list({type(m): None for _, m in model.named_modules() if keep(m)})


def _dense_rows(g: Mapping, pack_bits: int, d: int) -> int:
    """vq_dense's row cutoff for one geometry, by the module's own gate."""
    gate = g.get("_fused_max_n")
    if callable(gate):
        return gate(pack_bits, d)
    packed = g["_DENSE_FUSED_MAX_N_PACKED"]
    return packed if pack_bits else g.get("_DENSE_FUSED_MAX_N_PLAIN", packed)


# text of gemmseg2's skip-zero ACCS epilogue (its row-table scale lookup),
# which arrived with the runtime that gave skip-zero modules the short
# cutoff (F206): a namespace carrying it serves them under the same
# condition as any module; one without it may be the older vintage, which
# kept them on the legacy cutoff (`rt is None` in its condition)
SZ_ACCS_MARK = "rowtbl[(size_t)e * OUT + oc]"


def _sz_short_proven(g: Mapping) -> bool:
    """Whether the runtime in `g` is the vintage whose short cutoff covers
    skip-zero modules (SZ_ACCS_MARK in one of its kernel sources)."""
    return any(isinstance(v, str) and SZ_ACCS_MARK in v for v in g.values())


def _switch_cutoffs(g: Mapping, skipzero: bool = False, flags: bool = True
                    ) -> tuple[int, int]:
    """(pairs it surely fuses up to, pairs it may fuse up to) under
    vq_switch's cutoff: VQ_FUSED_MAX_N, or the wider legacy cutoff unless
    gemmseg2 runs with ACCS at RTILE 32 without PIPE (F205). For a skip-zero
    module on a runtime that does not prove its vintage (`_sz_short_proven`)
    the two differ: the newer one fuses to VQ_FUSED_MAX_N, the older to the
    legacy cutoff. `flags` False: the legacy cutoff whatever the flags (a
    price's bound)."""
    short_n, legacy = g[SWITCH_GATE], g.get("_LEGACY_FUSED_MAX_N")
    wide = short_n if legacy is None else max(short_n, legacy)
    short = (flags and g.get("_GEMMSEG_ACCS", False)
             and g.get("_GEMMSEG_RTILE") == 32 and not g.get("_GEMMSEG_PIPE", False))
    if not short:
        return wide, wide
    if skipzero and not _sz_short_proven(g):
        return short_n, wide
    return short_n, short_n


def _switch_pairs(g: Mapping, skipzero: bool = False, flags: bool = True) -> int:
    """The pairs a token raise must clear: the wide end of `_switch_cutoffs`."""
    return _switch_cutoffs(g, skipzero, flags)[1]


def fused_gates(namespaces: Iterable[Mapping], flags: bool = True) -> FusedGates:
    """FusedGates at their widest over every geometry the runtime code in
    `namespaces` serves: the bound a price uses before any model loads
    (`module_tokens` reads one loaded module's own)."""
    rows = pairs = 0
    for g in namespaces:
        if any(n in g for n in DENSE_GATES):
            rows = max(rows, *(_dense_rows(g, pb, d) for pb in (0, 1)
                               for d in (0, *g.get("_DENSE_FUSED_MAX_N_BY_D", {}))))
        if SWITCH_GATE in g:
            pairs = max(pairs, _switch_pairs(g, flags=flags))
    return FusedGates(rows, pairs)


def _gate_globals(m: nn.Module, names: Sequence[str]) -> dict:
    """The first namespace in the module's MRO that bakes one of `names`;
    refused when none does: a gate the reader cannot see is not 0."""
    for g in class_globals([type(m)], mro=True):
        if any(n in g for n in names):
            return g
    raise DistillError(f"{type(m).__name__}: its runtime defines none of {', '.join(names)}, "
                       "so the parity gate cannot tell which arm it runs")


def _is_switch(m: nn.Module) -> bool:
    return type(m).__name__ != "VQLinear"


def _skipzero(m: nn.Module) -> bool:
    return bool(getattr(m, "skipzero", False))


def _dense_fits(g: Mapping, m: nn.Module) -> bool:
    """vq_dense's `dense_fits` for module `m`'s shape, through the namespace's
    own _resolve_kernel (a bundle's or a sibling vq_switch's); a namespace
    without one (an older vintage) is taken to fit."""
    resolve = g.get("_resolve_kernel")
    if not callable(resolve):
        return True
    try:
        fits = resolve("dense_fits")
    except ImportError:
        return True
    book = m["codebook"]
    d = int(book.shape[1])
    IN = getattr(m, "_in_features", None) or int(m["codes"].shape[-1]) * d
    return bool(fits(int(book.shape[0]), IN, IN // int(m["vq_scales"].shape[-1]), d))


def module_tokens(m: nn.Module, top_k: int) -> int:
    """The most tokens of a one-row batch at which VQ module `m` still runs
    its fused kernel, by its own runtime's gate (`top_k`: routed experts
    per token, for an expert stack)."""
    d = int(m["codebook"].shape[1])
    if not _is_switch(m):
        return _dense_rows(_gate_globals(m, DENSE_GATES), m.pack_bits, d)
    pairs = _switch_pairs(_gate_globals(m, (SWITCH_GATE,)), _skipzero(m))
    return pairs // max(top_k, 1)


def module_arm(m: nn.Module, tokens: int, top_k: int) -> str:
    """The arm VQ module `m` runs at `tokens` positions of one row, as its
    own runtime dispatches it. A dense VQLinear: its fused kernel under the
    gate where `dense_fits`, else decode + GEMM. A VQSwitchLinear: _fused
    under its cutoff (ARM_VINTAGE in the band a skip-zero module's runtime
    vintage leaves open, `_switch_cutoffs`); above it _prefill takes a
    requantized gather under VQ_PREFILL_EXPAND (not skip-zero), else
    gemmseg2 (gemmseg1 under VQ_MOE_FUSED_GEMM=1) where gemmseg_fits on the
    fused-gather form, else decode + GEMM."""
    if not _is_switch(m):
        g = _gate_globals(m, DENSE_GATES)
        fused = (tokens <= _dense_rows(g, m.pack_bits, int(m["codebook"].shape[1]))
                 and _dense_fits(g, m))
        return ARM_FUSED_DENSE if fused else ARM_GRAPH
    g = _gate_globals(m, (SWITCH_GATE,))
    surely, maybe = _switch_cutoffs(g, _skipzero(m))
    pairs = tokens * max(top_k, 1)
    if pairs <= surely:
        return ARM_FUSED_WALK
    if pairs <= maybe:
        return ARM_VINTAGE
    expand = g.get("_PREFILL_EXPAND", "")
    if expand and not _skipzero(m):
        return ARM_EXPAND + expand
    book, IN = m["codebook"], int(m.input_dims)
    fits = g.get("gemmseg_fits")
    if g.get("_FUSE_GATHER", True) and callable(fits) and fits(
            int(book.shape[1]), int(book.shape[0]), IN // int(m["vq_scales"].shape[-1]),
            m.pack_bits, IN):
        return ARM_GEMMSEG if g.get("_FUSED_GEMM_V2", True) else ARM_GEMMSEG1
    return ARM_GRAPH


# linear attention's entry into the gated-delta scan, as the arch modules
# name it (mlx-lm / mlx-vlm gated_delta_update, knurlogic's vendored
# gated_delta), and the per-token ops paths behind it in the gated_delta
# module it calls: the one that defines it, or one it imports inside its
# body (knurlogic's `from knurlogic.engine.gated_delta import recurrence`)
RECURRENCE_CALLERS = ("gated_delta_update", "gated_delta")
RECURRENCE_OPS = ("gated_delta_ops", "gated_delta_chunked", "ops")
# the Metal scan the runtime runs in eval mode: the forward value the
# training graph takes, so its logits are the runtime's. It is the CALLER
# module's own where it defines one (knurlogic's glm5_next vendors its
# gated_delta and hands its kernel to engine.gated_delta.recurrence as
# `metal=`), else the scan module's (mlx-lm's, which knurlogic's engine
# imports). A per-Dk gate (g [B, T, Hv, Dk]) never reaches it: chunked_scan
# hands that to per_token, kernel or not. glm5_next calls gated_delta_update
# without use_kernel=not training, so its runtime takes the kernel in
# training mode too; the graph swaps the ops below it either way. Parity
# measured on qwen3_5 / qwen4_exp; glm5_next has had no parity run of its own.
RECURRENCE_KERNEL = "gated_delta_kernel"
# the decay gates the callers compute before the scan, exp(-exp(A) *
# softplus(a + dt)) and glm5's lower-bounded form: each an mx.compile'd
# function, and a compiled function fed a tracer rounds differently from
# the runtime's (1 fp32 ulp, measured on mlx 0.32.3), so the graph values
# them on detached inputs (`kernel_valued`)
RECURRENCE_GATES = ("compute_g", "compute_g_safe")
# the kernel runs one SIMD group (32 lanes) per value row over Dk; the
# runtime (mlx-lm gated_delta_update, knurlogic engine.gated_delta.recurrence)
# takes it only on a Metal GPU and when Dk is a whole number of lanes
KERNEL_LANES = 32
# full attention's entry, as mlx-lm's arch modules import it from base
ATTENTION_ENTRY = "scaled_dot_product_attention"
# mlx-lm's routed-expert sort (switch_layers): its argsort ties and the
# backward of its gather are run-to-run nondeterministic on the GPU
GATHER_SORT = "_gather_sort"
# the ops that make integer indices from a float (top-k routing, a block
# top-k): their gather's VJP refuses an index that is a function of the
# primals (mlx-lm takes them under stop_gradient; knurlogic 0.1.8's
# qwen4_exp MoE router and QSA block top-k do not), so the graph reads the
# arch module's `mx` through `IndexStoppedMx`
INDEX_OPS = ("argpartition", "argsort", "argmax", "argmin")


# a gate that underflowed to 0.0 has log -inf, whose decay ratios are NaN;
# the smallest normal float32 decays the state to 0 just as surely
_GATE_FLOOR = float(np.finfo(np.float32).tiny)


class DistillError(RuntimeError):
    """A distillation input or state is refused (wrong groups, a changed
    artifact, a missing page, ...). Library code raises it; the CLI turns
    it into an exit. It lives here, the lowest module of the distill stack,
    so every module above can raise it."""


class FusedKernelCalled(RuntimeError):
    """A fused (non-differentiable) runtime kernel was reached in train mode."""


def parse_groups(spec: str) -> frozenset[Group]:
    """`--train` -> groups. Plain names give the set exactly
    ("codebooks"); `+name` adds to the default codebooks+scales ("+affine",
    "+affine,+norms"); both together add to the named set
    ("codebooks,+norms")."""
    plain, plus = set(), set()
    for tok in (t.strip() for t in spec.split(",") if t.strip()):
        try:
            (plus if tok.startswith("+") else plain).add(Group(tok.lstrip("+")))
        except ValueError:
            raise ValueError(f"unknown trainable group {tok!r}; choose from "
                             f"{', '.join(g.value for g in Group)}") from None
    groups = frozenset((plain or DEFAULT_GROUPS) | plus)
    if not groups:
        raise ValueError("no trainable group selected")
    return groups


def affine_group(name: str, expert: bool = False) -> Group | None:
    """The finer affine group of the affine linear at module path `name`:
    AFFINE_EXPERTS for an expert stack (`expert`), AFFINE_ATTN under
    attention, None for the lm_head (never trained), else AFFINE_MLP."""
    parts = name.split(".")
    if expert:
        return Group.AFFINE_EXPERTS
    if parts[-1] == "lm_head":
        return None
    return Group.AFFINE_ATTN if any(p in _ATTENTION for p in parts) else Group.AFFINE_MLP


def _affine_selected(name: str, module: nn.Module, groups: frozenset[Group]) -> bool:
    """Whether `groups` train the affine linear `module` at path `name`:
    one with biases (affine mode) below AFFINE_MAX_BITS (any width under
    `affine-8bit`), in a selected group (`affine` names the non-expert two)."""
    expert = type(module).__name__ == "QuantizedSwitchLinear"
    if "biases" not in module:
        return False
    if Group.AFFINE_8BIT not in groups \
            and getattr(module, "bits", AFFINE_MAX_BITS) >= AFFINE_MAX_BITS:
        return False
    group = affine_group(name, expert)
    return group is not None and (group in groups or (Group.AFFINE in groups and not expert))


def is_switch(m: nn.Module) -> bool:
    """A routed VQ expert stack: VQSwitchLinear, or its staged form
    (runtime/vq_stage.py), which holds the same base tensors."""
    return type(m).__name__ in (SWITCH, STAGED_SWITCH)


def module_keys(name: str, module: nn.Module, groups: frozenset[Group]) -> list[str]:
    """The parameter names of `module` at path `name` (its own, not its
    children's) that `groups` make trainable."""
    cls = type(module).__name__
    keys = []
    if cls == "VQLinear" or is_switch(module):
        if Group.VQ_LATENT in groups and LATENT in module:
            keys.append(LATENT)    # only the modules init_latents gave one
        per_expert = is_switch(module) and Group.CODEBOOKS_PER_EXPERT in groups
        if per_expert:
            keys.append(EXPERT_CODEBOOKS)
        elif Group.CODEBOOKS in groups:
            keys.append("codebook")
        if Group.SCALES in groups:
            keys.append("vq_scales")
        if Group.VQ_OFFSETS in groups:
            keys.append(OFFSETS)
        if cls == STAGED_SWITCH and Group.STAGE_ALPHA in groups and module.n_stages:
            keys.append(STAGE_ALPHA)
    elif cls in ("QuantizedLinear", "QuantizedSwitchLinear") \
            and _affine_selected(name, module, groups):
        keys += ["scales", "biases"]
    elif (cls.endswith("Norm") or cls == "RMSNormGated") and Group.NORMS in groups \
            and "weight" in module:
        keys.append("weight")
    elif cls in LORA_CLASSES and linear_group(name) in groups:
        keys += list(LORA_PARAMS)
    elif cls == "Linear" and Group.FULL_LINEAR in groups \
            and linear_group(name) not in (None, Group.LORA_EXPERTS):
        keys += [k for k in ("weight", "bias") if k in module]
    return keys


# a trainable parameter's own name -> its group (the names module_keys
# unfreezes; an affine scale/bias is resolved by its module path)
_KEY_GROUPS = {"codebook": Group.CODEBOOKS, "vq_scales": Group.SCALES,
               OFFSETS: Group.VQ_OFFSETS, EXPERT_CODEBOOKS: Group.CODEBOOKS_PER_EXPERT,
               LATENT: Group.VQ_LATENT, STAGE_ALPHA: Group.STAGE_ALPHA,
               "weight": Group.NORMS}


def key_group(path: str) -> Group:
    """The group a trainable parameter path (as `unfreeze` returns it)
    belongs to: for an affine scale/bias, the finer one its path names
    (AFFINE_ATTN or AFFINE_MLP; a path cannot tell an expert stack, which
    resolves as AFFINE_MLP, still one of AFFINE_GROUPS)."""
    module, key = path.rsplit(".", 1) if "." in path else ("", path)
    if key in ("scales", "biases"):
        return affine_group(module) or Group.AFFINE      # lm_head: never unfrozen
    if key in LORA_PARAMS and (group := linear_group(module)) is not None:
        return group                        # a wrapper sits at the linear's own path
    if key in ("weight", "bias") and linear_group(module) is not None:
        return Group.FULL_LINEAR
    return _KEY_GROUPS[key]


def refuse_skipzero(name: str, module: nn.Module, groups: Iterable[Group]) -> None:
    """DistillError when `groups` would train the skip-zero (row-table)
    expert stack `module` at path `name`: its compact rows have no train
    form, so a skip-zero base trains its skeleton around frozen experts."""
    named = sorted({g.value for g in groups})
    if named and getattr(module, "skipzero", False):
        raise DistillError(f"--train {','.join(named)} would train the skip-zero expert "
                           f"stack {name}; skip-zero experts stay frozen (train the "
                           f"skeleton: affine, norms, lora-attn, lora-linear-attn, "
                           f"lora-shared, ...)")


def refuse_staged_probe(name: str, module: nn.Module, keys: Sequence[str]) -> None:
    """DistillError when a probe group would train the staged expert stack
    `module`: a probe run exports MATERIALIZED, decoding the base terms
    only, so its refinement stages would be dropped."""
    probe = [k for k in keys if k in (OFFSETS, EXPERT_CODEBOOKS)]
    if probe and type(module).__name__ == STAGED_SWITCH:
        raise DistillError(f"{probe[0]} would train the staged expert stack {name}; a probe "
                           "run is exported materialized, which has no form for refinement "
                           "stages (probe an unstaged base)")


def unfreeze(model: nn.Module, groups: frozenset[Group]) -> list[str]:
    """Freeze `model`, then unfreeze exactly the selected groups (giving
    each VQ module a zero `vq_offsets` first when VQ_OFFSETS is selected, and
    each switch module E copies of its codebook when CODEBOOKS_PER_EXPERT is,
    and each staged module scalar stage factors when STAGE_ALPHA is and
    `init_stage_alpha` gave it none).
    Returns the trainable parameter paths (sorted); raises DistillError if
    none match."""
    model.freeze()
    paths = []
    vq_groups = groups & VQ_TENSOR_GROUPS
    vq_mods = untouched = 0
    for name, m in model.named_modules():
        keys = module_keys(name, m, groups)
        refuse_staged_probe(name, m, keys)
        if vq_groups and is_vq_module(m):
            vq_mods, untouched = vq_mods + 1, untouched + (not keys)
        refuse_skipzero(name, m, (g for k in keys
                                  if (g := key_group(f"{name}.{k}")) is not Group.STAGE_ALPHA))
        if STAGE_ALPHA in keys and STAGE_ALPHA not in m:
            init_stage_alpha(m, "scalar")
        if OFFSETS in keys and OFFSETS not in m:
            setattr(m, OFFSETS, mx.zeros_like(m.vq_scales))
        if EXPERT_CODEBOOKS in keys and EXPERT_CODEBOOKS not in m:
            setattr(m, EXPERT_CODEBOOKS,
                    mx.repeat(m.codebook[None], int(m.num_experts), axis=0))
        if keys:
            m.unfreeze(keys=keys, recurse=False)
            paths += [f"{name}.{k}" if name else k for k in keys]
    if untouched:
        log.warning("--train %s trains nothing in %d of %d VQ modules (e.g. no latent "
                    "outside --latent-layers)", ",".join(sorted(g.value for g in vq_groups)),
                    untouched, vq_mods)
    if not paths:
        raise DistillError("the selected groups match no parameter in this model")
    inner = [p for p in paths if f".{LORA_BASE}." in p]
    if inner:
        raise DistillError(f"{len(inner)} selected parameters sit inside a LoRA-wrapped "
                           f"linear (e.g. {inner[0]}); train the adapter or the base's own "
                           f"parameters, not both")
    if Group.VQ_LATENT in groups and not any(p.endswith(f".{LATENT}") for p in paths):
        raise DistillError("vq-latent is selected but no module has a latent: call "
                           "init_latents before unfreeze")
    return sorted(paths)


# ------------------------------------------------------------------ LoRA
# the linear classes a LoRA wrapper may hold: dense, and the routed-expert stacks
_DENSE_LINEARS = ("Linear", "QuantizedLinear", "VQLinear")
_SWITCH_LINEARS = ("SwitchLinear", "QuantizedSwitchLinear", "VQSwitchLinear")
# module-path segments naming a block (`linear_group`), most specific first
_PATH_GROUPS = (("self_attn", Group.LORA_ATTN), ("linear_attn", Group.LORA_LINEAR_ATTN),
                ("shared_expert", Group.LORA_SHARED), ("shared_experts", Group.LORA_SHARED),
                ("switch_mlp", Group.LORA_EXPERTS),
                ("experts", Group.LORA_EXPERTS), ("mlp", Group.LORA_MLP),
                ("feed_forward", Group.LORA_MLP))
# leaf names that are never adapted: MoE routers and gates, the head
_NOT_ADAPTED = ("gate", "shared_expert_gate", "router", "lm_head")
# ...nor any leaf naming a norm, a convolution or an embedding
_NOT_ADAPTED_PARTS = ("norm", "conv", "embed")


def linear_group(path: str) -> Group | None:
    """The LoRA group of the linear at module path `path` by the block it
    sits in (attention, linear attention, the shared expert, the routed
    experts, a dense MLP), or None: a router, gate, norm, convolution,
    embedding, the lm_head, anything outside those blocks, and a LoRA
    wrapper's own base (`.lora_base`). The same rule names `full-linear`'s
    weights."""
    parts = path.split(".")
    leaf = parts[-1]
    if LORA_BASE in parts or leaf in _NOT_ADAPTED \
            or any(p in leaf for p in _NOT_ADAPTED_PARTS):
        return None
    return next((g for seg, g in _PATH_GROUPS if seg in parts), None)


def linear_dims(m: nn.Module) -> tuple[int, int, int]:
    """(experts, out, in) of a plain, affine or VQ linear (experts 0 for a
    dense one): what an adapter on it is shaped by."""
    cls = type(m).__name__
    if cls.startswith("VQ"):
        experts = int(m.num_experts) if is_switch(m) else 0
        return experts, int(m.output_dims), int(m.input_dims)
    w = m["weight"]
    if cls.startswith("Quantized"):
        in_d = int(m["scales"].shape[-1]) * int(m.group_size)
    else:
        in_d = int(w.shape[-1])
    return (int(w.shape[0]) if w.ndim == 3 else 0), int(w.shape[-2]), in_d


class LoRALinear(nn.Module):
    """A frozen linear plus a trainable low-rank update:
    y = base(x) + scale * (x A^T) B^T, A [r, in], B [out, r] zero at the
    start (so y is the base's output exactly), fp32."""

    def __init__(self, base: nn.Module, rank: int, scale: float, key: mx.array) -> None:
        super().__init__()
        experts, out_d, in_d = linear_dims(base)
        lead = (experts,) if experts else ()
        bound = in_d ** -0.5
        setattr(self, LORA_BASE, base)
        setattr(self, LORA_A, mx.random.uniform(-bound, bound, (*lead, rank, in_d), key=key))
        setattr(self, LORA_B, mx.zeros((*lead, out_d, rank)))
        self.scale = scale

    def _update(self, x: mx.array, like: mx.array) -> mx.array:
        z = (x.astype(self[LORA_A].dtype) @ self[LORA_A].T) @ self[LORA_B].T
        return (self.scale * z).astype(like.dtype)

    def __call__(self, x: mx.array) -> mx.array:
        y = self[LORA_BASE](x)
        return y + self._update(x, y)


class LoRASwitchLinear(LoRALinear):
    """LoRALinear on a routed-expert stack: per-expert A [E, r, in] and
    B [E, out, r], each token's update through the experts it is routed to
    (`gather_mm` on the base's own indices, sorted as the base is), so an
    unrouted expert's adapter is absent from the graph."""

    def __call__(self, x: mx.array, indices: mx.array,
                 sorted_indices: bool = False) -> mx.array:
        y = self[LORA_BASE](x, indices, sorted_indices=sorted_indices)
        a, b = self[LORA_A], self[LORA_B]
        z = mx.gather_mm(x.astype(a.dtype), a.swapaxes(-1, -2), rhs_indices=indices,
                         sorted_indices=sorted_indices)
        z = mx.gather_mm(z, b.swapaxes(-1, -2), rhs_indices=indices,
                         sorted_indices=sorted_indices)
        return y + (self.scale * z).astype(y.dtype)


LORA_CLASSES = ("LoRALinear", "LoRASwitchLinear")


def lora_scale(rank: int, alpha: float) -> float:
    """The update's multiplier, alpha / r."""
    return alpha / rank


def lora_delta(a: mx.array, b: mx.array, scale: float) -> mx.array:
    """The weight an adapter adds, scale * B A, fp32 ([out, in], or
    [E, out, in] for an expert stack): what a merge writes into the base."""
    return scale * (b.astype(mx.float32) @ a.astype(mx.float32))


def _adaptable(name: str, m: nn.Module, groups: frozenset[Group]) -> bool:
    """Whether `groups` wrap the linear `m` at path `name`."""
    group, cls = linear_group(name), type(m).__name__
    if group not in groups:
        return False
    if cls == STAGED_SWITCH:
        raise DistillError(f"--train {group.value} would wrap the staged expert stack {name}; "
                           "a merged LoRA export would orphan its refinement stages (train "
                           "stage-alpha, or LoRA on an unstaged base)")
    return cls in (_SWITCH_LINEARS if group is Group.LORA_EXPERTS else _DENSE_LINEARS)


def group_rank(group: Group, rank: int, expert_rank: int = 0) -> int:
    """A LoRA group's rank: `expert_rank` for the routed experts when set
    (an expert stack holds E adapters, so it usually wants a lower one),
    else `rank`."""
    return expert_rank if group is Group.LORA_EXPERTS and expert_rank else rank


def add_lora(model: nn.Module, groups: frozenset[Group], rank: int, alpha: float,
             seed: int, expert_rank: int = 0) -> list[str]:
    """Wrap every linear the selected LoRA groups name in a LoRALinear
    (LoRASwitchLinear for an expert stack) at its own path, A seeded from
    `seed` in module order (so a resume rebuilds the same step 0) -> the
    wrapped paths. Every adapter's rank is `group_rank`'s; its scale is
    alpha / `rank` for all of them, so a lower expert rank shrinks the
    experts' capacity, not their update's scale. Raises DistillError for a
    selected group that matches no linear, or a rank below 1. Never wraps a
    wrapper's base twice."""
    selected = groups & LORA_GROUPS
    if not selected:
        return []
    if min(rank, group_rank(Group.LORA_EXPERTS, rank, expert_rank)) < 1:
        raise DistillError(f"LoRA ranks must be at least 1 (got {rank}, experts "
                           f"{expert_rank or rank})")
    modules = dict(model.named_modules())
    targets = sorted(n for n, m in modules.items() if _adaptable(n, m, selected))
    for name in targets:
        refuse_skipzero(name, modules[name], {linear_group(name)} & selected)
    empty = sorted(g.value for g in selected
                   if not any(linear_group(n) is g for n in targets))
    if empty:
        raise DistillError(f"{', '.join(empty)} match no linear in this model")
    keys = mx.random.split(mx.random.key(seed), max(len(targets), 2))
    scale = lora_scale(rank, alpha)
    adapters = []
    for i, name in enumerate(targets):
        parent, attr = name.rsplit(".", 1)
        cls = LoRASwitchLinear if linear_group(name) is Group.LORA_EXPERTS else LoRALinear
        wrapper = cls(modules[name], group_rank(linear_group(name), rank, expert_rank),
                      scale, keys[i])
        setattr(modules[parent], attr, wrapper)
        adapters += [wrapper[k] for k in LORA_PARAMS]
    mx.eval(adapters)       # only the adapters: a lazily loaded base stays unread
    return targets


def artifact_key(path: str) -> str:
    """A model parameter path as the artifact stores it: a LoRA wrapper's
    frozen base is the module the artifact names."""
    return path.replace(f".{LORA_BASE}.", ".")


def is_unstored(path: str) -> bool:
    """A trainable parameter no artifact tensor holds (UNSTORED_PARAMS)."""
    return path.rsplit(".", 1)[-1] in UNSTORED_PARAMS


def _is_decoder_stack(m: nn.Module) -> bool:
    """A module holding a `layers` list of modules and the token embedding
    (nn.Embedding or a quantized one): mlx-lm's `model.model`, a VLM's
    `language_model.model`. A vision tower has blocks but no token
    embedding, so it never qualifies."""
    layers = getattr(m, "layers", None)
    return (isinstance(layers, list) and bool(layers)
            and all(isinstance(layer, nn.Module) for layer in layers)
            and any(type(c).__name__.endswith("Embedding") for c in m.children().values()))


def layer_index(path: str, key: str) -> int | None:
    """The decoder layer a parameter `key` (a full dotted path) belongs to,
    for the decoder stack at parameter path `path`; None for anything else
    (another tower's `layers.N` is not a decoder layer)."""
    m = re.match(rf"{re.escape(path)}\.layers\.(\d+)\.", key)
    return int(m.group(1)) if m else None


def decoder_path(model: nn.Module) -> str:
    """The parameter-path prefix of the decoder stack holding `layers`
    ("model", "language_model.model"), found on the module tree, so it is
    the prefix the stack's PARAMETER names carry (a property alias such as
    qwen3_5's `Model.model` is not a parameter path). Raises DistillError
    when there is not exactly one."""
    found = [name for name, m in model.named_modules() if name and _is_decoder_stack(m)]
    if len(found) != 1:
        raise DistillError(f"expected one decoder stack (a `layers` list beside the token "
                           f"embedding), found {found or 'none'}")
    return found[0]


def decoder_stack(model: nn.Module) -> nn.Module:
    """The decoder stack holding `layers` (at `decoder_path`)."""
    m = model
    for part in decoder_path(model).split("."):
        m = getattr(m, part)
    return m


# ------------------------------------------------------------ graph calls
def detached(a: mx.array) -> mx.array:
    """`a` evaluated and cut from the graph that made it. Inside a gradient
    transformation every array is a tracer, and mlx keeps a tracer's inputs
    until the whole step is released: a decoded weight, a dW tile or a
    layer's activations would all stay alive at once (measured: one 512 MB
    expert weight per projection per layer on Qwen3.6-35B-A3B). A copy of
    the value has no inputs, so what made it is freed as soon as it is
    unreferenced. The copy goes through the host (unified memory; a
    bit-exact view, bf16 included)."""
    return _from_host(*_to_host(a))


def _to_host(a: mx.array) -> tuple[np.ndarray, mx.Dtype]:
    """`a` evaluated, as host bytes (a same-width unsigned view) and its dtype."""
    mx.eval(a)
    bits = {1: mx.uint8, 2: mx.uint16, 4: mx.uint32}[a.dtype.size]
    return np.array(a.view(bits)), a.dtype


def _from_host(host: np.ndarray, dtype: mx.Dtype) -> mx.array:
    """`_to_host`'s bytes as an array again, made in the calling thread."""
    return mx.array(host).view(dtype)


@functools.cache
def _untraced_worker() -> ThreadPoolExecutor:
    """The one thread `untraced` runs on, made on first use."""
    return ThreadPoolExecutor(1, thread_name_prefix="vqlab-untraced")


def untraced(fn: Callable[..., mx.array]) -> Callable[..., mx.array]:
    """fn on its arguments, computed on another thread and returned
    cut (`detached`): mlx's tracing state is per thread, so there fn runs
    outside any gradient transform its caller is in and takes the kernels
    it takes untraced (mx.fast sdpa's fused one). The arguments cross as
    host bytes and are rebuilt in the worker, in its own default stream
    (an array made in the caller's stream is refused there: "no
    Stream(gpu, 1) in current thread"); any other argument is passed as
    given."""
    def call(*args: object) -> mx.array:
        hosts = [_to_host(a) if isinstance(a, mx.array) else a for a in args]

        def run() -> tuple[np.ndarray, mx.Dtype]:
            return _to_host(fn(*(_from_host(*h) if isinstance(h, tuple) else h
                                 for h in hosts)))
        return _from_host(*_untraced_worker().submit(run).result())
    return call


def uncut(a: mx.array) -> mx.array:
    """`a` as it is: `detached`'s counterpart for a gradient transform that
    spans one decoder layer (the streamed step's). There an eager cut costs
    more than it frees: evaluating a tracer pins every upstream intermediate
    it was traced from, and a value_and_grad whose gradient is never read
    then runs the layer's whole backward in its forward sweep (Qwen3.8-27B
    VQ-3.9, a full-attention layer at 16384 tokens: the vjp at 58.7 GiB cut
    against 12.8 GiB lazy; the CLI's streamed 16384x1 step 85.5 -> 65.7 GiB
    peak, 738 -> 462 s, loss unchanged; what holds the remaining peak is
    not yet measured)."""
    return a


Cut = Callable[[mx.array], mx.array]


# a backward tile's float32 dW holds at most this many elements (64 MiB):
# the backward's peak above the forward is about one tile, whatever the
# layer's size
TILE_ELEMS = 1 << 24


class VQSpec(NamedTuple):
    """A VQ linear's static shape: what decoding a row of codes needs."""
    in_d: int
    out_d: int
    dim: int
    group_size: int
    pack_bits: int

    @classmethod
    def from_entry(cls, entry: dict) -> VQSpec:
        """A `vq_linear` / `vq_modules` config entry's spec."""
        refuse_trellis("this module", entry, "the differentiable VQ decode")
        return cls(int(entry["in"]), int(entry["out"]), int(entry["dim"]),
                   int(entry["group"]), int(entry.get("pack_bits") or 0))


def _codes_rows(codes: mx.array, spec: VQSpec) -> mx.array:
    """Stored code rows [R, *] -> one code per subvector [R, in_d/dim]."""
    if spec.pack_bits:
        return _unpack_rows(codes, spec.in_d // spec.dim, spec.pack_bits)
    return codes


def _gathered(codes: mx.array, codebook: mx.array, spec: VQSpec) -> mx.array:
    """codebook[codes] in fp16 [R, groups, group_size]: the runtime's gather."""
    rows = codes.shape[0]
    return codebook.astype(mx.float16)[codes.reshape(-1)].reshape(rows, -1, spec.group_size)


def _expert_rows(codes: mx.array, codebook: mx.array, experts: mx.array
                 ) -> tuple[mx.array, mx.array]:
    """Unpacked code rows [R, *] and a per-expert codebook stack [E, K, d]
    -> the same rows indexing one flat [E*K, d] codebook: each row's codes
    offset by its expert's K-block (`experts`: the expert of each equal run
    of rows, in order). A shared [K, d] codebook passes through."""
    if codebook.ndim == 2:
        return codes, codebook
    k = int(codebook.shape[1])
    base = mx.repeat(experts.astype(mx.uint32) * k, codes.shape[0] // experts.size)
    flat = codebook.reshape(-1, codebook.shape[-1])
    return codes.astype(mx.uint32) + base[:, None], flat


def _decode_rows(codes: mx.array, codebook: mx.array, scales: mx.array,
                 spec: VQSpec, offsets: mx.array | None = None) -> mx.array:
    """`vq_dense._decode` of unpacked code rows: the same ops in the same
    order, so the same fp16 weight [R, in_d]; `offsets` [R, groups] (the
    vq-offsets probe) added per group after the scale."""
    w = _gathered(codes, codebook, spec) * scales[..., None]
    if offsets is not None:
        w = w + offsets[..., None]
    return w.reshape(-1, spec.in_d)


def decode_weight(codes: mx.array, codebook: mx.array, scales: mx.array, spec: VQSpec,
                  offsets: mx.array | None = None,
                  experts: mx.array | None = None) -> mx.array:
    """A VQ module's whole weight as the training graph decodes it: stored
    codes [*lead, R, *] and scales [*lead, R, groups] (lead: the expert
    axis of a switch module, none for a dense one) -> fp16 [*lead, R, in_d].
    A per-expert codebook [E, K, d] is indexed by `experts` (the expert id
    of each lead entry; default all E in order)."""
    lead = scales.shape[:-1]
    rows = int(np.prod(lead))
    c = _codes_rows(codes.reshape(rows, -1), spec)
    if codebook.ndim == 3:
        ex = experts if experts is not None else mx.arange(lead[0], dtype=mx.uint32)
        c, codebook = _expert_rows(c, codebook, ex)
    off = None if offsets is None else offsets.reshape(rows, -1)
    return _decode_rows(c, codebook, scales.reshape(rows, -1), spec, off).reshape(
        *lead, spec.in_d)


def _row_grads(dw: mx.array, codes: mx.array, codebook: mx.array, scales: mx.array,
               spec: VQSpec, d_cb: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """One tile's dW [R, in_d] (float32) reduced onto its parameters without
    a dense weight: d scales [R, groups] = sum over the group of dW times
    the gathered codeword; d offsets [R, groups] = sum over the group of dW;
    d codebook += dW times the row's scale, scatter-added in float32 (native
    atomics; fp16's are a compare-and-swap loop that serialises on a skewed
    histogram's hot codes) at the codes. An offset does not enter the
    codebook's or the scales' gradient (W is linear in it)."""
    dw = dw.reshape(codes.shape[0], -1, spec.group_size)
    d_s = mx.sum(dw * _gathered(codes, codebook, spec).astype(mx.float32), axis=-1)
    d_g = (dw * scales[..., None].astype(mx.float32)).reshape(-1, spec.dim)
    return d_s, mx.sum(dw, axis=-1), d_cb.at[codes.reshape(-1)].add(d_g)


def _dense_forward(x: mx.array, codebook: mx.array, scales: mx.array, codes: mx.array,
                   spec: VQSpec, offsets: mx.array | None = None) -> mx.array:
    """VQLinear's decode-then-GEMM arm, whole weight, no kernel."""
    w = _decode_rows(_codes_rows(codes, spec), codebook, scales, spec, offsets)
    xf = x.reshape(-1, spec.in_d)
    return (xf @ w.T.astype(xf.dtype)).reshape(*x.shape[:-1], spec.out_d)


def _dense_backward(primals: tuple[mx.array, ...], cotangent: mx.array,
                    spec: VQSpec, want_dw: bool = False, cut: Cut = detached
                    ) -> tuple[mx.array, ...]:
    """dX, d codebook, d scales of `_dense_forward`, in tiles of output rows:
    each tile decodes its rows of W for dX = dY W and forms its rows of dW
    = dY^T X, reduced at once by `_row_grads`; neither W nor dW exists
    whole. A fifth primal is the vq-offsets, whose gradient is returned
    last. `want_dw` (the vq-latent straight-through) also returns dW
    itself, float32 [out, in], after everything else. Each tile's running
    sums are `cut` (`detached` under a whole-model transform, `uncut` under
    one layer's)."""
    x, codebook, scales, codes, *offsets = primals
    off = offsets[0] if offsets else None
    xf = x.reshape(-1, spec.in_d).astype(mx.float32)
    dy = cotangent.reshape(-1, spec.out_d).astype(mx.float32)
    d_x = mx.zeros(xf.shape, mx.float32)
    d_cb = mx.zeros(codebook.shape, mx.float32)
    d_s, d_b, d_w = [], [], []
    step = max(1, TILE_ELEMS // spec.in_d)
    for o0 in range(0, spec.out_d, step):
        rows = slice(o0, min(o0 + step, spec.out_d))
        c = _codes_rows(codes[rows], spec)
        w = _decode_rows(c, codebook, scales[rows], spec, None if off is None else off[rows])
        d_x = d_x + dy[:, rows] @ w.astype(mx.float32)
        dw = dy[:, rows].T @ xf
        ds_t, db_t, d_cb = _row_grads(dw, c, codebook, scales[rows], spec, d_cb)
        d_x, d_cb, ds_t, db_t = map(cut, (d_x, d_cb, ds_t, db_t))
        d_s.append(ds_t)
        d_b.append(db_t)
        if want_dw:
            d_w.append(cut(dw))
    grads = (d_x.astype(x.dtype).reshape(x.shape), d_cb.astype(codebook.dtype),
             mx.concatenate(d_s).astype(scales.dtype), mx.zeros_like(codes))
    if off is not None:
        grads = (*grads, mx.concatenate(d_b).astype(off.dtype))
    return (*grads, mx.concatenate(d_w)) if want_dw else grads


def _vq_spec(module: nn.Module, group_size: int) -> VQSpec:
    """A VQLinear / VQSwitchLinear's `VQSpec`."""
    return VQSpec(module.input_dims, module.output_dims, int(module.codebook.shape[1]),
                  group_size, int(module.pack_bits or 0))


def module_spec(module: nn.Module) -> VQSpec:
    """A VQ module's `VQSpec`: a dense one's own group size; a switch one's
    from its scales' width (its group_size attribute is the runtime's
    default, not necessarily the fit's)."""
    if is_switch(module):
        return _vq_spec(module, module.input_dims // int(module.vq_scales.shape[-1]))
    return _vq_spec(module, module.group_size)


def _offsets(module: nn.Module) -> tuple[mx.array, ...]:
    """The module's vq-offsets as a trailing primal, or none."""
    return (module[OFFSETS],) if OFFSETS in module else ()


def _latent_call(self, x: mx.array) -> mx.array:
    """A vq-latent VQLinear in train mode: the forward runs the codes the
    latent last chose (`reassign_codes`; unpacked, so pack_bits 0), and the
    latent, a primal the forward does not read, receives dW whole: the
    straight-through estimator, dL/d latent = dL/d W_q, plus the
    commitment pull when beta > 0 (its loss is not in the reported one)."""
    spec = _vq_spec(self, self.group_size)._replace(pack_bits=0)
    beta = getattr(self, _COMMIT, 0.0)

    def backward(primals, cot, _out):
        x, codebook, scales, codes, latent = primals
        *grads, d_w = _dense_backward((x, codebook, scales, codes), cot, spec, want_dw=True)
        if beta:
            w_q = _decode_rows(codes, codebook, scales, spec).astype(mx.float32)
            d_w = d_w + (2.0 * beta / latent.size) * (latent.astype(mx.float32) - w_q)
        return (*grads, d_w.astype(latent.dtype))
    fn = mx.custom_function(lambda x, cb, s, c, _lat: detached(
        _dense_forward(x, cb, s, c, spec)))
    fn.vjp(backward)
    return fn(x, self.codebook, self.vq_scales, getattr(self, _CODES), self[LATENT])


def dense_graph_call(self, x: mx.array, cut: Cut = detached) -> mx.array:
    """VQLinear in train mode: `_dense_forward` with the tiled backward, its
    forward value and backward tiles `cut` (`uncut` for a one-layer
    transform, `layer_graph_calls`). A vq-latent module keeps the eager
    cut either way, as do the switch, skip-zero and staged calls: the same
    pattern, not yet measured under a one-layer transform."""
    if LATENT in self:
        return _latent_call(self, x)
    spec = _vq_spec(self, self.group_size)
    fn = mx.custom_function(lambda *a: cut(_dense_forward(*a[:4], spec, *a[4:])))
    fn.vjp(lambda primals, cot, _out: _dense_backward(primals, cot, spec, cut=cut))
    return fn(x, self.codebook, self.vq_scales, self.codes, *_offsets(self))


def layer_dense_graph_call(self, x: mx.array) -> mx.array:
    """`dense_graph_call` with no eager cut: a one-layer transform's."""
    return dense_graph_call(self, x, cut=uncut)


def _compute_dtype() -> mx.Dtype:
    """The runtime's fp16 compute; the CPU's gather_mm is fp32-only."""
    return mx.float16 if mx.default_device() == mx.gpu else mx.float32


# experts -> their (codes, scales) rows [n, out, *]: a skip-zero module's
# expansion through its row table (`skipzero_rows`); None gathers the stored
# [E, out, *] stacks
ExpertRows = Callable[[mx.array], tuple[mx.array, mx.array]]


def _expert_stacks(codes: mx.array, scales: mx.array, experts: mx.array,
                   rows: ExpertRows | None) -> tuple[mx.array, mx.array]:
    """The (codes, scales) rows of `experts`, through `rows` when given."""
    return rows(experts) if rows is not None else (codes[experts], scales[experts])


def _switch_forward(x: mx.array, codebook: mx.array, scales: mx.array, codes: mx.array,
                    sel: mx.array, rhs: mx.array, spec: VQSpec,
                    sorted_indices: bool, offsets: mx.array | None = None,
                    rows: ExpertRows | None = None) -> mx.array:
    """VQSwitchLinear's routed arm: decode the experts `sel` names, then
    gather_mm with `rhs` (each pair's position in `sel`), the runtime's fp16
    compute and output cast. `codebook` is shared [K, d] or per expert
    [E, K, d]; `rows` reads the experts' rows (`ExpertRows`)."""
    c, sc = _expert_stacks(codes, scales, sel, rows)
    w = decode_weight(c, codebook, sc, spec,
                      None if offsets is None else offsets[sel], sel)
    ct = _compute_dtype()
    y = mx.gather_mm(x.astype(ct), w.swapaxes(-1, -2).astype(ct), rhs_indices=rhs,
                     sorted_indices=sorted_indices)
    return y.astype(x.dtype)


def _sum_to(a: mx.array, shape: tuple[int, ...]) -> mx.array:
    """`a` summed over the axes broadcasting expanded from `shape`."""
    lead = a.ndim - len(shape)
    axes = [*range(lead), *(lead + i for i, n in enumerate(shape)
                            if n == 1 and a.shape[lead + i] != 1)]
    return mx.sum(a, axis=axes, keepdims=True).reshape(shape) if axes else a


def _switch_backward(primals: tuple[mx.array, ...], cotangent: mx.array,
                     pairs: np.ndarray, spec: VQSpec, want_dw: bool = False,
                     frozen: bool = False, rows: ExpertRows | None = None
                     ) -> tuple[mx.array, ...]:
    """dX, d codebook, d scales of `_switch_forward`, a chunk of routed
    experts at a time: (token, expert) pairs are sorted by expert, so a
    chunk's pairs are one contiguous run; the chunk decodes its experts for
    dX (gather_mm) and forms each expert's dW from its own pairs only
    (segmented_mm), reduced at once by `_row_grads`. `pairs` is the routed
    position (in `sel`) of every pair, host-side. Unrouted experts get
    exactly zero scales (and offsets, and per-expert codebook) gradient. A
    seventh primal is the vq-offsets, whose gradient is returned last.
    `want_dw` (the vq-latent straight-through) also returns each routed
    expert's dW, float32 [n_used, out, in] in `sel`'s order, after
    everything else. `frozen` (a module no group trains) forms dX only: no
    dW, its parameters' gradients exactly zero; `rows` reads a chunk's
    expert rows as the forward did."""
    x, codebook, scales, codes, sel, rhs, *offsets = primals
    off = offsets[0] if offsets else None
    m = x.shape[-2]
    n_pairs, n_used = pairs.size, int(sel.shape[0])
    order = np.argsort(pairs.reshape(-1), kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(pairs.reshape(-1), minlength=n_used))])
    if not frozen:
        xs = mx.broadcast_to(x, (*pairs.shape, m, spec.in_d)).reshape(n_pairs, m, spec.in_d)
        xs = xs[mx.array(order)].astype(mx.float32)
    dys = cotangent.reshape(n_pairs, m, spec.out_d)[mx.array(order)].astype(mx.float32)
    d_cb = mx.zeros((int(np.prod(codebook.shape[:-1])), spec.dim), mx.float32)
    d_s, d_b, d_xs, d_w = [], [], [], []
    step = max(1, TILE_ELEMS // (spec.out_d * spec.in_d))
    for e0 in range(0, n_used, step):
        e1 = min(e0 + step, n_used)
        lo, hi = int(bounds[e0]), int(bounds[e1])
        n_rows = (e1 - e0) * spec.out_d
        c_e, sc_e = _expert_stacks(codes, scales, sel[e0:e1], rows)
        c, cb = _expert_rows(_codes_rows(c_e.reshape(n_rows, -1), spec), codebook, sel[e0:e1])
        sc = sc_e.reshape(n_rows, -1)
        ob = None if off is None else off[sel[e0:e1]].reshape(n_rows, -1)
        w = _decode_rows(c, cb, sc, spec, ob).reshape(e1 - e0, spec.out_d, spec.in_d)
        local = mx.array((pairs.reshape(-1)[order[lo:hi]] - e0).astype(np.uint32))
        d_xs.append(detached(mx.gather_mm(dys[lo:hi], w.astype(mx.float32),
                                           rhs_indices=local, sorted_indices=True)))
        if frozen:
            continue
        seg = mx.array(np.stack([bounds[e0:e1] - lo, bounds[e0 + 1:e1 + 1] - lo], -1) * m)
        dw = mx.segmented_mm(dys[lo:hi].reshape(-1, spec.out_d).T,
                             xs[lo:hi].reshape(-1, spec.in_d), seg.astype(mx.uint32))
        ds_t, db_t, d_cb = _row_grads(dw.reshape(n_rows, spec.in_d), c, cb, sc, spec,
                                      d_cb)
        ds_t, db_t, d_cb = map(detached, (ds_t, db_t, d_cb))
        d_s.append(ds_t)
        d_b.append(db_t)
        if want_dw:
            d_w.append(detached(dw.reshape(e1 - e0, spec.out_d, spec.in_d)))
    d_x = mx.concatenate(d_xs)[mx.array(np.argsort(order))]
    d_x = _sum_to(d_x.reshape(*pairs.shape, m, spec.in_d), x.shape)

    def routed(parts: list[mx.array], like: mx.array) -> mx.array:
        """Per routed expert rows -> the whole [E, out, groups] gradient."""
        if not parts:
            return mx.zeros_like(like)
        return mx.zeros(like.shape, mx.float32).at[sel].add(
            mx.concatenate(parts).reshape(n_used, *like.shape[1:])).astype(like.dtype)
    grads = (d_x.astype(x.dtype), d_cb.reshape(codebook.shape).astype(codebook.dtype),
             routed(d_s, scales),
             mx.zeros_like(codes), mx.zeros_like(sel), mx.zeros_like(rhs))
    if off is not None:
        grads = (*grads, routed(d_b, off))
    return (*grads, mx.concatenate(d_w)) if want_dw else grads


def switch_graph_call(self, x: mx.array, indices: mx.array,
                      sorted_indices: bool = False) -> mx.array:
    """VQSwitchLinear in train mode: `_switch_forward` over the experts the
    batch routes to (an unrouted one is absent from the graph) with the
    chunked backward; through its private `expert_codebooks` when it has them."""
    spec = module_spec(self)
    idx = np.array(indices)
    used = np.unique(idx)
    remap = np.zeros(int(self.num_experts), dtype=np.uint32)
    remap[used] = np.arange(len(used), dtype=np.uint32)
    pairs = remap[idx]
    sel = mx.array(used.astype(np.uint32))
    if self.skipzero:
        return _skipzero_call(self, x, sel, pairs, spec, sorted_indices
                              ).reshape(*indices.shape, 1, spec.out_d)
    if LATENT in self:
        y = _switch_latent_call(self, x, sel, mx.array(pairs), pairs, spec, sorted_indices)
        return y.reshape(*indices.shape, 1, spec.out_d)
    fn = mx.custom_function(lambda *a: detached(
        _switch_forward(*a[:6], spec, sorted_indices, *a[6:])))
    fn.vjp(lambda primals, cot, _out: _switch_backward(primals, cot, pairs, spec))
    codebook = self.get(EXPERT_CODEBOOKS, self.codebook)
    y = fn(x, codebook, self.vq_scales, self.codes, sel, mx.array(pairs), *_offsets(self))
    return y.reshape(*indices.shape, 1, spec.out_d)


def init_stage_alpha(m: nn.Module, mode: str) -> None:
    """Give staged module `m` its train-only stage factors, all ones (step
    0 is the base): [S] under "scalar", [S, E, out] under "row"
    (STAGE_ALPHA_MODES)."""
    if mode not in STAGE_ALPHA_MODES:
        raise DistillError(f"--stage-alpha {mode!r}: one of {', '.join(STAGE_ALPHA_MODES)}")
    shape = (m.n_stages,) if mode == "scalar" else (m.n_stages, m.num_experts, m.output_dims)
    setattr(m, STAGE_ALPHA, mx.ones(shape, dtype=mx.float32))


def staged_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """(path, module) of every staged expert stack with stages, by path."""
    return sorted(((n, m) for n, m in model.named_modules()
                   if type(m).__name__ == STAGED_SWITCH and m.n_stages), key=lambda t: t[0])


def init_stage_alphas(model: nn.Module, mode: str) -> int:
    """`init_stage_alpha` on every staged module of `model` -> how many;
    DistillError when the model has none (not a staged artifact)."""
    mods = staged_modules(model)
    if not mods:
        raise DistillError("stage-alpha: this model has no refinement stages "
                           "(config vq_stages); train a staged artifact")
    for _, m in mods:
        init_stage_alpha(m, mode)
    return len(mods)


# a staged module's training-graph state (an instance attribute, never a
# parameter): how many of its stages the forward serves; absent = all
_STAGES_ON = "_stages_on"


def _stage_rng(seed: int, step: int, path: str) -> np.random.Generator:
    """The stage-dropout draw of one module at one step, from the run's seed,
    the step and the module's path alone: any process (in memory, streamed,
    one pipeline stage) draws the same states for the modules it holds."""
    return np.random.default_rng([seed, step, zlib.crc32(path.encode())])


def stage_dropout_states(paths: Sequence[tuple[str, int]], p: float, seed: int,
                         step: int) -> dict[str, int]:
    """Per (module path, its stage count): the stages it serves at `step`
    under stage dropout `p`. Each stage is drawn off with probability p, and
    the module serves the stages BELOW its first off one (nested states)."""
    out = {}
    for path, n in paths:
        off = np.flatnonzero(_stage_rng(seed, step, path).random(n) < p)
        out[path] = int(off[0]) if off.size else n
    return out


@contextlib.contextmanager
def stages_on(model: nn.Module, states: Mapping[str, int] | int | None) -> Iterator[None]:
    """While open, each staged module of `model` serves only its first
    states[path] stages (an int: every module that many, 0 the base alone;
    None: all), in the training graph (`staged_graph_call`)."""
    mods = staged_modules(model)
    try:
        for path, m in mods:
            n = states if states is None or isinstance(states, int) else states[path]
            object.__setattr__(m, _STAGES_ON, n)
        yield
    finally:
        for _, m in mods:
            object.__setattr__(m, _STAGES_ON, None)


def staged_graph_call(self, x: mx.array, indices: mx.array,
                      sorted_indices: bool = False) -> mx.array:
    """A staged expert stack in train mode: the base's graph call plus each
    served stage's (`stages_on`; its own VQSwitchLinear over the base's
    scales and row table, runtime/vq_stage.py), each stage's output times its
    stored row alpha and its `stage_alpha` factor, summed in fp32 and
    rounded once to the input dtype, as the runtime sums them."""
    y = switch_graph_call(self, x, indices, sorted_indices)
    alpha = self.get(STAGE_ALPHA)
    n = getattr(self, _STAGES_ON, None)
    stages = self._stage_modules()
    acc = y.astype(mx.float32)
    for k, st in enumerate(stages[:len(stages) if n is None else n]):
        t = switch_graph_call(st, x, indices, sorted_indices).astype(mx.float32)
        ra = self[f"stage{k}"].get(vq_stage.ROW_ALPHA)
        t = t if ra is None else vq_stage.row_scaled(t, ra, indices)
        if alpha is not None:
            t = t * alpha[k] if alpha.ndim == 1 else vq_stage.row_scaled(t, alpha[k], indices)
        acc = acc + t
    return acc.astype(y.dtype)


def skipzero_expand(table: mx.array, compact: mx.array) -> mx.array:
    """Row-table rows int32 [..., OUT] (`vq_switch.skipzero_row_table`,
    -1 = dead) and compact live rows [NLIVE, W] -> the plain [..., OUT, W]
    layout: a dead row all zero (code 0, scale +0, the stage-1 form the
    row-table kernels are byte-equal to, docs/SKIPZERO.md); no live row at
    all -> zeros. The row-table form of the stage-1 shim's
    `skipzero_load.expand_mx` (which takes the bit mask). It lives here, not
    beside skipzero_row_table: runtime/ ships verbatim in bundles and its
    bytes are frozen (tests/test_runtime_frozen.py), and the shim, copied
    into bundles alone, cannot import either."""
    shape = (*table.shape, *compact.shape[1:])
    if compact.shape[0] == 0:
        return mx.zeros(shape, dtype=compact.dtype)
    rows = mx.take(compact, mx.maximum(table, 0).reshape(-1), axis=0).reshape(shape)
    return mx.where((table >= 0)[..., None], rows, mx.zeros((1,), dtype=compact.dtype))


def skipzero_rows(self, experts: mx.array) -> tuple[mx.array, mx.array]:
    """A skip-zero VQSwitchLinear's codes and scales for `experts`, expanded
    through its row table to the plain [n, out, *] layout (`skipzero_expand`)."""
    table = self.row_table[experts]
    return skipzero_expand(table, self.codes), skipzero_expand(table, self.vq_scales)


def _skipzero_call(self, x: mx.array, sel: mx.array, pairs: np.ndarray, spec: VQSpec,
                   sorted_indices: bool) -> mx.array:
    """A skip-zero VQSwitchLinear in train mode, always frozen (`unfreeze`
    refuses to train one): `_switch_forward` with the routed experts' rows
    expanded inside it (`skipzero_rows`; the compact tensors are the
    primals, so no expansion outlives the forward), the chunked backward
    re-expanding a chunk at a time and forming dX only."""
    rows = functools.partial(skipzero_rows, self)
    fn = mx.custom_function(lambda *a: detached(
        _switch_forward(*a, spec, sorted_indices, rows=rows)))
    fn.vjp(lambda primals, cot, _out: _switch_backward(primals, cot, pairs, spec,
                                                       frozen=True, rows=rows))
    return fn(x, self.codebook, self.vq_scales, self.codes, sel, mx.array(pairs))


def _switch_latent_call(self, x: mx.array, sel: mx.array, rhs: mx.array, pairs: np.ndarray,
                        spec: VQSpec, sorted_indices: bool) -> mx.array:
    """A vq-latent VQSwitchLinear in train mode: `_switch_forward` on the
    codes the latent last chose (unpacked, so pack_bits 0), the latent a
    primal the forward does not read; its gradient is the routed experts'
    dW from `_switch_backward` placed at their rows of [E, out, in] (zero
    for an unrouted expert), plus the commitment pull on the routed ones
    when beta > 0."""
    spec = spec._replace(pack_bits=0)
    beta = getattr(self, _COMMIT, 0.0)

    def backward(primals, cot, _out):
        *grads, d_w = _switch_backward(primals[:6], cot, pairs, spec, want_dw=True)
        latent, s = primals[6], primals[1:4]
        if beta:
            w_q = decode_weight(s[2][sel], s[0], s[1][sel], spec).astype(mx.float32)
            d_w = d_w + (2.0 * beta / latent.size) * (latent[sel].astype(mx.float32) - w_q)
        # in the latent's dtype: an fp32 stack would be twice a bf16 latent
        d_lat = mx.zeros(latent.shape, latent.dtype).at[sel].add(d_w.astype(latent.dtype))
        return (*grads, d_lat)
    fn = mx.custom_function(lambda *a: detached(
        _switch_forward(*a[:6], spec, sorted_indices)))
    fn.vjp(backward)
    return fn(x, self.codebook, self.vq_scales, getattr(self, _CODES), sel, rhs, self[LATENT])


# ------------------------------------------------------ vq-latent (STE)
class LatentInit(enum.Enum):
    """Where a vq-latent weight starts."""
    TEACHER = "teacher"    # the bf16 weight the artifact was fit from
    RECON = "recon"        # the artifact's own scale * codebook[codes]


def unpacked_codes(codes: mx.array, spec: VQSpec) -> mx.array:
    """A VQ module's stored codes as one code per subvector, uint16
    ([out, in/dim] dense, [E, out, in/dim] switch: the re-assignment's form)."""
    lead = tuple(codes.shape[:-2])      # the expert axis (none for a dense module)
    rows = _codes_rows(codes.reshape(-1, codes.shape[-1]), spec)
    return rows.reshape(*lead, spec.out_d, -1).astype(mx.uint16)


def reconstruction(codes: mx.array, codebook: mx.array, scales: mx.array,
                   spec: VQSpec) -> mx.array:
    """scale * codebook[codes] in float32 ([*lead, out, in]) from unpacked
    codes: the weight the codes name, exactly (no fp16 product), so its
    nearest codes are the codes themselves."""
    lead = tuple(codes.shape[:-1])
    w = codebook.astype(mx.float32)[codes.reshape(-1)].reshape(*lead, -1, spec.group_size)
    return (w * scales.astype(mx.float32)[..., None]).reshape(*lead[:-1], -1, spec.in_d)


def nearest_codes(latent: mx.array, codebook: mx.array, scales: mx.array, spec: VQSpec,
                  keep: mx.array) -> mx.array:
    """The re-assignment: each d-subvector of latent / scale -> its nearest
    codebook entry (squared distance, `kmeans.assign_mx`, the fitters' own),
    uint16 shaped like `keep` ([out, in/dim], or [E, out, in/dim] for an
    expert stack, one expert at a time so the distances stay one expert's).
    A zero-scale group decodes to zero whatever it holds, so it keeps its
    codes from `keep` (otherwise its latent's noise would count as switches)."""
    if latent.ndim == 3:
        return mx.stack([nearest_codes(latent[e], codebook, scales[e], spec, keep[e])
                         for e in range(latent.shape[0])])
    s = scales.astype(mx.float32)
    zero = s == 0
    v = latent.astype(mx.float32).reshape(spec.out_d, -1, spec.group_size) \
        / mx.where(zero, 1.0, s)[..., None]
    codes = assign_mx(v.reshape(-1, spec.dim), codebook.astype(mx.float32))
    codes = codes.reshape(spec.out_d, -1).astype(mx.uint16)
    per_group = spec.group_size // spec.dim
    out = mx.where(mx.repeat(zero, per_group, axis=-1), keep, codes)
    mx.eval(out)
    return out


def stored_codes(codes: mx.array, spec: VQSpec, like: mx.array) -> mx.array:
    """Unpacked codes ([out, in/dim] or [E, out, in/dim]) in the artifact's
    own stored form (`like`, the base's codes tensor): packed as the fitters
    pack them (`runtime/vq_pack.pack`) when spec.pack_bits, else `like`'s
    dtype."""
    if spec.pack_bits:
        c = np.array(codes)
        packed = vq_pack.pack(c if c.ndim == 3 else c[None], spec.pack_bits)
        out = mx.array(packed if c.ndim == 3 else packed[0])
    else:
        out = codes.astype(like.dtype)
    if out.shape != like.shape or out.dtype != like.dtype:
        raise DistillError(f"re-assigned codes {out.shape} {out.dtype} do not match the "
                           f"artifact's {like.shape} {like.dtype}")
    return out


def teacher_key(module: str, index: dict) -> str:
    """The teacher tensor a dense VQ module was fit from: `<module>.weight`,
    or a dense family's fitter spelling of it (`registry.DENSE_REMAP`),
    whichever the teacher holds; DistillError unless exactly one does."""
    names = {f"{n}.weight" for n in (module, *dense_fitter_names(module, None))}
    found = sorted(n for n in names if n in index)
    if not found:
        raise DistillError(f"{module}: the teacher holds no dense spelling of it "
                           f"(looked for {sorted(names)})")
    if len(found) > 1:
        raise DistillError(f"{module}: the teacher holds {found}, an ambiguous match")
    return found[0]


# a switch module's path: its decoder layer and projection
_SWITCH_PATH = re.compile(r".*\.layers\.(?P<li>\d+)\..*\.(?P<proj>\w+)$")


def teacher_experts(module: str, index: dict) -> tuple[int, str, dict]:
    """How the teacher holds the expert stack a switch module was fit from
    -> (layer, projection, an expert_src family layout): the module's own
    `<module>.weight` [E, out, in] (an MLX-format teacher), or the source
    layout of every MoE family (`registry.FAMILY`, the fitters' table)
    whose member name the path carries and whose key for this layer the
    teacher holds; DistillError unless exactly one layout matches."""
    m = _SWITCH_PATH.fullmatch(module)
    if m is None:
        raise DistillError(f"{module}: not a decoder layer's expert stack")
    li, proj = int(m["li"]), m["proj"]
    # keyed by the tensor read and the half taken: two families spelling the
    # same layout are one match
    layouts = {}
    if f"{module}.weight" in index:
        layouts[(f"{module}.weight", None)] = {"src_key": f"{module}.weight",
                                               "proj": {proj: (proj, None)}}
    for fam in FAMILY.values():
        if fam.get("target_substr", "\0") not in module or proj not in fam.get("proj", {}):
            continue
        key, half = fam["proj"][proj]
        slot = expert_src.src_layer(fam, index, li)
        if (src := fam["src_key"].format(li=slot, key=key, e=0)) in index:
            layouts.setdefault((src, half), fam)
    if len(layouts) != 1:
        raise DistillError(f"{module}: the teacher matches {len(layouts) or 'no'} expert "
                           "layouts")
    return li, proj, next(iter(layouts.values()))


def teacher_weight(teacher: Path, index: dict, module: str, spec: VQSpec,
                   experts: int | None = None) -> mx.array:
    """The teacher's float32 weight for `module`: [out, in] by `teacher_key`,
    or for a switch module (`experts`) its [E, out, in] stack by
    `teacher_experts` through the fitters' loader (expert_src); read on the
    CPU stream with the eval inside (FINDINGS IV.1). It must have the
    module's shape."""
    want = (spec.out_d, spec.in_d) if experts is None else (experts, spec.out_d, spec.in_d)
    try:
        key, w = teacher_tensor(teacher, index, module, switch=experts is not None)
    except DistillError as e:       # resolution only: the shape check below has no such hint
        raise DistillError(f"{e}; give --latent-init recon") from e
    with mx.stream(mx.cpu):
        w = w.astype(mx.float32)
        mx.eval(w)
    if tuple(w.shape) != want:
        raise DistillError(f"{key} is {tuple(w.shape)}, {module} is {want}")
    return w


def teacher_tensor(teacher: Path | str, index: Mapping, module: str,
                   switch: bool) -> tuple[str, mx.array]:
    """(key, the teacher's weight for `module` in its stored dtype, evaluated
    on the CPU stream), for the tools that read a teacher by an artifact's
    module name (distill's latent start, reselect / refine / lowrank-probe
    through `reselect.target_tensor`): a dense module by `teacher_key`
    (`<module>.weight` or a `registry.DENSE_REMAP` spelling), a switch
    module's [E, out, in] stack by `teacher_experts` (its `<module>.weight`
    or a `registry.FAMILY` layout) through the fitters' loader (expert_src).
    geo-build and fit-additive read theirs by family name instead
    (`geo_build.teacher_weight`). `index` maps keys to shard paths
    (relative to `teacher`, or absolute). DistillError when it does not
    resolve, an unfused stack with missing or gapped experts included."""
    with mx.stream(mx.cpu):
        if not switch:
            key = teacher_key(module, index)
            w = mx.load(str(Path(teacher) / index[key]))[key]
        else:
            li, proj, fam = teacher_experts(module, index)
            key = fam["src_key"]
            try:
                w = expert_src.load_expert_stack(teacher, index, fam, li, proj)
            except (KeyError, ValueError) as e:
                raise DistillError(f"{module}: the teacher's {key} experts do not "
                                   f"read ({e})") from e
        mx.eval(w)
    return key, w


def is_vq_module(m: nn.Module) -> bool:
    """A module vq-latent gives a latent: a dense or switch VQ linear."""
    return type(m).__name__ in GRAPH_CALLS


def latent_source(model: nn.Module, init: LatentInit, teacher: Path | None = None,
                  dtype: mx.Dtype = mx.float32) -> Callable[[str], mx.array]:
    """module path -> that VQ module's initial latent in `dtype` (`init`: its
    teacher weight, or the reconstruction of the codes it holds NOW, so a
    streamed layer reads it once its weights are paged in). The one place a
    latent's start is computed, whole or a layer at a time."""
    index = Artifact.open(teacher).index if init is LatentInit.TEACHER else {}
    modules = dict(model.named_modules())

    def start(name: str) -> mx.array:
        m = modules[name]
        spec = module_spec(m)
        switch = is_switch(m)
        if init is LatentInit.TEACHER:
            w = teacher_weight(teacher, index, name, spec,
                               int(m.num_experts) if switch else None)
        else:
            w = reconstruction(unpacked_codes(m.codes, spec), m.codebook, m.vq_scales, spec)
        w = w.astype(dtype)
        mx.eval(w)
        return w
    return start


# a deferred latent: the parameter exists (so it unfreezes, has a dtype and a
# run-record entry) but holds nothing until its layer's page supplies it
DEFERRED = (0,)


def bind_codes(m: nn.Module, codes: mx.array | None) -> None:
    """Set the codes a latent module's forward runs (None: unbound)."""
    object.__setattr__(m, _CODES, codes)


def parse_layers(spec: str) -> frozenset[int] | None:
    """`--latent-layers` (util.ranges: "a-b" inclusive, "a" alone, "0-3,7")
    -> the decoder layers that get a latent; "" -> None, every layer."""
    if not spec:
        return None
    try:
        layers = parse_ranges(spec)
    except ValueError:
        raise DistillError(f"--latent-layers {spec!r} is not a-b[,c...]") from None
    if not layers:
        raise DistillError(f"--latent-layers {spec!r}: names no layer")
    return frozenset(layers)


def init_latents(model: nn.Module, init: LatentInit, teacher: Path | None = None,
                 commit: float = 0.0, defer: bool = False, dtype: mx.Dtype = mx.float32,
                 layers: frozenset[int] | None = None) -> int:
    """Give every VQ linear (dense and switch; with `layers`, only those of
    that decoder band, the rest keep their codes frozen) its `vq_latent` in
    `dtype` from `latent_source` and its straight-through state: the codes
    its forward runs (the artifact's, until the first `reassign_codes`) and
    the commitment beta. `defer` (a disk-streamed run, whose latents never
    fit at once) leaves every latent DEFERRED and the codes unbound: the
    streamed pager fills a layer's from `latent_source` and binds its codes
    as it pages it in. Returns the module count."""
    start = None if defer else latent_source(model, init, teacher, dtype)
    path = decoder_path(model) if layers is not None else ""
    n = 0
    for name, m in model.named_modules():
        if not is_vq_module(m):
            continue
        if layers is not None and layer_index(path, f"{name}.") not in layers:
            continue
        refuse_skipzero(name, m, {Group.VQ_LATENT})
        if defer:
            setattr(m, LATENT, mx.zeros(DEFERRED, dtype))
            bind_codes(m, None)
        else:
            setattr(m, LATENT, start(name))
            codes = unpacked_codes(m.codes, module_spec(m))
            mx.eval(codes)
            bind_codes(m, codes)
        object.__setattr__(m, _COMMIT, float(commit))
        n += 1
    if not n:
        raise DistillError("vq-latent found no VQ linear in this model"
                           + (f" in layers {sorted(layers)}" if layers else ""))
    return n


def latent_modules(root: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """(path under `root`, module) of every module carrying a latent."""
    for name, m in root.named_modules():
        if LATENT in m:
            yield name, m


def latent_params(root: nn.Module) -> dict[str, mx.array]:
    """Every latent under `root` by its parameter path (the model's own
    arrays, not copies)."""
    return {f"{name}.{LATENT}": m[LATENT] for name, m in latent_modules(root)}


def bound_codes(m: nn.Module) -> mx.array | None:
    """The codes a latent module's forward runs now (None: unbound)."""
    return getattr(m, _CODES, None)


def release_latents(root: nn.Module) -> None:
    """A streamed layer paged out: its latents back to DEFERRED and its codes
    unbound, so nothing of it stays resident."""
    for _, m in latent_modules(root):
        setattr(m, LATENT, mx.zeros(DEFERRED, m[LATENT].dtype))
        bind_codes(m, None)


def release_stages(root: nn.Module) -> None:
    """A streamed layer paged out: each staged module under `root` drops its
    per-stage modules, which hold the evaluated scales, row table and every
    stage's codes and codebook (runtime/vq_stage.py), so none stays resident."""
    for _, m in root.named_modules():
        if type(m).__name__ == STAGED_SWITCH:
            m.clear_stage_cache()


def reassign_codes(root: nn.Module) -> dict:
    """Every latent module's codes under `root` (the model, or one streamed
    layer) re-chosen from its current latent, scales and codebook
    (`nearest_codes`); returns the code count and how many differ from the
    artifact's and from the previous assignment (and those as fractions)."""
    total = vs_base = vs_prev = 0
    for _, m in latent_modules(root):
        prev = bound_codes(m)
        spec = module_spec(m)
        new = nearest_codes(m[LATENT], m.codebook, m.vq_scales, spec, prev)
        a, b = mx.sum(new != unpacked_codes(m.codes, spec)), mx.sum(new != prev)
        mx.eval(a, b)
        object.__setattr__(m, _CODES, new)
        total += new.size
        vs_base += int(a.item())
        vs_prev += int(b.item())
    return code_record(total, vs_base, vs_prev)


def latents_as_codes(root: nn.Module, params: dict[str, mx.array], prefix: str = ""
                     ) -> dict[str, mx.array]:
    """`params` with every latent of `root`'s modules (keys `prefix` + path)
    replaced by its exportable form: the argmin codes of latent / scale
    (`nearest_codes`, zero-scale groups the base's), stored as the base
    stores codes, under `<module>.codes`. `root` must hold the params' scales
    and codebooks (applied). What a snapshot, best and final keep: a fraction
    of the latent's bytes, and what export writes anyway. One module at a
    time, so only one latent's fp32 view is alive."""
    out = {k: v for k, v in params.items() if k.rsplit(".", 1)[-1] != LATENT}
    for name, m in latent_modules(root):
        key = f"{prefix}{name}.{LATENT}"
        if key not in params:
            continue
        spec = module_spec(m)
        new = nearest_codes(params[key], m.codebook, m.vq_scales, spec,
                            unpacked_codes(m.codes, spec))
        out[f"{prefix}{name}.codes"] = stored_codes(new, spec, m.codes)
        mx.eval(out[f"{prefix}{name}.codes"])
    return out


def code_record(total: int, vs_base: int, vs_prev: int) -> dict:
    """codes.jsonl's record of one re-assignment (counts and fractions)."""
    return {"codes": total, "n_vs_base": vs_base, "n_vs_prev": vs_prev,
            "changed_vs_base": vs_base / max(total, 1),
            "changed_vs_prev": vs_prev / max(total, 1)}


GRAPH_CALLS: dict[str, Callable] = {
    "VQLinear": dense_graph_call, "VQSwitchLinear": switch_graph_call,
    STAGED_SWITCH: staged_graph_call}


def layer_graph_calls(layer_vjp: bool) -> dict[str, Callable]:
    """The graph calls for a transform over the whole model (GRAPH_CALLS) or
    over one layer (`layer_vjp`: the dense call uncut, `uncut`)."""
    return {**GRAPH_CALLS, "VQLinear": layer_dense_graph_call} if layer_vjp else GRAPH_CALLS


def _refuse(name: str):
    def fused(*_args, **_kw):
        raise FusedKernelCalled(f"{name} reached in train mode: the fused kernels are not "
                                f"differentiable and must not run while training")
    return fused


def _layer_classes(model: nn.Module) -> list[type]:
    """Every distinct decoder-layer class of the model's decoder stack (a
    hybrid arch may mix them), for per-layer gradient checkpointing; none
    for a model without a decoder stack."""
    try:
        layers = decoder_stack(model).layers
    except DistillError:
        return []
    return list(dict.fromkeys(type(layer) for layer in layers))


def _has_linear_attention(model: nn.Module) -> bool:
    """Whether any decoder layer carries a linear-attention block."""
    try:
        return any(hasattr(layer, "linear_attn") for layer in decoder_stack(model).layers)
    except DistillError:
        return False


def _mlp_classes(model: nn.Module) -> list[type]:
    """Every distinct class of the decoder layers' `mlp` (a dense MLP or a
    sparse MoE block: position-wise in every arch, routing included)."""
    try:
        layers = decoder_stack(model).layers
    except DistillError:
        return []
    return list(dict.fromkeys(type(layer.mlp) for layer in layers if hasattr(layer, "mlp")))


def vjp_primals(primals: mx.array | Sequence[mx.array]) -> list[mx.array]:
    """A custom function's vjp primals (or cotangents) as a list: MLX passes
    a lone one unwrapped, which is what a block with nothing trainable (a frozen
    decoder layer outside a --latent-layers band, a LoRA-attention run's
    MLP) has, and iterating that array would walk x's rows."""
    return list(primals) if isinstance(primals, (tuple, list)) else [primals]


def bounded_chunks(fn: Callable[[slice, mx.array, list[mx.array]], mx.array],
                   x: mx.array, summed: list[mx.array], chunk: int, axis: int) -> mx.array:
    """fn(cut, x[cut], summed) over chunks of `chunk` positions on `axis`
    of x, as ONE custom function whose vjp recomputes each chunk, takes its
    vjp, keeps its x gradient and adds its `summed` gradients into one fp32
    running sum; each chunk's forward and recompute made to depend on the
    previous chunk's results (mx.depends), so mlx runs them one at a time
    and one chunk's intermediates are alive, forward and backward.
    Per-chunk mx.checkpoint did not bound the backward: every recompute
    depends only on the primals and its slice of one cotangent, so mlx
    scheduled them together (one 35B-shaped attention layer at 8192 tokens
    on the GPU: 4.45 GiB at chunk 512, 6.70 at 2048, 7.00 whole; chained,
    1.63 / 2.05 at 512 / 1024). Evaluating each chunk inside the vjp
    (`detached`) bounded it but evaluated the cotangent while the backward
    was built, pinning what produced it to the end of the step (an
    unchunked 131k-vocab head: 49.4 GiB against 32.2). Under a gradient
    transform the chunks run on its traced inputs, as their recompute
    does. The `summed` gradients sum over chunks in another order than the
    whole call's, in fp32, cast to each primal's dtype once."""
    n = x.shape[axis]
    cuts = [slice(p, min(p + chunk, n)) for p in range(0, n, chunk)]
    lead = (slice(None),) * axis

    def part(cut: slice, xc: mx.array, *rest: mx.array) -> mx.array:
        return fn(cut, xc, list(rest))

    def chained(x: mx.array, *rest: mx.array) -> mx.array:
        out: list[mx.array] = []
        for c in cuts:
            ins = [x[(*lead, c)], *rest]
            if out:     # every input gated: an op on `rest` alone waits too
                ins = mx.depends(ins, out[-1])
            out.append(part(c, *ins))
        return mx.concatenate(out, axis=axis)
    bounded = mx.custom_function(chained)

    @bounded.vjp
    def _backward(primals, cotangent, _output):
        x, *rest = vjp_primals(primals)
        dx: list[mx.array] = []
        acc = [mx.zeros(v.shape, mx.float32) for v in rest]
        for c in cuts:
            ins = [x[(*lead, c)], *rest]
            if dx:
                ins = mx.depends(ins, [dx[-1], *acc])
            _, g = mx.vjp(lambda *v, c=c: part(c, *v), ins, [cotangent[(*lead, c)]])
            dx.append(g[0])
            acc = [a + gi.astype(mx.float32) for a, gi in zip(acc, g[1:], strict=True)]
        return (mx.concatenate(dx, axis=axis),
                *(a.astype(v.dtype) for a, v in zip(acc, rest, strict=True)))

    return bounded(x, *summed)


def chunked_mlp(cls: type, chunk: int) -> Callable:
    """`cls.__call__` (a layer's MLP or MoE block on x [B, T, H]) over
    position chunks of `chunk` (`bounded_chunks`, the parameters the summed
    primals): one chunk's activations (the routed pairs' gathered inputs
    and expert outputs, the shared expert's, the VQ switch backward's
    per-pair transients) are alive at a time, and the parameters' gradient
    is held once, not once per chunk (a vq-latent's whole-latent gradient
    included). Routing is per position, so on the CPU each position's
    output is the whole call's; on the GPU the matmuls pick their kernels
    by row count and the forward moves (an instrument change,
    fit/CONTEXT.md: the traced chunk forward did not remove a 128 GB box's
    +2.3e-3 step-1 drift)."""
    fn = cls.__call__

    def call(module, x, *args, **kwargs):
        if x.ndim != 3 or x.shape[1] <= chunk:
            return fn(module, x, *args, **kwargs)
        flat = tree_flatten(module.trainable_parameters())
        names, values = [n for n, _ in flat], [v for _, v in flat]

        def inner(_cut: slice, xc: mx.array, params: list[mx.array]) -> mx.array:
            if not names:
                return fn(module, xc, *args, **kwargs)
            # the chunk's params in for its call only, the real values back
            # after it: the forward AND each backward vjp call this, so the
            # module never keeps a vjp's tracers
            module.update(tree_unflatten(list(zip(names, params, strict=True))))
            try:
                return fn(module, xc, *args, **kwargs)
            finally:
                module.update(tree_unflatten(flat))

        return bounded_chunks(inner, x, values, chunk, axis=1)
    return call


def eager_layer(cls: type) -> None:
    """Make every instance of decoder-layer class `cls` a gradient boundary:
    its forward output and, in backward, its input and parameter gradients are
    evaluated and cut (`detached`), and backward recomputes the layer's
    forward (checkpointing). So a step holds one layer's graph at a time
    plus the residual stream at each boundary, instead of the whole step's
    graph, which mlx keeps alive under a transformation and which
    `mx.checkpoint` alone does not release. The layer's output must be one
    array (a decoder layer's hidden state; training passes no cache)."""
    fn = cls.__call__

    def call(module, x, *args, **kwargs):
        flat = tree_flatten(module.trainable_parameters())
        names, values = [n for n, _ in flat], [v for _, v in flat]

        def inner(h, *params):
            module.update(tree_unflatten(list(zip(names, params, strict=True))))
            return fn(module, h, *args, **kwargs)

        bounded = mx.custom_function(lambda *a: detached(inner(*a)))

        @bounded.vjp
        def _backward(primals, cotangent, _output):
            _, grads = mx.vjp(inner, vjp_primals(primals), [cotangent])
            mx.eval(grads)
            return tuple(detached(g) for g in grads)

        return bounded(x, *values)

    cls.__call__ = call


def _recurrence_scope(model: nn.Module) -> dict[int, tuple[dict, Callable | None]]:
    """{id: (globals, kernel)} for every recurrence caller the model's own
    code reaches (RECURRENCE_CALLERS, through its classes' __call__ globals
    rather than by package: a bundle's arch may be registered under another
    package's name, knurlogic's vendored qwen3_5 is `mlx_lm.models.qwen3_5`)
    and every gated_delta module a caller defines it in or imports inside
    its body. `kernel` is the Metal scan the runtime runs there
    (RECURRENCE_KERNEL): the caller module's own if it defines one, else the
    scan module's; the first caller to reach a module decides it."""
    found: dict[int, tuple[dict, Callable | None]] = {}
    for g in class_globals(model_classes(model)):
        for fn in (g[n] for n in RECURRENCE_CALLERS if hasattr(g.get(n), "__code__")):
            own = fn.__globals__.get(RECURRENCE_KERNEL)
            found.setdefault(id(fn.__globals__), (fn.__globals__, own))
            for mod in fn.__code__.co_names:
                if mod.endswith("gated_delta") and "." in mod:
                    ns = vars(sys.modules.get(mod) or importlib.import_module(mod))
                    found.setdefault(id(ns), (ns, own if callable(own)
                                              else ns.get(RECURRENCE_KERNEL)))
    return found


def _recurrence_namespaces(model: nn.Module) -> list[tuple[dict, Callable | None]]:
    """The gated_delta modules of `_recurrence_scope` (where the scans
    live), each with its kernel."""
    return [(g, k) for g, k in _recurrence_scope(model).values()
            if str(g.get("__name__", "")).endswith("gated_delta")]


def _metal_gpu() -> bool:
    """Whether the runtime would take its Metal scan here: a GPU default
    device on a Metal back end."""
    return mx.default_device() == mx.gpu and mx.metal.is_available()


# (namespace, name, wrapper, tag): `tag` is what else the wrapper bakes in
# beyond the run's chunking (the kernel a scan is valued by), so two opens
# that would wrap one shared name differently are told apart
Swap = tuple[dict, str, Callable[[Callable], Callable], object]


def _graph_swaps(model: nn.Module, attn_chunk: int, scan_chunk: int = 0) -> list[Swap]:
    """Every function the training graph replaces in the model's code:
    linear attention's per-token scans by the chunked recurrence (segmented
    by `scan_chunk`; valued on a Metal GPU by the kernel the runtime runs
    there, `_recurrence_scope`), and on a Metal GPU each caller module's own
    kernel by the same (a caller that runs it in training mode, glm5_next's
    gated_delta_update without use_kernel=not training, then differentiates
    through the chunked recurrence), its decay gates valued off the tracer
    (RECURRENCE_GATES), full attention valued by the runtime's fused call
    (`runtime_attention`; differentiated in query chunks of `attn_chunk`
    when set), mlx-lm's routed-expert sort by its deterministic
    form (`deterministic_gather_sort`), and, as a TEMPORARY measure, the
    `mx` of each model class module whose code reads an index op of
    mlx.core by IndexStoppedMx (knurlogic 0.1.8's qwen4_exp takes its top-k
    indices without stop_gradient; remove once it does, which
    test_qwen4_exp_still_needs_the_index_stop flags). A `scan_chunk` on a
    model with linear attention whose scan it cannot find is refused: the
    flag would silently do nothing."""
    gpu = _metal_gpu()
    out: list[Swap] = [
        (g, name, lambda f, k=k: chunked_scan(f, scan_chunk, k if gpu else None),
         k if gpu else None)
        for g, k in _recurrence_namespaces(model)
        for name in RECURRENCE_OPS if callable(g.get(name))]
    if scan_chunk and not out and _has_linear_attention(model):
        raise DistillError("--scan-chunk: the model has linear attention but no gated-delta "
                           "scan the training graph can segment")
    scope = list(_recurrence_scope(model).values())
    if gpu:
        out += [(g, RECURRENCE_KERNEL,
                 lambda kern, ops=g[RECURRENCE_OPS[0]]: chunked_scan(ops, scan_chunk, kern),
                 g[RECURRENCE_KERNEL])
                for g, _ in scope
                if callable(g.get(RECURRENCE_KERNEL)) and callable(g.get(RECURRENCE_OPS[0]))]
    out += [(g, name, lambda f: kernel_valued(f, f), None)
            for g, _ in scope for name in RECURRENCE_GATES if callable(g.get(name))]
    out += [(g, ATTENTION_ENTRY, lambda f: runtime_attention(f, attn_chunk), None)
            for g in _attention_namespaces(model)]
    arch = class_globals(model_classes(model))
    out += [(g, GATHER_SORT, lambda _f: deterministic_gather_sort, None)
            for g in arch if callable(g.get(GATHER_SORT))]
    out += [(g, "mx", lambda _f: IndexStoppedMx(), None)
            for g in arch if g.get("mx") is mx and _names_index_ops(g)]
    return out


def _reads_mx_index_op(code, g: Mapping) -> bool:
    """Whether `code` (or code nested in it) takes an INDEX_OPS attribute
    straight off a global bound to mlx.core (`mx.argpartition`, not
    `np.argsort`)."""
    ins = list(dis.get_instructions(code))
    if any(a.opname == "LOAD_GLOBAL" and g.get(a.argval) is mx
           and b.opname in ("LOAD_ATTR", "LOAD_METHOD") and b.argval in INDEX_OPS
           for a, b in itertools.pairwise(ins)):
        return True
    return any(_reads_mx_index_op(c, g) for c in code.co_consts if hasattr(c, "co_code"))


def _names_index_ops(g: Mapping) -> bool:
    """Whether code defined in module `g` (its functions and its classes'
    methods) reads an index op of mlx.core: the only modules IndexStoppedMx
    is swapped into."""
    here = g.get("__name__")
    fns = [v for v in g.values() if getattr(v, "__globals__", None) is g]
    fns += [f for c in g.values() if isinstance(c, type) and c.__module__ == here
            for f in vars(c).values() if getattr(f, "__globals__", None) is g]
    return any(_reads_mx_index_op(f.__code__, g) for f in fns if hasattr(f, "__code__"))


class IndexStoppedMx:
    """TEMPORARY (until knurlogic's qwen4_exp stops its own top-k indices):
    mlx.core with every INDEX_OPS result under stop_gradient: the same
    values (an integer index carries no gradient), so an arch that gathers
    by a top-k of its own activations differentiates as mlx-lm's do. It
    holds mlx.core itself: the swap replaces `mx` in every model class's
    module, this one's included."""

    def __init__(self) -> None:
        self._mx = mx

    def __getattr__(self, name: str) -> object:
        attr = getattr(self._mx, name)
        if name not in INDEX_OPS:
            return attr
        return lambda *a, **kw: self._mx.stop_gradient(attr(*a, **kw))


def deterministic_gather_sort(x: mx.array, indices: mx.array
                              ) -> tuple[mx.array, mx.array, mx.array]:
    """mlx-lm's `_gather_sort` (each token's input repeated once per routed
    expert, sorted by expert -> inputs, sorted expert ids, the inverse
    order), made run-to-run deterministic for training. Its argsort has
    ties (every pair routed to one expert), which a GPU sort may order
    differently each run, and the order of an expert's rows is the order
    the switch backward sums its dW in: the sort key here is unique (the
    expert, then the pair's own position), so the order is fixed. Its
    gather's backward was a scatter-add of each token's M copies at once
    (GPU atomics, any order): here it is the cotangent unsorted (a
    permutation) and summed over the M copies by a reduction. The same
    values as mlx-lm's, in a fixed order."""
    *_, m = indices.shape
    flat = indices.flatten()
    n = flat.size
    # uint64: an expert id times the pair count cannot overflow, and nothing
    # is read back to the host (the sort stays lazy)
    key = flat.astype(mx.uint64) * n + mx.arange(n, dtype=mx.uint64)
    order = mx.argsort(key)
    inv_order = mx.argsort(order)
    xs = x.flatten(0, -3)
    take = mx.custom_function(lambda xs, order: xs[order // m])

    @take.vjp
    def _back(primals, cotangent, _output):
        xs, order = primals
        ct = cotangent[inv_order]                      # back to (token, slot) order
        dx = ct.reshape(xs.shape[0], m, *ct.shape[1:]).sum(axis=1)
        return dx, mx.zeros_like(order)
    return take(xs, order), flat[order], inv_order


def _attention_namespaces(model: nn.Module) -> list[dict]:
    """The globals of every module class on the model whose code calls the
    attention entry by name (mlx-lm's `from .base import
    scaled_dot_product_attention`), once each."""
    return [g for g in class_globals(model_classes(model))
            if callable(g.get(ATTENTION_ENTRY))]


def _chunk_mask(mask, p: int, c: int, keys: int):
    """Query rows [p, p + c)'s mask over `keys` key positions: a "causal"
    mask made explicit (the fused path aligns a short query block to the
    END of the keys, which a chunk is not), an array sliced on its query
    axis, None kept."""
    if mask is None:
        return None
    if isinstance(mask, str):
        return mx.arange(p, p + c)[:, None] >= mx.arange(keys)[None]
    return mask[..., p:p + c, :keys]


def chunked_attention(sdpa: Callable[..., mx.array], chunk: int) -> Callable[..., mx.array]:
    """`sdpa` (mlx-lm's scaled_dot_product_attention: queries [B, H, L, D],
    keys / values [B, Hkv, T, D], cache, scale, mask, sinks) over query
    chunks of `chunk` rows (`bounded_chunks`, the keys and values the summed
    primals): one chunk's [B, H, chunk, T] scores alive, forward and
    backward, not [B, H, L, T]. A query row's softmax is its own, so the
    forward is the whole call's; the key/value gradients sum over chunks in
    fp32 in another order (stream-check's check_attention).
    Every chunk sees every key, the causal mask made explicit (built per
    chunk from integers; an array mask is a slice of the caller's): so each
    softmax reduces over the whole call's length, as the whole call does.
    Cutting a chunk's keys at its last row shortened that reduction and
    changed its rounding (a bf16 ulp on the CPU; 5e-3 of the 35B's loss at
    8192). Each chunk goes through `sdpa` itself (with no cache), so the
    arch's own attention entry still does the work. A quantized cache,
    attention sinks and a call no longer than one chunk go to `sdpa`
    unchanged."""
    def call(queries, keys, values, cache, scale, mask, sinks=None):
        n_q = queries.shape[2]
        if n_q <= chunk or sinks is not None or hasattr(cache, "bits"):
            return sdpa(queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks)
        causal = isinstance(mask, str)
        prefix = keys.shape[2] - n_q        # a cached prefix's keys (none in training)
        t = keys.shape[2]

        def attend(cut: slice, q: mx.array, kv: list[mx.array]) -> mx.array:
            p, c = cut.start, cut.stop - cut.start
            m = _chunk_mask(mask, prefix + p if causal else p, c, t)
            return sdpa(q, *kv, None, scale=scale, mask=m)
        return bounded_chunks(attend, queries, [keys, values], chunk, axis=2)
    return call


def runtime_attention(sdpa: Callable[..., mx.array], chunk: int = 0
                      ) -> Callable[..., mx.array]:
    """`sdpa` (mlx-lm's scaled_dot_product_attention) valued as the runtime
    values it, differentiated through its traced form (`kernel_valued`).
    mx.fast sdpa takes a fused kernel outside a gradient transform (above
    ~1536 queries at head_dim 256) and an unfused fallback inside one;
    against a float64 reference the fused value sits at the bf16 floor and
    the fallback is 3-5x worse (Qwen3.8-27B VQ-3.9, L3), enough that parity
    at 2048 tokens failed at max |diff| 8.5. So the forward value is the
    whole call computed `untraced`, and the gradient is the fallback's
    (`chunked_attention`'s with `chunk`): parity there became exact. Sinks
    and a quantized cache go to the differentiable form unchanged."""
    grad = chunked_attention(sdpa, chunk) if chunk else sdpa

    def call(queries, keys, values, cache, scale, mask, sinks=None):
        if sinks is not None or hasattr(cache, "bits"):
            return grad(queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks)
        return kernel_valued(
            untraced(lambda q, k, v, m: sdpa(q, k, v, None, scale=scale, mask=m)),
            lambda q, k, v, m: grad(q, k, v, None, scale=scale, mask=m)
        )(queries, keys, values, mask)
    return call


def chunked_scan(per_token: Callable[..., tuple[mx.array, mx.array]], segment: int = 0,
                 kernel: Callable[..., tuple[mx.array, mx.array]] | None = None
                 ) -> Callable[..., tuple[mx.array, mx.array]]:
    """`per_token` (gated_delta_ops' signature: q, k [B, T, Hk, Dk], v
    [B, T, Hv, Dv], g, beta [B, T, Hv], state, mask) computed by the
    chunked recurrence: y in q's dtype, the state float32, as the ops.
    A masked position's y is 0 (the kernel's value; the ops emit a
    throwaway product there, and padding is never scored). Per-Dk gates
    (g [B, T, Hv, Dk]), which the chunked core does not take, and single
    tokens stay on `per_token`. With `segment` (`--scan-chunk`), a longer
    sequence is scanned a segment at a time (`segmented_scan`). With
    `kernel` (the runtime's eval-mode scan, same signature as per_token),
    the forward VALUE is the kernel's and only the gradient is the chunked
    recurrence's (`kernel_valued`): the two are one function in different
    fp32 summation orders, ~1 bf16 ulp apart per layer, and a 64-layer
    hybrid (Qwen3.8-27B) amplifies that to a 3-15% logit gap, as large as
    the runtime's own kernel-vs-ops gap, so the parity gate could not tell
    a graph bug from it."""
    def scan(q, k, v, g, beta, state=None, mask=None):
        if g.shape != beta.shape or q.shape[1] == 1:
            return per_token(q, k, v, g, beta, state, mask)
        if state is None:
            b, _, _, dk = q.shape
            state = mx.zeros((b, *v.shape[-2:], dk), dtype=mx.float32)

        def chunked(q, k, v, g, beta, state):
            lg = mx.log(mx.maximum(g.astype(mx.float32), _GATE_FLOOR))
            if 0 < segment < q.shape[1]:
                y, s = segmented_scan(q, k, v, lg, beta, state, mask, segment)
            else:
                y, s = gdn_chunked.gated_delta_chunked(q, k, v, lg, beta, state, mask)
            return y.astype(q.dtype), s
        if kernel is None or k.shape[-1] % KERNEL_LANES:
            return chunked(q, k, v, g, beta, state)
        return kernel_valued(lambda *a: kernel(*a, mask), chunked)(q, k, v, g, beta, state)
    return scan


def kernel_valued(value: Callable[..., tuple[mx.array, ...]],
                  differentiable: Callable[..., tuple[mx.array, ...]]
                  ) -> Callable[..., tuple[mx.array, ...]]:
    """One function whose outputs are `value`'s and whose vjp is
    `differentiable`'s, recomputed from the primals: the same function
    computed two ways, the runtime's value and a differentiable graph's
    gradient. `value` runs on `detached` copies of the array arguments, so
    it computes exactly what it computes outside a gradient transform (a
    kernel with no vjp; an mx.compile'd function, which rounds differently
    when fed a tracer). Only the array arguments are primals: any other
    (glm5's compute_g_safe takes a float lower bound) is bound as given.
    One output or a tuple of them."""
    def call(*args):
        slots = [i for i, a in enumerate(args) if isinstance(a, mx.array)]

        def bound(fn, arrays):
            full = list(args)
            for i, a in zip(slots, arrays, strict=True):
                full[i] = a
            return fn(*full)
        fn = mx.custom_function(lambda *a: bound(value, [detached(x) for x in a]))

        @fn.vjp
        def _backward(primals, cotangents, _outputs):
            _, grads = mx.vjp(lambda *a: bound(differentiable, a), vjp_primals(primals),
                              vjp_primals(cotangents))
            return tuple(grads)
        return fn(*(args[i] for i in slots))
    return call


def scan_segment(segment: int) -> int:
    """`--scan-chunk`'s segment as the scan runs it: rounded down to whole
    recurrence chunks (gated_delta_chunked.CHUNK), at least one."""
    c = gdn_chunked.CHUNK
    return max(c, segment // c * c)


def segmented_scan(q: mx.array, k: mx.array, v: mx.array, lg: mx.array, beta: mx.array,
                   state: mx.array, mask: mx.array | None, segment: int
                   ) -> tuple[mx.array, mx.array]:
    """The chunked recurrence over segments of `segment` positions (rounded
    down to whole recurrence chunks, at least one), as ONE custom function:
    its forward keeps the state at each segment boundary (all a backward
    keeps between segments), and its vjp walks the segments backwards,
    recomputing each from its boundary state and pulling back its output's
    cotangent and the state's, each segment's recompute made to depend on
    the later segment's gradients (mx.depends) so mlx runs them one at a
    time: one segment's chunk intermediates alive, not the sequence's.
    Per-segment mx.checkpoint did not bound it: every recompute depends
    only on primals and saved states, so mlx scheduled them together (the
    GPU, a 35B-shaped layer with its linear attention adapted, 16384 tokens:
    14.3 GiB at segment 128 against 7.4 at 512). The recurrence runs chunk
    by chunk anyway and a segment boundary is a chunk boundary, so the
    output and final state are the unsegmented scan's bit for bit (the last
    segment alone is padded, as before); the gradients are equal up to fp32
    summation order (~1e-7 relative)."""
    seg = scan_segment(segment)
    cuts = [slice(p, p + seg) for p in range(0, q.shape[1], seg)]

    def part(cut: slice, q, k, v, lg, beta, state):
        m = None if mask is None else mask[:, cut]
        return gdn_chunked.gated_delta_chunked(q, k, v, lg, beta, state, m)

    def sliced(xs: Sequence[mx.array], cut: slice) -> list[mx.array]:
        return [x[:, cut] for x in xs]

    def forward(q, k, v, lg, beta, state):
        ys, starts = [], []
        for cut in cuts:
            starts.append(state)
            y, state = part(cut, *sliced((q, k, v, lg, beta), cut), state)
            ys.append(y)
        return mx.concatenate(ys, axis=1), state, mx.stack(starts)
    scan = mx.custom_function(forward)

    @scan.vjp
    def _backward(primals, cotangents, outputs):
        xs, dy, d_state = primals[:5], cotangents[0], cotangents[1]
        starts = outputs[2]
        grads: list[list[mx.array]] = []
        for i in range(len(cuts) - 1, -1, -1):
            ins = [*sliced(xs, cuts[i]), starts[i]]
            if grads:
                ins = mx.depends(ins, [*grads[-1], d_state])
            _, g = mx.vjp(lambda *a, cut=cuts[i]: part(cut, *a), ins,
                          [dy[:, cuts[i]], d_state])
            grads.append(g[:5])
            d_state = g[5]
        return (*(mx.concatenate([g[j] for g in reversed(grads)], axis=1) for j in range(5)),
                d_state)

    y, final, _ = scan(q, k, v, lg, beta, state)
    return y, final


_OPEN: set[int] = set()     # models with a train_graph block open
# (id(owner), name) -> [owner, original, the opens holding it (model ids),
# what the wrapper was made under (the run's chunking and the swap's tag)]:
# two models of one arch share its modules and classes, so a swap is made by
# the first open, kept while any open holds it, restored by the last
_HELD: dict[tuple[int, str], list] = {}
_INHERITED = object()       # a class attribute it did not define (restored by deleting)


def _own(owner: dict | type, name: str) -> object:
    """owner's own `name`: a module's global, or what a class itself defines."""
    return owner[name] if isinstance(owner, dict) else owner.__dict__.get(name, _INHERITED)


def _put(owner: dict | type, name: str, value: object) -> None:
    if isinstance(owner, dict):
        owner[name] = value
    elif value is _INHERITED:
        delattr(owner, name)
    else:
        setattr(owner, name, value)


def _hold(owner: dict | type, name: str, make: Callable[[object], object],
          config: tuple, opener: int) -> tuple[int, str]:
    """Swap owner's `name` for make(original), or join the swap another
    open made under the same `config`. Refused: an open joining a swap it
    already holds (one name swapped twice), and one under another config
    (the first open's wrapper, its chunking or its kernel, would serve this
    model silently)."""
    key = (id(owner), name)
    if key in _HELD:
        held = _HELD[key]
        if opener in held[2]:
            raise DistillError(f"train_graph swapped {name} twice in one open")
        if held[3] != config:
            raise DistillError(f"train_graph is open on another model sharing {name} "
                               f"under other chunking or another kernel ({held[3]} here, "
                               f"{config} asked); close it first")
        held[2].add(opener)
        return key
    orig = _own(owner, name)
    _put(owner, name, make(orig if orig is not _INHERITED else getattr(owner, name)))
    _HELD[key] = [owner, orig, {opener}, config]
    return key


def _release(key: tuple[int, str], opener: int) -> None:
    """One open lets go of a swap; the last restores the original."""
    held = _HELD[key]
    held[2].discard(opener)
    if held[2]:
        return
    _put(held[0], key[1], held[1])
    del _HELD[key]


def _eager(cls: type) -> Callable:
    """`eager_layer`'s call for `cls`, without leaving it set."""
    was = _own(cls, "__call__")
    eager_layer(cls)
    call = cls.__dict__["__call__"]
    _put(cls, "__call__", was)
    return call


@contextlib.contextmanager
def train_graph(model: nn.Module, checkpoint_layers: bool = True,
                attn_chunk: int = 0, scan_chunk: int = 0, mlp_chunk: int = 0,
                layer_vjp: bool = False) -> Iterator[None]:
    """While open: the model is in training mode (mlx-lm's switch off its
    non-differentiable kernels), linear attention's per-token ops scan runs
    the chunked recurrence instead, valued by the runtime's Metal scan on
    the GPU (`chunked_scan`; over segments of `scan_chunk`
    positions when set, `segmented_scan`), full attention takes the runtime's
    fused value and the traced call's gradient (`runtime_attention`; over
    query chunks of `attn_chunk` when set, `chunked_attention`), each layer's MLP / MoE
    block over position chunks of `mlp_chunk` when set (`chunked_mlp`),
    the VQ classes run their
    graph calls, every fused
    entry of their runtime module raises, and (checkpoint_layers) each
    decoder layer is a gradient boundary (`eager_layer`): its activations
    are recomputed in backward and nothing it made outlives it. Classes are
    found on the loaded model by name, and the fused entries in the globals
    of the code that defines them: a bundle's runtime is its own module
    (loaded from model.py, not always registered in sys.modules), not
    vqlab.runtime. Not re-entrant: a nested block on the same model would
    wrap the graph calls twice, so it is refused. Blocks on two models of
    one arch share its swaps (`_hold`): the first makes them, the last
    restores them, and one under other chunking is refused. `layer_vjp`:
    the gradient transform spans one decoder layer (the streamed step), so
    the dense VQ calls make no eager cut (`layer_graph_calls`); it is part
    of the swap config, so two models' opens under different settings are
    refused too."""
    if id(model) in _OPEN:
        raise DistillError("train_graph is already open on this model")
    classes = model_classes(model, is_vq_module)
    config = (checkpoint_layers, attn_chunk, scan_chunk, mlp_chunk, layer_vjp)
    calls = layer_graph_calls(layer_vjp)
    held: list[tuple[int, str]] = []
    was_training = model.training
    _OPEN.add(id(model))
    try:
        # inside the try, one at a time: a swap that fails part-way
        # releases those made
        def take(owner: dict | type, name: str, make: Callable[[object], object],
                 tag: object = None) -> None:
            held.append(_hold(owner, name, make, (config, tag), id(model)))
        for g in class_globals(classes, mro=True):
            for name in FUSED_ENTRIES:
                if name in g:
                    take(g, name, lambda _f, n=name: _refuse(n))
        for g, name, swap, tag in _graph_swaps(model, attn_chunk, scan_chunk):
            take(g, name, swap, tag)
        model.train(True)
        for cls in classes:
            take(cls, "__call__", lambda _f, c=cls: calls[c.__name__])
        mlps = _mlp_classes(model) if mlp_chunk else []
        if mlp_chunk and not mlps:
            raise DistillError("--mlp-chunk: no decoder layer has an `mlp` block to chunk")
        for cls in mlps:
            take(cls, "__call__", lambda _f, c=cls: chunked_mlp(c, mlp_chunk))
        for cls in _layer_classes(model) if checkpoint_layers else []:
            take(cls, "__call__", lambda _f, c=cls: _eager(c))
        yield
    finally:
        _OPEN.discard(id(model))
        for key in reversed(held):
            _release(key, id(model))
        model.train(was_training)


def traced_forward(fn: Callable[[list[mx.array], mx.array], mx.array],
                   primals: list[mx.array], x: mx.array) -> mx.array:
    """fn(primals, x) computed under a gradient transform (the aux output of
    a value_and_grad whose gradient is never evaluated), with x passed as an
    ARGUMENT, never closed over. Kernel paths differ under tracing: mx.fast
    sdpa runs its fused kernel only outside a transform, and mlx traces an
    argument but not a closure, which moves layer 0's fast kernels. A plain
    forward therefore does not reproduce what a backward recomputes
    (Qwen3.5-2B: loss 0.034538 vs 0.034620 whole, 13% worst gradient
    error; tokens closed over: 0.043964 vs 0.043832). With no primals there
    is nothing to trace and fn runs plainly."""
    if not primals:
        return fn(primals, x)

    def with_aux(v: list[mx.array], x: mx.array) -> tuple[mx.array, mx.array]:
        out = fn(v, x)
        return mx.sum(out), out
    (_, out), _ = mx.value_and_grad(with_aux)(primals, x)
    return out


def parity(model: nn.Module, tokens: np.ndarray, top_k: int = PARITY_TOP_K,
           attn_chunk: int = 0, scan_chunk: int = 0, mlp_chunk: int = 0) -> dict:
    """Training-graph logits vs the runtime's on `tokens` [B, S]: the tuned
    parameters are only worth exporting if the graph they were tuned in
    computes what the runtime computes. The graph's logits are taken under
    the gradient transform the step runs in (`traced_forward` over the
    trainable parameters), since kernel paths differ there. Returns max
    |diff|, that relative to max |logit|, argmax agreement, and the mean
    top-k KL(runtime || graph) in mnats over the runtime's own top `top_k`
    (`topk_cache.topk_kl`, the gate's measure, so the gap reads in the
    gate's units). The graph runs with the step's attention, scan and MLP
    chunking (`train_graph`), so the parity covers the path that trains,
    and a layer at a time (`pipeline_train.traced_stage_logits`), so it
    holds one layer's training graph, not the model's. Both logits stay in
    the model's dtype and are compared a position slice at a time
    (`parity_bytes` prices it)."""
    # local: pipeline_train imports this module (its stages run its graph)
    from vqlab.fit.pipeline_train import traced_stage_logits
    x = mx.array(tokens)
    ref = model(x)
    mx.eval(ref)
    with train_graph(model, checkpoint_layers=False, attn_chunk=attn_chunk,
                     scan_chunk=scan_chunk, mlp_chunk=mlp_chunk):
        got = traced_stage_logits(model, x)
    return {"tokens": int(x.size), **compare_logits(ref, got, top_k)}


def compare_logits(ref: mx.array, got: mx.array, top_k: int) -> dict:
    """Runtime logits `ref` against the graph's `got` ([B, S, V], any dtype),
    POSITION_SLICE positions of fp32 at a time: max |diff|, that relative to
    max |ref|, argmax agreement, and the mean top-k KL(ref || got) in mnats
    over ref's own top `top_k`."""
    diff = scale = agree = kl = 0.0
    n = ref.shape[0] * ref.shape[1]
    for p in range(0, ref.shape[1], topk_cache.POSITION_SLICE):
        r = ref[:, p:p + topk_cache.POSITION_SLICE].astype(mx.float32)
        g = got[:, p:p + topk_cache.POSITION_SLICE].astype(mx.float32)
        r_lp = r - mx.logsumexp(r, axis=-1, keepdims=True)
        idx = mx.argpartition(-r_lp, kth=top_k - 1, axis=-1)[..., :top_k]
        k = topk_kl(g - mx.logsumexp(g, axis=-1, keepdims=True), idx,
                    mx.take_along_axis(r_lp, idx, axis=-1))
        diff = max(diff, float(mx.max(mx.abs(g - r)).item()))
        scale = max(scale, float(mx.max(mx.abs(r)).item()))
        agree += float(mx.sum(mx.argmax(g, -1) == mx.argmax(r, -1)).item())
        kl += float(mx.sum(k).item())
    return {"max_abs_diff": diff, "max_rel_diff": diff / (scale or 1.0),
            "argmax_agreement": agree / n, "top_k": top_k,
            "topk_kl_mnats": kl / n * 1000.0}
