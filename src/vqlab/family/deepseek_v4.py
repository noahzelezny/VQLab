"""DeepSeek-V4-Flash (deepseek_v4): the family as one plugin.

Fit layout (official FP4 release read natively), the streamed KL/ppl scorer
(rule 5 owed: see its SCORERS entry), and the tokenizer registration check-release needs until
transformers registers model_type deepseek_v4 (huggingface/transformers#45616).
Moved here from family/registry.py, score/stream_score.py and
gate/check_release.py on 2026-10-02; the scorer since takes several rows a pass.
"""
from __future__ import annotations

from collections.abc import Iterator

import mlx.core as mx

from vqlab.family import FamilyPlugin, Parity

FIT = {
        # DeepSeek-V4-Flash (~280B, 6-of-256 routed + 1 shared, 43 layers).
        # MEASURED from the official release's safetensors headers: experts
        # are UNFUSED per-expert 2D tensors `layers.{li}.ffn.experts.{e}.
        # {w1,w2,w3}.weight` (I8 = two FP4 e2m1 codes per byte) with an
        # F8_E8M0 `.scale` sibling, one scale per 32 inputs -- the mxfp4
        # layout. No bf16 release exists; the FP4 chat release IS the
        # teacher. expert_src dequantizes it through mx.dequantize(mode=
        # "mxfp4"), which is exact (an e2m1 value times a power of two is
        # representable in bf16). w1 = gate, w3 = up, w2 = down. The runtime
        # module (mlx-lm deepseek_v4) is ffn.switch_mlp.
        "runtime": "mlx_lm",
        "model_type": "deepseek_v4",
        "target_substr": "switch_mlp",
        "src_key": "layers.{li}.ffn.experts.{e}.{key}.weight",
        "src_quant": "mxfp4",
        "proj": {"gate_proj": ("w1", None),
                 "up_proj": ("w3", None),
                 "down_proj": ("w2", None)},
}


def score_deepseek_v4(model, rows: list[list[int]], args) -> Iterator[mx.array]:
    """Streamed deepseek_v4 scorer (DeepSeek-V4-Flash). Rule 5: see SCORERS.

    Follows the loaded mlx_lm.models.deepseek_v4 (knurlogic's copy;
    DeepseekV4Model.__call__ / Model.__call__), in the reference's order:
      - embed_tokens, then BROADCAST h to (B, S, hc_mult, D) + mx.contiguous
        (hyper-connection bookend #1; the hc mixing itself lives inside each
        block's hc_attn / hc_ffn).
      - block signature is (h, cache, input_ids): the first num_hash_layers
        route experts by a hash of the TOKEN IDS, so each chunk passes its
        own ids slice -- a hidden-state-only loop would silently mis-route
        those layers.
      - after the stack: model.hc_head(h) (bookend #2: collapses hc), THEN
        model.norm, then the arch module's own head_logits (lm_head in
        float32, weight and input, as the reference's ParallelHead; never
        tied on this family), resolved from type(core).__module__ (III.13:
        score with the copy that loaded). A bf16 lm_head applied and then
        cast to float32 is not that head: on a tiny bf16 model it moved the
        logits by up to 0.0055 with the trunk bit-identical, so this head
        moves every deepseek_v4 number published before it.
    CHUNKED with each layer's own DeepseekV4Cache: the attention keeps a
    sliding window plus compressed / indexed long-range state, so the metric
    is chunk-dependent and must be measured the way generation computes it.
    hc_head and norm are per-position, so applying them per chunk is exact.

    SEVERAL ROWS PER PASS, as stream_score.score_qwen3_5_moe
    (mem_budget.stream_rows / row_logits): each row keeps its own ids (the
    hash layers' routing reads them) and its own make_cache() list, one
    DeepseekV4Cache per layer holding the sliding window and the
    compressor's and indexer's pooled state, so it computes exactly its
    one-row walk. The MTP stages are dropped in sanitize and never run.

    Tested on a tiny random model (tests/test_stream_score.py), fp32 and
    bf16, at chunks 4, 5 and 8: one row's streamed walk equals Model.__call__
    over the same chunks with one cache list exactly, and rows in one pass
    equal each row alone. That is a tiny model, NOT rule 5: rule 5 is a
    `vqlab score validate-scorer` PASS on a real build, still owed, so the
    scorer is unvalidated (its SCORERS entry). The earlier "bitwise at 2048
    and 12288" was measured with the bf16-then-cast head on both sides, so
    it did not cover the head.
    """
    import importlib

    from vqlab.core.source.mem_budget import row_logits, stream_rows
    lm = getattr(model, "language_model", model)
    core = lm.model
    head_logits = getattr(importlib.import_module(type(core).__module__), "head_logits", None)
    if head_logits is None:
        raise SystemExit(f"FAIL: head_logits not found in {type(core).__module__}: the "
                         "runtime's float32 head moved; update score_deepseek_v4 against "
                         "the resolved module before scoring.")
    apply_variant(core)
    C = max(1, int(getattr(args, "chunk", 512) or 512))
    with mx.stream(mx.cpu):
        mx.eval(core.embed_tokens.parameters())
    ids = [mx.array([r[:-1]]) for r in rows]
    hs = []
    for i in ids:
        h = embed(core, i)
        mx.eval(h)
        hs.append(h)
    caches = [lm.make_cache() for _ in rows]   # before any layer is dropped

    def forward(blk, c, h, r):
        return block_chunks(blk, c, h, ids[r], C)

    hs = stream_rows(core, caches, hs, getattr(args, "lazy_over_gb", 8.0),
                     forward, getattr(args, "memory_check", None))

    with mx.stream(mx.cpu):
        mx.eval(core.hc_head.parameters(), core.norm.parameters(),
                lm.lm_head.parameters())
    yield from row_logits(hs, C, lambda h: head_logits(lm.lm_head, core.norm(core.hc_head(h))))


def embed(core, ids: mx.array) -> mx.array:
    """Token ids [B, S] -> the stack's input (B, S, hc_mult, D): the
    embedding broadcast over the hyper-connection streams, contiguous, as
    DeepseekV4Model.__call__ builds it (hc bookend #1)."""
    h = core.embed_tokens(ids)
    return mx.contiguous(mx.broadcast_to(
        h[:, :, None, :], (*h.shape[:2], core.args.hc_mult, h.shape[-1])))


def block_chunks(blk, cache, h: mx.array, ids: mx.array, chunk: int) -> list[mx.array]:
    """One deepseek_v4 block over h in `chunk`-position pieces carrying
    `cache` (its DeepseekV4Cache) from one to the next -> one output per
    piece. Each piece passes its own slice of the token ids: the hash-routed
    layers pick experts from them."""
    S = h.shape[1]
    return [blk(h[:, s0:min(s0 + chunk, S)], cache, ids[:, s0:min(s0 + chunk, S)])
            for s0 in range(0, S, chunk)]


def _variant():
    """The scorer's numerics variant, stamped into every cache and result.
    DEFAULT: DeepSeek's reference numerics, which apply the SwiGLU clamp
    (limit = swiglu_limit, 10) to the SHARED expert too. mlx-lm's
    deepseek_v4 builds it unclamped (F195: the clamp fires on ~0.026% of
    shared activations and moves that expert's output 2% on average);
    VQLAB_DS4_SHARED_CLAMP=0 opts into mlx-lm's variant, for comparison only.
    "+f32-head" (always on): logits through the arch's float32 head_logits,
    not a bf16 lm_head cast up. A cache or cell stamped without it (plain
    "shared-clamp", or None) is the OLD head, and the stamp comparison
    (stamp_fields.COMPARED, kl-ladder resume) refuses to mix the two."""
    import os
    clamp = os.environ.get("VQLAB_DS4_SHARED_CLAMP") != "0"
    return f"{SHARED_CLAMP}+{F32_HEAD}" if clamp else F32_HEAD


SHARED_CLAMP = "shared-clamp"     # the reference's SwiGLU clamp on the shared expert (F195)
F32_HEAD = "f32-head"             # logits through the arch's float32 head_logits


def trunk_variant():
    """The parts of _variant() a walk that never reaches the head exercises
    (layer-leverage compares hidden states): the shared-expert clamp, or
    None. Stamping "+f32-head" there would claim a head that never ran."""
    parts = [p for p in _variant().split("+") if p != F32_HEAD]
    return "+".join(parts) or None


def apply_variant(core):
    if SHARED_CLAMP in _variant().split("+"):
        lim = float(getattr(core.args, "swiglu_limit", 10.0) or 10.0)
        n = 0
        for blk in core.layers:
            sh = getattr(getattr(blk, "ffn", None), "shared_experts", None)
            if sh is not None and hasattr(sh, "swiglu_limit"):
                sh.swiglu_limit = lim
                n += 1
        print(f"  [deepseek_v4] shared-expert SwiGLU clamped at {lim:g} on {n} layers "
              f"(reference parity, F195)", flush=True)



def prepare_reference(model) -> None:
    """The scorer's numerics variant on a whole model, for the reference
    forward `score validate-scorer` compares the streamed walk against."""
    apply_variant(getattr(model, "language_model", model).model)


def _register_tokenizer(model_type: str) -> None:
    # Knurlogic's vendored architecture registers the missing HF config at
    # import (max_position_embeddings, rope_theta): exactly what serving does.
    from knurlogic.engine import register as kreg
    kreg.register(model_type)


# --- reference parity (operator notes 1.4) ---------------------------------
# The official inference code ships with the release, under inference/
# (model.py, kernel.py, config.json). Line numbers below are the
# DeepSeek-V4-Flash-Vision-Exp copy read 2026-10-03; mlx-lm is the exo env's
# mlx_lm/models/deepseek_v4.py.
REFERENCE = ("deepseek-ai/DeepSeek-V4-Flash (and -Vision-Exp): "
             "inference/model.py, inference/kernel.py, inference/config.json")

_T = "tests/test_ds4_parity.py::"
PARITY = (
    Parity("shared_expert_swiglu_clamp",
           "MoE.shared_experts = Expert(..., swiglu_limit=args.swiglu_limit) (model.py:682): "
           "the SHARED expert clamps like the routed ones",
           "mlx-lm builds shared_experts with swiglu_limit=0.0 (UNCLAMPED, F195); the scorer's "
           "default variant sets it to swiglu_limit (apply_variant). Serving through stock "
           "mlx-lm is still unclamped",
           "tests/test_ds4_shared_clamp.py::test_plugin_applies_and_stamps",
           probe="shared"),
    Parity("routed_expert_swiglu_clamp",
           "Expert.forward (model.py:653-658): up = clamp(up, -limit, limit); "
           "gate = clamp(gate, max=limit); silu(gate) * up; limit = swiglu_limit (10)",
           "_limited_swiglu (min(gate, limit), clip(up, -limit, limit)) via "
           "SwitchGLU(activation=_DSV4SwiGLU(args.swiglu_limit))",
           _T + "test_routed_clamp_matches_reference", probe="routed"),
    Parity("routing_score_and_bias",
           "Gate.forward (model.py:611-639): scores = sqrtsoftplus(x.float() @ W.float()); "
           "bias added for top-k SELECTION only; weights = unbiased scores at the chosen "
           "experts / their sum, * route_scale (1.5)",
           "MoEGate fallback path (float32): same, with e_score_correction_bias (renamed from "
           "ffn.gate.bias in sanitize) and a +1e-20 in the normalizer",
           _T + "test_gate_matches_reference"),
    Parity("routing_fused_gate_kernel",
           "scores computed in float32 (model.py:612)",
           "non-hash layers on Metal take _moe_gate_kernel, which forms x @ W.T in the "
           "ACTIVATION dtype (bf16) before sqrtsoftplus + bias + top-k: a lower-precision "
           "score, so near-tied experts may be chosen differently. Never measured",
           required=False),
    Parity("hash_routing_layers",
           "layers < n_hash_layers (3): indices = tid2eid[input_ids]; weights from the "
           "unbiased scores, normalized, * route_scale (model.py:599-636)",
           "MoEGate.hash = layer_id < num_hash_layers; inds = tid2eid[ids]; the scorer "
           "passes each chunk's own ids to every block",
           _T + "test_hash_gate_matches_reference"),
    Parity("norm_eps",
           "RMSNorm / per-head q rsqrt / hc_pre all use norm_eps from inference/config.json "
           "(1e-20 in the release, not the dataclass default 1e-6)",
           "mlx-lm reads rms_norm_eps from the HF config.json (1e-20 in the release); "
           "hc_eps 1e-6 both. Config-driven; no test reads both configs",
           required=False),
    Parity("hyperconnection_sinkhorn",
           "hc_split_sinkhorn (kernel.py), hc_sinkhorn_iters=20, hc_eps",
           "mlx-lm _hc_split_sinkhorn_ops / fused Metal kernel, same iters and eps from config",
           required=False),
    Parity("activation_quant_simulation",
           "every fp8 Linear quantizes its INPUT to fp8 (act_quant, ue8m0 block scales) "
           "before the GEMM; kv gets act_quant(64) and the indexer fp4_act_quant (QAT "
           "simulation, model.py:125-133, 410-459, 547)",
           "mlx-lm does NOT simulate activation quantization: it dequantizes fp8 weights to "
           "bf16 at sanitize and runs bf16 activations. A known divergence, never measured",
           required=False),
    Parity("image_token_routing",
           "Vision-Exp: Gate.bias_vl replaces bias for image tokens (input_ids >= vocab_size) "
           "and overrides hash routing for them (model.py:609-633)",
           "text-only mlx-lm has no bias_vl; irrelevant on the text corpora, owned by the "
           "vision runtime (graft-extras carries the tensors)",
           required=False),
)

# Projections mlx-lm's sanitize fuses ("Fuse wq_a + wkv -> wqkv_a, and
# Compressor wkv + wgate -> wkv_gate"); the release stores them apart.
# stream-convert --skeleton-from reads this through the plugin registry.
FUSED = (("attn.wq_a", "attn.wkv", "attn.wqkv_a"),                       # attention
         ("compressor.wkv", "compressor.wgate", "compressor.wkv_gate"))  # its compressors


def act_stats(model_dir, corpora, tokens, args):
    """How often each SwiGLU clamp in PARITY fires: per corpus, the routed
    experts (_DSV4SwiGLU, clamp live) and the shared expert (counted at
    swiglu_limit whether or not the scorer variant applies it). Streams the
    teacher through the streamed scorer. GPU; yields one dict per probe."""
    import pathlib
    import types

    import mlx_lm.models.deepseek_v4 as A
    from mlx_lm.utils import load_tokenizer

    from vqlab.family import model_loader as runtime_load
    from vqlab.core.source.clamps import ClampCounter, corpus_ids

    tok = load_tokenizer(pathlib.Path(model_dir))
    counters = {}
    orig_mlp, orig_act = A.DeepseekV4MLP.__call__, A._DSV4SwiGLU.__call__

    def mlp_call(self, x):                        # the shared expert
        g, u = self.gate_proj(x), self.up_proj(x)
        counters["shared"].add(g, u)
        return self.down_proj(A._limited_swiglu(g, u, self.swiglu_limit))

    def act_call(self, x, gate):                  # routed: SwitchGLU passes (up, gate)
        counters["routed"].add(gate, x)
        return orig_act(self, x, gate)

    A.DeepseekV4MLP.__call__, A._DSV4SwiGLU.__call__ = mlp_call, act_call
    try:
        for name in corpora:
            ids = corpus_ids(tok, name, tokens)
            model, _ = runtime_load.load_for_family("deepseek_v4", model_dir,
                                                    lazy=True, cpu_stream=True)
            core = getattr(model, "language_model", model).model
            lim = float(getattr(core.args, "swiglu_limit", 10.0) or 10.0)
            counters["shared"], counters["routed"] = ClampCounter(lim), ClampCounter(lim)
            for _ in score_deepseek_v4(model, [ids], types.SimpleNamespace(
                    chunk=getattr(args, "chunk", 512),
                    lazy_over_gb=getattr(args, "lazy_over_gb", 16.0))):
                pass                              # the counters are the result
            for probe, c in counters.items():
                # the whole scorer ran, head included: its full variant
                yield {"corpus": name, "tokens": len(ids) - 1, "probe": probe,
                       "variant": _variant(), **c.result()}
            del model, core
            mx.clear_cache()
    finally:
        A.DeepseekV4MLP.__call__, A._DSV4SwiGLU.__call__ = orig_mlp, orig_act


SPEC = FamilyPlugin(
    name="deepseek_v4",
    model_types=("deepseek_v4",),
    fit=FIT,
    # Rule-5 run 2026-10-02 on a 4-layer slice of the exact teacher
    # (sanitize-stream output; layers 0-2 hash-routed, 3 score-routed,
    # compressor/indexer attention), chunk 512, vs a direct resident forward
    # over the same chunks with one shared cache list: logits BITWISE
    # identical (max|d| 0.0) at 2048 and 12288 tokens. Scope: 4 of 43 layers,
    # real weights; the rest of the stack is the same block class.
    # cpu_stream_load: the converted teacher's blocks are ~3.5 GiB.
    # multi_row: a tiny random deepseek_v4 (hash-routed and score-routed
    # layers, compressor and indexer attention past the sliding window)
    # scores each row identically in one pass and alone
    # (tests/test_stream_score.py).
    # validated False: the 2026-10-02 "bitwise at 2048 and 12288" claim
    # predates knurlogic edit 24 and compared the bf16-cast head with itself;
    # the scorer now projects through the arch's float32 head_logits (a
    # harness change for every existing deepseek_v4 cache). A real
    # `vqlab score validate-scorer` run on a DeepSeek-V4-Flash build is owed.
    scorer={"fn": score_deepseek_v4, "family": "deepseek_v4",
            "validated": False, "cpu_stream_load": True, "variant": _variant,
            "prepare": prepare_reference, "multi_row": True},
    tokenizer_register=_register_tokenizer,
    reference=REFERENCE,
    parity=PARITY,
    fused=FUSED,
    act_stats=act_stats,
)
