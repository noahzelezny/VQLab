"""mistral5 (Mistral 5 "NemoChonk", Nano and Flash): the fit layout and the
streamed scorer.

Layout measured from both releases' safetensors headers. The architecture is
knurlogic's (engine/families/mistral5, vendored from mlx-vlm). The teacher is
the release as `vqlab teacher-prep` links it.
"""
from __future__ import annotations

import importlib
from collections.abc import Iterator

import mlx.core as mx

from vqlab.family import FamilyPlugin

FIT = {
    "model_type": "mistral5",
    # an ungated expert, w2(clamped_relu2(w1(x))): two matrices, no gate
    "target_substr": "ffn.experts.",
    "src_key": "layers.{li}.experts.{e}.{key}.weight",
    "proj": {"fc1": ("w1", None), "fc2": ("w2", None)},
    # fc1's outputs are fc2's inputs (through the ReLU): one hidden unit is a
    # row of the first and a column of the second
    "hidden": ("fc1", "fc2"),
    # only mixer numbers hold .attention. tensors (40 of Nano's 72 layer
    # numbers, 52 of Flash's 92): the runtime's blocks, in order
    "block_key": "layers.{li}.attention.",
    # the experts ship as FP4 (two e2m1 codes a byte), one scale per 32 inputs
    "src_quant": "mxfp4",
    "src_scale": ".weight_scale",
}


def whole_fc2(name: str, w: mx.array, config: dict) -> mx.array:
    """An expert fc2 as the release holds it, [experts, out, in]. Knurlogic
    cuts Flash's in four along the input at load (partition_experts, to copy
    the maker's rounding) and gives [4 * experts, out, in / 4], every expert's
    first part first; this is the inverse. Any other tensor is returned as is."""
    count = config["text_config"]["moe"]["num_experts"]
    if ".experts.fc2." not in name or w.shape[0] == count:
        return w
    parts, out, width = w.shape[0] // count, *w.shape[1:]
    return w.reshape(parts, count, out, width).transpose(1, 2, 0, 3).reshape(
        count, out, parts * width)


def tower_tensor(name: str, w: mx.array, config: dict) -> tuple[str, mx.array]:
    """A tensor of the release's vision tower under the module's name and in
    its layout, by the architecture's own mapping; any other as it is."""
    if not name.startswith("vision_encoder."):
        return name, w
    weights = importlib.import_module("mlx_lm.models.mistral5.weights")
    return weights.vision_weight(name, w, config["vision_config"]["num_attention_heads"])


def embed(core, ids: mx.array) -> mx.array:
    """Token ids [B, S] -> the stack's input [B, S, streams, D]: the embedding
    in every stream of the wide residual, as Mistral5Model.__call__ builds it."""
    x = core.embed_tokens(ids)
    return mx.contiguous(mx.broadcast_to(
        x[..., None, :], (*x.shape[:2], core.num_residuals, x.shape[-1])))


def block_chunks(block, cache, h: mx.array, chunk: int) -> list[mx.array]:
    """One block over h in `chunk`-position pieces carrying its cache."""
    return [block(h[:, s:s + chunk], cache) for s in range(0, h.shape[1], chunk)]


def score_mistral5(model, rows: list[list[int]], args) -> Iterator[mx.array]:
    """Streamed mistral5 scorer. Rule 5 is owed: see SPEC's scorer entry.

    Follows Mistral5Model.__call__ / LanguageModel.__call__ in their order:
    embed_tokens, the embedding broadcast over the wide residual's streams,
    each block on (streams, its own cache), then wide_residual_readout, norm
    and the float32 head. The blocks build their own masks from their cache.

    CHUNKED, each layer carrying its cache: the linear-attention state is
    recurrent, and the sparse attention picks its keys from what is cached so
    far. Several rows a pass, as stream_score.score_qwen3_5_moe."""
    from vqlab.core.source.mem_budget import row_logits, stream_rows
    lm = model.language_model
    core = lm.model
    chunk = max(1, int(getattr(args, "chunk", 512) or 512))
    with mx.stream(mx.cpu):
        mx.eval(core.embed_tokens.parameters())
    hs = []
    for r in rows:
        hs.append(embed(core, mx.array([r[:-1]])))
        mx.eval(hs[-1])
    caches = [lm.make_cache() for _ in rows]   # before any layer is dropped
    hs = stream_rows(core, caches, hs, getattr(args, "lazy_over_gb", 8.0),
                     lambda block, c, h, _row: block_chunks(block, c, h, chunk),
                     getattr(args, "memory_check", None))
    with mx.stream(mx.cpu):
        mx.eval(core.wide_residual_readout.parameters(), core.norm.parameters(),
                lm.lm_head.parameters())
    yield from row_logits(hs, chunk, lambda h: lm.speculative_logits_from_hidden(
        core.norm(core.wide_residual_readout(h))))


SPEC = FamilyPlugin(
    name="mistral5",
    model_types=("mistral5",),
    fit=FIT,
    # validated 2026-12-28 by the maintainer on `vqlab score validate-scorer`'s
    # rule-5 PASS of 2026-12-24: bit-exact at 2048 and 12288 tokens on Mistral 5
    # Nano, resident (Flash is too large to hold resident and shares this scorer).
    scorer={"fn": score_mistral5, "family": "mistral5", "validated": True,
            "cpu_stream_load": True, "multi_row": True},
    notes="Mistral 5 Nano 95B-A7B / Flash 422B-A24B: GDP linear attention + sparse attention, "
          "512-expert latent MoE",
    # the router, and the small gates that steer the linear-attention state and
    # the sparse-attention scores: 5632 x (8 to 120) each, no size to win
    keep_fp=("ffn.gate", "w_decay", "w_beta", "indexer.weights_proj"),
    carry=("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.",
           "vision_language_adapter."),
    carried_as=tower_tensor,
    stored=whole_fc2,
)
