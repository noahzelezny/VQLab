"""Per-token training bytes of each piece of a qwen3_5_moe layer, whole and
chunked: where `mem_estimate`'s SCAN_SAVED_COPIES and MLP_SAVED_COPIES come
from.

    python -m vqlab.selftest.chunk_bytes            the 35B's layer shape
    python -m vqlab.selftest.chunk_bytes --tiny     the selftest's shape (seconds)

A PLAIN fp32 layer (random weights, no VQ, on the CPU: gather_mm runs
there only in fp32), built from a config's shape with few experts (the
routed cost per token does not depend on how many there are), so nothing
is loaded. Each piece's backward under the training graph (`train_graph`)
is timed for its peak memory at two row lengths; the slope between them is
its bytes per token, and the same with the piece's chunk flag on is what
the flag saves. It measures this interpreter on this layer, not the VQ
graph on a GPU: the seeds' slope is the GPU's, and an A/B there is what
says whether these savings hold.
"""
from __future__ import annotations

import argparse
import gc
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import mlx.core as mx

from vqlab.fit import vq_train

# the 35B's text shape (Qwen3.5/3.6-35B-A3B), experts cut to 32
SHAPE_35B = {"hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 2,
             "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
             "linear_key_head_dim": 128, "linear_value_head_dim": 128, "num_experts": 32,
             "num_experts_per_tok": 8, "moe_intermediate_size": 512,
             "shared_expert_intermediate_size": 512}
SHAPE_TINY = {"hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2,
              "head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
              "linear_key_head_dim": 8, "linear_value_head_dim": 8, "num_experts": 6,
              "num_experts_per_tok": 2, "moe_intermediate_size": 12,
              "shared_expert_intermediate_size": 10}


@dataclass(frozen=True)
class Slope:
    """One piece's bytes per token: whole, and with its chunk flag on."""
    piece: str
    whole: float
    chunked: float

    @property
    def saved(self) -> float:
        return self.whole - self.chunked


def layer_model(shape: dict):
    """A two-layer qwen3_5_moe (a linear-attention layer, then a full one)
    of `shape`, random fp32 weights."""
    from mlx_lm.models import qwen3_5_moe
    text = {"model_type": "qwen3_5_moe_text", "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "full_attention_interval": 2, "linear_conv_kernel_dim": 4,
            "intermediate_size": shape["moe_intermediate_size"], "vocab_size": 64,
            "rms_norm_eps": 1e-6, "hidden_act": "silu", "max_position_embeddings": 32768,
            "attn_output_gate": True, "tie_word_embeddings": False,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1e7,
                                "partial_rotary_factor": 0.25}, **shape}
    model = qwen3_5_moe.Model(qwen3_5_moe.ModelArgs.from_dict(
        {"model_type": "qwen3_5_moe", "text_config": text}))
    mx.eval(model.parameters())
    return model


def peak_bytes(model, piece: Callable[[mx.array], mx.array], tokens: int, **chunks: int
               ) -> int:
    """The peak of one backward of `piece` over a [1, tokens, H] input under
    the training graph with `chunks` (train_graph's chunk arguments), above
    what was resident before it."""
    hidden = vq_train.decoder_stack(model).layers[0].input_layernorm.weight.shape[0]
    x = mx.random.normal((1, tokens, hidden)) * 0.1
    ct = mx.ones_like(x)
    mx.eval(x, ct)
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    base = mx.get_active_memory()
    with vq_train.train_graph(model, checkpoint_layers=False, **chunks):
        mx.eval(mx.grad(lambda x: mx.sum(piece(x) * ct))(x))
    return mx.get_peak_memory() - base


def measure(shape: dict, tokens: Sequence[int] = (512, 1024), chunk: int = 128
            ) -> list[Slope]:
    """Every piece's bytes per token between the two row lengths, whole and
    with its flag at `chunk`: linear attention (--scan-chunk), the MoE
    block (--mlp-chunk), full attention (--attn-chunk)."""
    model = layer_model(shape)
    lin, full = vq_train.decoder_stack(model).layers
    pieces = {
        "linear-attn": (lambda x: lin.linear_attn(lin.input_layernorm(x), None, None),
                        "scan_chunk"),
        "moe": (lin.mlp, "mlp_chunk"),
        "full-attn": (lambda x: full.self_attn(full.input_layernorm(x), "causal", None),
                      "attn_chunk"),
    }
    a, b = tokens

    def slope(fn, **chunks) -> float:
        return (peak_bytes(model, fn, b, **chunks) - peak_bytes(model, fn, a, **chunks)) / (b - a)
    return [Slope(name, slope(fn), slope(fn, **{flag: chunk}))
            for name, (fn, flag) in pieces.items()]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vqlab.selftest.chunk_bytes",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiny", action="store_true", help="the selftest's shape (seconds)")
    ap.add_argument("--chunk", type=int, default=128)
    a = ap.parse_args(argv)
    mx.set_default_device(mx.cpu)
    for s in measure(SHAPE_TINY if a.tiny else SHAPE_35B, chunk=a.chunk):
        print(f"{s.piece:12s} {s.whole / 1024:8.1f} KiB/token whole, "
              f"{s.chunked / 1024:8.1f} chunked at {a.chunk}, saves {s.saved / 1024:8.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
