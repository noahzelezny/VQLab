"""mtp-dspark-init: an UNTRAINED (random-init) DSpark drafter sidecar for a
qwen3_5_moe trunk.

    vqlab mtp-dspark-init --model <trunk artifact> [--out <file>] [--seed 1234]
        [--block-size 8] [--target-layers 11,23,35,39] [--markov-rank 256]
        [--noise-token-id 248319] [--intermediate-size 4096] [--window 128]
        [--stages 2] [--target-norm]

Why: the serving side (knurlogic, docs/design/qwen-dspark.md section 2) has to
prove a sidecar loads, drafts and verifies -- the emitted tokens equal plain
decoding -- before any drafter is trained. A random head drafts badly, which
costs rejections, never a wrong token, so it is the cheapest loadable
contract test. The trained drafter later replaces these bytes, same names.

The layout is the spec's: `dspark_num_stages` stages (default two), every
key under `mtp.<stage>.`, each stage a full-attention layer in the trunk's
own attention shape (read off the trunk's first full-attention layer, gate
half of q_proj included) with a dense SwiGLU; stage 0 adds main_proj
[D, D * n_targets] and main_norm, the last stage norm,
markov_head.markov_w{1,2} and confidence_head.proj (shapes as DeepSeek's
deepseek_v4_dspark.py: w1 an Embedding [V, R], w2 a Linear R -> V, the
confidence proj [1, D + R]); middle stages carry only the trunk-shaped
layer. With `dspark_target_norm` (metadata "true"; absent = off), stage 0
also holds one RMSNorm gain per target layer, `mtp.0.target_norms.<i>.weight`
[D] (i the target's index in dspark_target_layer_ids), applied to that
layer's captured output before the concatenation main_proj reads: the last
target is captured pre-final-norm at a far larger scale than the others.

Linears are bf16 N(0, initializer_range); RMSNorm gains are stored the way
the trunk's post-sanitize layers store them, as GAINS (mlx-lm's qwen3_5
sanitize has already added the +1 of the HF delta convention, docs/MTP.md
2a), so 1.0 is the identity and the sidecar needs no norm shift. The dspark
config keys go in the file's `__metadata__`; the trunk's config.json is never
touched. CPU only: numpy, no mlx.
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
from typing import NamedTuple

import numpy as np

from vqlab.core.artifacts.artifact import Artifact, text_config, write_safetensors_bytes
from vqlab.util.fs import GIB

log = logging.getLogger(__name__)

FAMILIES = ("qwen3_5_moe", "qwen3_5_moe_text")
SIDECAR = "dspark-head.safetensors"
DEFAULT_STAGES = 2               # the spec's stage count (`dspark_num_stages`)
DEFAULT_SEED = 1234              # lab rule: nothing random unless asked; -1 opts in
# the spec's 35B values (qwen-dspark.md section 2, config-keys table)
DEFAULT_BLOCK_SIZE = 8
DEFAULT_TARGET_LAYERS = (11, 23, 35, 39)
DEFAULT_MARKOV_RANK = 256
DEFAULT_NOISE_TOKEN_ID = 248319
DEFAULT_INTERMEDIATE = 4096      # the stages' dense SwiGLU width (spec)
# committed positions each stage's window holds: DeepSeek's sliding_window carried over (a
# setting: `dspark_window`; knurlogic's Qwen head reads it from the sidecar)
DEFAULT_WINDOW = 128
NORM_GAIN = 1.0                  # identity for a stored gain (see docstring)


class Geometry(NamedTuple):
    """The trunk dimensions one drafter stage is built at."""
    hidden: int
    vocab: int
    heads: int
    kv_heads: int
    head_dim: int
    q_out: int                   # heads * head_dim, x2 with the output gate
    init_std: float


def trunk_geometry(art: Artifact) -> Geometry:
    """The trunk's attention shape, from its config and CHECKED against the
    stored shapes of its first full-attention layer (a stage must match the
    trunk's layer exactly, gate half included)."""
    cfg = text_config(art.config)
    if cfg.get("model_type") not in FAMILIES and art.config.get("model_type") not in FAMILIES:
        raise SystemExit(f"{art.dir}: model_type {cfg.get('model_type')!r} is not qwen3_5_moe")
    D, H, KV, hd = (cfg[k] for k in ("hidden_size", "num_attention_heads",
                                     "num_key_value_heads", "head_dim"))
    q_out = H * hd * (2 if cfg.get("attn_output_gate") else 1)
    std = float(cfg.get("initializer_range", 0.02))
    geo = Geometry(D, cfg["vocab_size"], H, KV, hd, q_out, std)
    fa = cfg.get("layer_types", []).index("full_attention")
    attn = next((m.rsplit(".", 1)[0] for m in art.modules
                 if m.endswith(f"layers.{fa}.self_attn.q_proj")), None)
    if attn is None:
        raise SystemExit(f"{art.dir}: no layers.{fa}.self_attn.q_proj in the index")
    for proj, want in _attn_shapes(geo).items():
        got = art.linear(f"{attn}.{proj}")
        if got is None or (got.shape[1], got.shape[2]) != tuple(want):
            raise SystemExit(f"{attn}.{proj}: trunk stores {got and got.shape[1:]}, "
                             f"config says {want}")
    return geo


def _attn_shapes(g: Geometry) -> dict[str, list[int]]:
    kv = g.kv_heads * g.head_dim
    return {"q_proj": [g.q_out, g.hidden], "k_proj": [kv, g.hidden],
            "v_proj": [kv, g.hidden], "o_proj": [g.hidden, g.heads * g.head_dim]}


def sidecar_shapes(g: Geometry, n_targets: int, rank: int, intermediate: int,
                   stages: int = DEFAULT_STAGES,
                   target_norm: bool = False) -> dict[str, tuple[list[int], bool]]:
    """{key: (shape, is_norm)} of the whole sidecar: the one home of the
    layout (module docstring)."""
    if stages < 1:
        raise SystemExit(f"--stages {stages}: give at least 1")
    D = g.hidden
    out: dict[str, tuple[list[int], bool]] = {}
    for s in range(stages):
        p = f"mtp.{s}."
        for n in ("input_layernorm", "post_attention_layernorm"):
            out[f"{p}{n}.weight"] = ([D], True)
        for n in ("q_norm", "k_norm"):
            out[f"{p}self_attn.{n}.weight"] = ([g.head_dim], True)
        for proj, shape in _attn_shapes(g).items():
            out[f"{p}self_attn.{proj}.weight"] = (shape, False)
        out[f"{p}mlp.gate_proj.weight"] = ([intermediate, D], False)
        out[f"{p}mlp.up_proj.weight"] = ([intermediate, D], False)
        out[f"{p}mlp.down_proj.weight"] = ([D, intermediate], False)
        if s == 0:
            out[f"{p}main_proj.weight"] = ([D, D * n_targets], False)
            out[f"{p}main_norm.weight"] = ([D], True)
            if target_norm:
                out |= {f"{p}target_norms.{i}.weight": ([D], True) for i in range(n_targets)}
        if s == stages - 1:
            out[f"{p}norm.weight"] = ([D], True)
            out[f"{p}markov_head.markov_w1.weight"] = ([g.vocab, rank], False)
            out[f"{p}markov_head.markov_w2.weight"] = ([g.vocab, rank], False)
            out[f"{p}confidence_head.proj.weight"] = ([1, D + rank], False)
    return out


def to_bf16_bytes(x: np.ndarray) -> bytes:
    """float32 -> bf16 bytes, round to nearest even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def init_tensors(shapes: dict[str, tuple[list[int], bool]], std: float,
                 seed: int) -> dict[str, tuple[str, list[int], bytes]]:
    """Norm gains F32 at NORM_GAIN (the trunk stores its norms F32); every
    linear bf16 N(0, std), drawn in sorted key order from one generator so a
    seed fixes every byte."""
    rng = np.random.default_rng(None if seed == -1 else seed)
    out = {}
    for k in sorted(shapes):
        shape, is_norm = shapes[k]
        if is_norm:
            out[k] = ("F32", shape, np.full(shape, NORM_GAIN, "<f4").tobytes())
        else:
            out[k] = ("BF16", shape, to_bf16_bytes(rng.standard_normal(shape, np.float32) * std))
    return out


def dspark_metadata(block_size: int, targets: list[int], rank: int, noise_id: int,
                    seed: int, std: float, intermediate: int,
                    window: int = DEFAULT_WINDOW, stages: int = DEFAULT_STAGES,
                    target_norm: bool = False) -> dict[str, str]:
    """The sidecar's `__metadata__` (strings only): the four spec config keys
    plus how the bytes were made. `dspark_target_norm` is written only when
    on, so a sidecar without it is byte-for-byte the one before it existed."""
    meta = {"format": "mlx", "built_by": "vqlab mtp-dspark-init", "trained": "false",
            "dspark_block_size": str(block_size), "dspark_target_layer_ids": json.dumps(targets),
            "dspark_markov_rank": str(rank), "dspark_noise_token_id": str(noise_id),
            "dspark_num_stages": str(stages), "dspark_intermediate_size": str(intermediate),
            "dspark_window": str(window),
            "seed": str(seed), "init": f"linears bf16 normal(0, {std}); norms F32 gain {NORM_GAIN}",
            "norm_convention": "gain (post-sanitize, identity at 1.0; no +1 shift)"}
    return meta | ({"dspark_target_norm": "true"} if target_norm else {})


def build(model: pathlib.Path, out: pathlib.Path, *, seed: int = DEFAULT_SEED,
          block_size: int = DEFAULT_BLOCK_SIZE,
          targets: tuple[int, ...] = DEFAULT_TARGET_LAYERS,
          rank: int = DEFAULT_MARKOV_RANK, noise_id: int = DEFAULT_NOISE_TOKEN_ID,
          intermediate: int = DEFAULT_INTERMEDIATE,
          window: int = DEFAULT_WINDOW, stages: int = DEFAULT_STAGES,
          target_norm: bool = False) -> dict[str, str]:
    """Write the sidecar to `out`; returns its metadata."""
    art = Artifact.open(model)
    g = trunk_geometry(art)
    n_layers = text_config(art.config)["num_hidden_layers"]
    if not targets or any(not 0 <= t < n_layers for t in targets):
        raise SystemExit(f"--target-layers {list(targets)}: each must be in [0, {n_layers})")
    if not 0 <= noise_id < g.vocab:
        raise SystemExit(f"--noise-token-id {noise_id} outside the vocab ({g.vocab})")
    shapes = sidecar_shapes(g, len(targets), rank, intermediate, stages, target_norm)
    log.info("%s: %d tensors at D=%d V=%d", out, len(shapes), g.hidden, g.vocab)
    if window < block_size:
        raise SystemExit(f"--window {window} < --block-size {block_size}")
    meta = dspark_metadata(block_size, list(targets), rank, noise_id, seed, g.init_std,
                           intermediate, window, stages, target_norm)
    write_safetensors_bytes(out, init_tensors(shapes, g.init_std, seed), meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vqlab mtp-dspark-init", description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="the trunk artifact dir")
    ap.add_argument("--out", help=f"default <model>/{SIDECAR}")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="-1 = random")
    ap.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    ap.add_argument("--target-layers", default=",".join(map(str, DEFAULT_TARGET_LAYERS)))
    ap.add_argument("--markov-rank", type=int, default=DEFAULT_MARKOV_RANK)
    ap.add_argument("--noise-token-id", type=int, default=DEFAULT_NOISE_TOKEN_ID)
    ap.add_argument("--intermediate-size", type=int, default=DEFAULT_INTERMEDIATE)
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                    help="committed positions per stage window (`dspark_window`)")
    ap.add_argument("--stages", type=int, default=DEFAULT_STAGES,
                    help="drafter stages (`dspark_num_stages`)")
    ap.add_argument("--target-norm", action="store_true",
                    help="an RMSNorm gain per target layer before main_proj "
                         "(`dspark_target_norm`)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model = pathlib.Path(a.model)
    out = pathlib.Path(a.out) if a.out else model / SIDECAR
    meta = build(model, out, seed=a.seed, block_size=a.block_size,
                 targets=tuple(int(t) for t in a.target_layers.split(",")),
                 rank=a.markov_rank, noise_id=a.noise_token_id, intermediate=a.intermediate_size,
                 window=a.window, stages=a.stages, target_norm=a.target_norm)
    print(f"{out}: {out.stat().st_size / GIB:.3f} GiB")
    for k, v in meta.items():
        print(f"  {k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
