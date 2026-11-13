"""qwen4_exp (Qwen3.8-Flash-Next): the reference behaviours VQLab checks.

Flash-Next hashes each token's n-grams into per-layer embedding tables
(PLE). The hash multipliers come from `splitmix64(seed + ...)`; the
checkpoint STORES the ones it was trained with
(`model.layers.<i>.ple.ple_embedding.layer_multipliers`), but the
architecture file discards them and rebuilds them from the config's `seed`
-- whose default was 0 in the mlx-lm fork Knurlogic vendored, against the
reference's 1234 (2026-10-03). Every Flash-Next model, ours and Qwen's own,
read the wrong rows on every token, and nothing compared the rebuilt
multipliers with the stored ones. `ple_multiplier_check` does.
"""
from __future__ import annotations

import pathlib
import re
from collections.abc import Callable

import mlx.core as mx
from mlx import nn

from vqlab.core.artifacts.artifact import Artifact, read_header, text_config
from vqlab.family import FamilyPlugin, Parity, StageNeedsTokens
from vqlab.util.fs import read_json

_KEY = re.compile(r"^model\.layers\.(\d+)\.ple\.ple_embedding\.layer_multipliers$")


def _stored(model_dir: pathlib.Path) -> dict:
    """{layer: [int, ...]} read raw from the shards (headers + a few bytes)."""
    import numpy as np
    idx = Artifact(model_dir).index
    out = {}
    for k, f in idx.items():
        m = _KEY.match(k)
        if not m:
            continue
        h, base = read_header(model_dir / f, with_base=True)
        a, b = h[k]["data_offsets"]
        with open(model_dir / f, "rb") as fh:
            fh.seek(base + a)
            out[int(m.group(1))] = [int(x) for x in np.frombuffer(fh.read(b - a), dtype=np.int64)]
    return out


def _default(cls, name):
    """A dataclass field's default, whether declared plain or as a factory."""
    import dataclasses
    f = cls.__dataclass_fields__[name]
    return f.default_factory() if f.default is dataclasses.MISSING else f.default


def rebuilt(model_dir: pathlib.Path) -> dict:
    """{layer: [int, ...]} as the LOADED architecture rebuilds them from this
    config (its own TextArgs default fills a missing `seed`)."""
    import importlib

    import vqlab  # noqa: F401  serves knurlogic's architecture as mlx_lm.models.qwen4_exp
    A = importlib.import_module("mlx_lm.models.qwen4_exp")
    cfg = read_json(model_dir / "config.json")
    t = text_config(cfg)
    seed = t.get("seed", _default(A.TextArgs, "seed"))
    ids = t.get("ple_layer_ids", _default(A.TextArgs, "ple_layer_ids"))
    v, n = t["vocab_size"], t["ngram_size"]
    half = max(1, (((1 << 63) - 1) // max(v, 1)) // 2)
    out = {}
    for li in range(t["num_hidden_layers"]):
        if li + 1 not in ids:
            continue
        base = seed + A._PRIME_1 * ids.index(li + 1)
        out[li] = [2 * (A._splitmix64((base + A._GAMMA * (i + 1)) & A._MASK64) % half) + 1
                   for i in range(n)]
    return out


def used(model_dir: pathlib.Path) -> dict:
    """{layer: [int, ...]} the multipliers the LOADED runtime actually hashes
    with: the model is built lazily from this config (nothing allocated), the
    checkpoint's stored multiplier tensors go through the architecture's own
    sanitize (knurlogic edit 4 adopts them there), and each PLE module's
    `_mults` is read back. This tests the path that runs, not a formula."""
    import importlib

    import mlx.core as mx

    import vqlab  # noqa: F401
    A = importlib.import_module("mlx_lm.models.qwen4_exp")
    cfg = read_json(model_dir / "config.json")
    model = A.Model(A.ModelArgs.from_dict(cfg))
    stored = {f"model.layers.{li}.ple.ple_embedding.layer_multipliers": mx.array(v, dtype=mx.int64)
              for li, v in _stored(model_dir).items()}
    target = model.language_model if hasattr(model, "language_model") else model
    san = getattr(target, "sanitize", None) or model.sanitize
    san(dict(stored))
    out = {}
    for li, layer in enumerate(target.model.layers if hasattr(target, "model") else target.layers):
        ple = getattr(layer, "ple", None)
        if ple is not None:
            out[li] = [int(x) for x in ple.ple_embedding._mults.tolist()]
    return out


def ple_multiplier_check(model_dir, runtime: bool = True) -> list:
    """[(layer, stored, runtime)] for every PLE layer whose multipliers in the
    LOADED runtime (runtime=True; the formula rebuild with False) differ from
    the checkpoint's stored ones; [] when they agree (or none are stored)."""
    d = pathlib.Path(model_dir)
    s = _stored(d)
    r = used(d) if runtime else rebuilt(d)
    return [(li, s[li], r.get(li)) for li in sorted(s) if s[li] != r.get(li)]


def ple_contexts(core, ids: mx.array, chunk: int) -> list[mx.array] | None:
    """One row's PLE n-gram context per `chunk`: the ctx_len ids
    immediately before the chunk, EOS-padded at the start of the sequence
    (None without PLE layers)."""
    if not core.ple_layers:
        return None
    ctx = core.args.ngram_size - 1
    eos = core.args.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    pad = mx.full((ids.shape[0], ctx), eos, ids.dtype)
    hist = mx.concatenate([pad, ids], axis=1)
    return [hist[:, s:s + ctx] for s in range(0, ids.shape[1], chunk)]


def embed(core, ids: mx.array) -> mx.array:
    """Token ids [B, S] -> the stack's input [B, S, hc * H]: the embedding
    tiled into the `hc` hyper-connection residual streams."""
    return mx.tile(core.embed_tokens(ids), (1, 1, core.hc))


def head(model: nn.Module) -> tuple[Callable[[mx.array], mx.array], nn.Module]:
    """(projection, owner): the output projection after
    `hyper_connection_mixer`, lm_head or the tied embedding as a linear
    (Model builds no lm_head when tied), and the module that holds its
    weights."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        return model.model.embed_tokens.as_linear, model.model.embed_tokens
    return lm_head, lm_head


def stage_forward(model: nn.Module, lo: int, hi: int, with_head: bool, x: mx.array,
                  tokens: mx.array | None) -> mx.array:
    """Layers [lo, hi) of a qwen4_exp model on tokens `x` (lo == 0) or a
    hidden, uncached, as one Model.__call__ on the text path computes them
    (FamilyPlugin.stage_forward). The generic sliced re-entry cannot be
    used: the stack tiles the embedding into `hc` residual streams (a later
    stage's hidden is [B, S, hc * H], which re-entry would tile again), its
    PLE layers read the token ids, which a hidden does not carry, and it has
    no final `norm`: `hyper_connection_mixer` folds the streams back to H,
    then the head. `tokens` are the batch's ids (`x` itself on the first
    stage); StageNeedsTokens if a PLE layer in range has none."""
    core = model.model
    arch = type(core).__call__.__globals__
    layers = core.layers[lo:hi]
    if tokens is None and any(layer.ple is not None for layer in layers):
        raise StageNeedsTokens(f"qwen4_exp layers [{lo}, {hi}) read the token ids (PLE) "
                         "and none were given")
    h = embed(core, x) if lo == 0 else x
    mask = arch["create_attention_mask"](h, None)
    conv_mask = arch["create_ssm_mask"](h, None)
    ctx = ple_contexts(core, tokens, tokens.shape[1]) if tokens is not None else None
    prev_ctx = ctx[0] if ctx else None
    for layer in layers:
        h = layer(h, core.rope, mask, conv_mask, None, None, tokens, prev_ctx)
    if not with_head:
        return h
    return head(model)[0](core.hyper_connection_mixer(h))


SPEC = FamilyPlugin(
    name="qwen4_exp",
    model_types=("qwen4_exp",),
    notes="Qwen3.8-Flash-Next; architecture from knurlogic (stock mlx-lm 0.32 has none)",
    reference="Qwen/Qwen3.8-Flash-Next modeling code; the checkpoint's own stored "
              "ple_embedding.layer_multipliers",
    stage_forward=stage_forward,
    parity=(
        Parity(
            name="ple_hash_multipliers",
            reference="n-gram hash multipliers = splitmix64(seed=1234 + PRIME*layer + GAMMA*i); "
                      "the trained values are STORED in the checkpoint (layer_multipliers)",
            runtime="the architecture rebuilds them from config `seed` (default was 0 in the "
                    "fork; knurlogic family-audit fixes it to 1234); "
                    "vqlab.family.qwen4_exp.ple_multiplier_check compares rebuilt vs stored",
            test="tests/test_qwen4_exp_parity.py::test_ple_multipliers_match_stored",
        ),
    ),
)
