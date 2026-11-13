"""The selftest's tiny synthetic models: a dense checkpoint, a qwen3_5-shaped
MoE teacher + VQ base (geo-build), an affine MoE base (fit-moe), an
unknown-family teacher (family-profile / onboard), a decoder that turns any
VQ artifact back into dense weights, a 2-layer llama teacher with its VQ
student (fit distill), and a tiny qwen3_5_moe in the 35B's shape (LoRA; as a
skip-zero VQ base, `tiny_dead_row_moe` packed by sz-pack; with refinement
stages over it, `tiny_staged_artifact`)."""
from __future__ import annotations

import pathlib
from typing import Any

import mlx.core as mx
import numpy as np

from vqlab.core.artifacts.artifact import Artifact
from vqlab.util.fs import read_json, write_json

# tiny geometry: IN divisible by group(64) and dim; OUT small.
LAYERS, OUT_D, IN_D, G = 2, 64, 128, 64
KEY = "model.language_model.layers.{li}.mlp.{key}.weight"
PROJS = ("gate_proj", "up_proj", "down_proj")


def make_source(d: pathlib.Path):
    """A tiny checkpoint shaped like a dense qwen MLP stack."""
    mx.random.seed(7)
    w, wm = {}, {}
    # Draw subvectors from a small set of centres so the tensors are actually
    # VQ-compressible, the way real weights are. Pure gaussian noise fits at
    # relerr ~0.34 even when healthy, which would leave a COLLAPSED tensor
    # (relerr 1.0) sitting below 3x the median — invisible to the relative
    # gate. A fixture has to be realistic enough for the gate under test to
    # be able to fire.
    centres = mx.random.normal((16, 2)) * 0.05
    for li in range(LAYERS):
        for proj in PROJS:
            k = KEY.format(li=li, key=proj)
            pick = mx.random.randint(0, centres.shape[0], (OUT_D * IN_D // 2,))
            sub = centres[pick] + mx.random.normal((OUT_D * IN_D // 2, 2)) * 0.002
            w[k] = sub.reshape(OUT_D, IN_D).astype(mx.bfloat16)
            wm[k] = "model-00001-of-00001.safetensors"
    d.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(d / "model-00001-of-00001.safetensors"), w)
    write_json(d / "model.safetensors.index.json", {"metadata": {}, "weight_map": wm}, indent=1)
    write_json(d / "config.json", {"model_type": "qwen3", "quantization": {"group_size": G, "bits": 4}}, indent=1)


def geo_fixture(tmp: pathlib.Path):
    """A qwen3_5-shaped MoE teacher + a VQ base artifact for geo-build: one
    module, E=2 experts, IN=128 so d4 gives nsub=32 (geo-build refuses
    ragged packing). The base carries its OWN build record so the child's
    lineage link can be checked."""
    from vqlab.records import provenance
    E, I, H = 2, 8, 128
    teacher, base = tmp / "geo-teacher", tmp / "geo-base"
    teacher.mkdir(); base.mkdir()
    mx.random.seed(11)
    tk = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    mx.save_safetensors(str(teacher / "t.safetensors"),
                        {tk: (mx.random.normal((E, 2 * I, H)) * .05).astype(mx.bfloat16)})
    write_json(teacher / "model.safetensors.index.json", {"weight_map": {tk: "t.safetensors"}})
    mod = "model.language_model.layers.0.mlp.switch_mlp.gate_proj"
    w = {mod + ".codes": mx.zeros((E, I, H // 2), mx.uint8),
         mod + ".codebook": mx.zeros((256, 2), mx.float16),
         mod + ".vq_scales": mx.ones((E, I, H // G), mx.float16)}
    mx.save_safetensors(str(base / "model-00001-of-00001.safetensors"), w)
    write_json(base / "model.safetensors.index.json", {"weight_map": {k: "model-00001-of-00001.safetensors" for k in w}})
    write_json(base / "config.json", {"model_type": "qwen3_5_moe", "vq_modules": {mod: {
        "experts": E, "out": I, "in": H, "group": G, "dim": 2, "k": 256}}})
    brec = provenance.write_build_record(base, tool="selftest-fixture")
    gm = tmp / "geomap.json"
    write_json(gm, {mod: {"dim": 4, "k": 16}})
    return {"teacher": teacher, "base": base, "map": gm, "module": mod,
            "out": tmp / "geo-out", "base_id": brec["id"]}


def moe_fixture(mt: pathlib.Path, mb: pathlib.Path):
    """A one-module MoE teacher + an affine (2-bit) base for fit-moe.
    Returns the base module name."""
    mt.mkdir(); mb.mkdir()
    E_, I_, H_ = 2, 8, 128
    tk = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    mx.save_safetensors(str(mt / "t.safetensors"),
                        {tk: (mx.random.normal((E_, 2 * I_, H_)) * .05).astype(mx.bfloat16)})
    write_json(mt / "model.safetensors.index.json", {"weight_map": {tk: "t.safetensors"}})
    bm = "model.language_model.layers.0.mlp.switch_mlp.gate_proj"
    bw = {bm + ".weight": mx.zeros((E_, I_, H_ * 2 // 32), mx.uint32),
          bm + ".scales": mx.ones((E_, I_, H_ // G), mx.float16),
          bm + ".biases": mx.zeros((E_, I_, H_ // G), mx.float16)}
    mx.save_safetensors(str(mb / "model-00001-of-00001.safetensors"), bw)
    write_json(mb / "model.safetensors.index.json", {"weight_map": {k: "model-00001-of-00001.safetensors" for k in bw}})
    write_json(mb / "config.json", {"model_type": "qwen3_5_moe",
               "quantization": {"group_size": G, "bits": 4,
                                bm: {"group_size": G, "bits": 2}}})
    return bm


def novel_teacher(U: pathlib.Path):
    """A teacher of a family nothing knows (model_type novelmoe)."""
    U.mkdir()
    wn = {f"transformer.blocks.{li}.moe.experts.{p_}.weight":
          mx.zeros((4, 64, 128), mx.bfloat16)
          for li in range(2) for p_ in ("w1", "w2", "w3")}
    mx.save_safetensors(str(U / "model.safetensors"), wn)
    write_json(U / "config.json", {"model_type": "novelmoe", "num_hidden_layers": 2,
               "num_experts": 4, "hidden_size": 128})


def decode_all(art: pathlib.Path):
    """Decode every VQ tensor in an artifact to dense weights."""
    from vqlab.runtime import vq_pack
    cfg = read_json(art / "config.json")
    mods = cfg.get("vq_modules") or cfg.get("vq_linear") or {}
    idx = Artifact(art).index
    out = {}
    for m, meta in mods.items():
        shard = art / idx[m + ".codes"]
        with mx.stream(mx.cpu):
            data = mx.load(str(shard))
            mx.eval(list(data.values()))
        codes, cb = data[m + ".codes"], data[m + ".codebook"]
        sc = data[m + ".vq_scales"]
        D = int(cb.shape[1])
        nsub = meta["in"] // D
        c = codes.reshape(-1, codes.shape[-2], codes.shape[-1])   # [E, OUT, NSUB or words]
        if meta.get("pack_bits"):
            c = mx.array(vq_pack.unpack(np_of(c), nsub, meta["pack_bits"]))
        c = c.reshape(-1, nsub)
        w = cb.astype(mx.float32)[c.reshape(-1).astype(mx.int32)]
        w = w.reshape(c.shape[0], nsub * D)
        w = w.reshape(c.shape[0], meta["in"] // meta["group"], meta["group"])
        w = w * sc.reshape(-1, meta["in"] // meta["group"])[..., None].astype(mx.float32)
        out[m] = w.reshape(c.shape[0], meta["in"])
        mx.eval(out[m])
    return out


def np_of(a):
    return np.array(a)


# ---------------------------------------------------------------- distill
DISTILL_VOCAB = 96


def tiny_lm(seed: int = 0, layers: int = 2):
    """A small mlx-lm llama (2 layers by default) that trains on the CPU in seconds."""
    from mlx_lm.models import llama
    mx.random.seed(seed)
    model = llama.Model(llama.ModelArgs(
        model_type="llama", hidden_size=64, num_hidden_layers=layers, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=4, rms_norm_eps=1e-5,
        vocab_size=DISTILL_VOCAB, tie_word_embeddings=False))
    mx.eval(model.parameters())
    return model


def tiny_vq_student(teacher, k: int = 16, dim: int = 2, group: int = 32):
    """A copy of `teacher` whose MLP linears are VQLinear fits of its weights
    (fit_dense_vq.fit_tensor, unpacked codes) -> (student, VQ module names)."""
    from vqlab.fit.fit_dense_vq import fit_tensor
    from vqlab.runtime.vq_dense import VQLinear
    student = tiny_lm(layers=len(teacher.model.layers))
    student.update(teacher.parameters())
    names = []
    for li, layer in enumerate(student.model.layers):
        for proj in PROJS:
            w = getattr(layer.mlp, proj).weight
            codes, cb, scales, _ = fit_tensor(w, k, dim, group, iters=4, init_cap=4096)
            setattr(layer.mlp, proj, VQLinear(codes[0], cb, scales[0], group_size=group))
            names.append(f"model.layers.{li}.mlp.{proj}")
    mx.eval(student.parameters())
    return student, names


def save_tiny_artifact(model, d: pathlib.Path) -> pathlib.Path:
    """`model`'s parameters as a one-shard artifact keyed by parameter path."""
    from mlx.utils import tree_flatten
    d.mkdir(parents=True)
    mx.save_safetensors(str(d / "model.safetensors"), dict(tree_flatten(model.parameters())))
    write_json(d / "config.json", {"model_type": "llama", "vocab_size": DISTILL_VOCAB,
                                   "hidden_size": model.args.hidden_size,
                                   "num_hidden_layers": len(model.layers)})
    (d / "tokenizer.json").write_text("{}")
    return d


def tiny_targets(model, rows, d: pathlib.Path, top_k: int = DISTILL_VOCAB) -> pathlib.Path:
    """A top-k cache of `model` over `rows` at `d` (core/source/topk_cache.py).
    The default keeps the full vocabulary: at T=1 the objective is then
    exactly the canary's KL."""
    from vqlab.core.source import topk_cache
    top = topk_cache.teacher_topk(model, rows, top_k=top_k, batch_size=4)
    topk_cache.write(d, rows, top, {"teacher": "tiny-teacher", "source": "teacher_selfgen",
                                    "seeds": ["synthetic"], "temp": 1.0, "gen_seed": 0})
    return d


def tiny_distill_batch(rows: int, seq: int, n_micro: int, layers: int = 4):
    """A tiny VQ llama (codebooks and scales unfrozen; 4 layers so a stage
    that is neither first nor last is exercised) and `n_micro` microbatches
    of top-32 targets from its fp teacher (distill_train.microbatches) ->
    (student, microbatches)."""
    from vqlab.core.source import topk_cache
    from vqlab.fit import vq_train
    from vqlab.fit.distill_train import microbatches
    teacher = tiny_lm(layers=layers)
    student, _ = tiny_vq_student(teacher)
    tokens = np.random.default_rng(5).integers(0, DISTILL_VOCAB, (rows, seq)).astype(np.int32)
    top = topk_cache.teacher_topk(teacher, tokens, top_k=32, batch_size=rows)
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    return student, microbatches((mx.array(tokens), top.indices, top.logprobs, None), n_micro)


def random_vq(rng, rows: int, in_d: int, k: int, dim: int, group: int):
    """Random VQ tensors for `rows` output rows of width `in_d`: (uint8
    codes [rows, in_d/dim], fp16 codebook [k, dim], fp16 scales
    [rows, in_d/group]) as numpy."""
    codes = rng.integers(0, k, (rows, in_d // dim)).astype(np.uint8)
    cb = (rng.standard_normal((k, dim)) * 0.5).astype(np.float16)
    sc = rng.uniform(0.5, 1.5, (rows, in_d // group)).astype(np.float16)
    return codes, cb, sc


def tiny_vq_switch(seed: int = 1, n_exp: int = 4, out_d: int = 8, in_d: int = 64,
                   k: int = 16, dim: int = 2, group: int = 32):
    """A VQSwitchLinear (the runtime's MoE expert stack) with random codes,
    codebook and scales -> (module, codes, codebook, scales as numpy)."""
    from vqlab.runtime.vq_switch import VQSwitchLinear
    codes, cb, sc = random_vq(np.random.default_rng(seed), n_exp * out_d, in_d, k, dim, group)
    codes, sc = codes.reshape(n_exp, out_d, -1), sc.reshape(n_exp, out_d, -1)
    m = VQSwitchLinear(mx.array(codes), mx.array(cb), mx.array(sc), group_size=group)
    return m, codes, cb, sc


# ------------------------------------------------------- distill, MoE
MOE_EXPERTS = 4


def tiny_moe_lm(seed: int = 0, layers: int = 3):
    """A small mlx-lm qwen3_moe (4 experts, top-2, every layer sparse) that
    trains on the CPU in seconds."""
    from mlx_lm.models import qwen3_moe
    mx.random.seed(seed)
    model = qwen3_moe.Model(qwen3_moe.ModelArgs(
        model_type="qwen3_moe", hidden_size=64, num_hidden_layers=layers,
        intermediate_size=128, num_attention_heads=4, num_experts=MOE_EXPERTS,
        num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
        moe_intermediate_size=64, rms_norm_eps=1e-5, vocab_size=DISTILL_VOCAB,
        num_key_value_heads=4, head_dim=16, rope_theta=10000.0, tie_word_embeddings=False,
        max_position_embeddings=512, norm_topk_prob=True))
    mx.eval(model.parameters())
    return model


def tiny_vq_moe_student(teacher, k: int = 16, dim: int = 2, group: int = 32,
                        pack_bits: int = 0):
    """A copy of the MoE `teacher` whose expert stacks are VQSwitchLinear fits
    of its weights (`vq_switch_stacks`) -> (student, its config's vq_modules
    entries)."""
    student = tiny_moe_lm(layers=len(teacher.model.layers))
    student.update(teacher.parameters())
    return student, vq_switch_stacks(student, k, dim, group, pack_bits)


def vq_switch_stacks(model, k: int = 16, dim: int = 2, group: int = 32,
                     pack_bits: int = 0) -> dict:
    """Replace, in place, every decoder layer's routed expert stacks
    (`mlp.switch_mlp.<proj>`) by VQSwitchLinear fits of their weights (one
    shared codebook per stack, fit_dense_vq.fit_tensor over the experts'
    rows; codes packed at `pack_bits` when given) -> the config's
    vq_modules entries, keyed by parameter path."""
    from vqlab.fit.fit_dense_vq import fit_tensor
    from vqlab.fit.vq_train import decoder_path, decoder_stack
    from vqlab.runtime import vq_pack
    from vqlab.runtime.vq_switch import VQSwitchLinear
    prefix = decoder_path(model)
    entries = {}
    for li, layer in enumerate(decoder_stack(model).layers):
        for proj in PROJS:
            w = getattr(layer.mlp.switch_mlp, proj).weight
            e, out_d, in_d = w.shape
            codes, cb, scales, _ = fit_tensor(w.reshape(e * out_d, in_d), k, dim, group,
                                              iters=4, init_cap=4096)
            codes = codes.reshape(e, out_d, -1)
            stored = mx.array(vq_pack.pack(np.array(codes), pack_bits)) if pack_bits else codes
            setattr(layer.mlp.switch_mlp, proj, VQSwitchLinear(
                stored, cb, scales.reshape(e, out_d, -1), group_size=group,
                pack_bits=pack_bits, in_features=in_d if pack_bits else None))
            entries[f"{prefix}.layers.{li}.mlp.switch_mlp.{proj}"] = {
                "experts": e, "out": out_d, "in": in_d, "k": k, "dim": dim, "group": group,
                "pack_bits": pack_bits}
    mx.eval(model.parameters())
    return entries


def tiny_hybrid_moe_lm(seed: int = 0, layers: int = 2, materialize: bool = True,
                       hidden: int = 32, moe_inter: int = 12):
    """A tiny mlx-lm qwen3_5_moe (the 35B's shape: linear-attention and
    full-attention layers alternating, every second one full, 6 routed
    experts top-2 and a gated shared expert, a VLM-style `language_model.`
    prefix) that runs on the CPU. materialize=False leaves its random init
    lazy: a skeleton for load_weights to fill, which allocates nothing.
    hidden / moe_inter: the expert stacks' widths (the default 32 x 12 runs
    on the CPU only; 128 x 128 is a geometry the Metal kernels serve)."""
    from mlx_lm.models import qwen3_5_moe
    mx.random.seed(seed)
    model = qwen3_5_moe.Model(qwen3_5_moe.ModelArgs.from_dict(
        hybrid_moe_config(layers, hidden, moe_inter)))
    if materialize:
        mx.eval(model.parameters())
    return model


def hybrid_moe_config(layers: int = 2, hidden: int = 32, moe_inter: int = 12) -> dict:
    """tiny_hybrid_moe_lm's config.json body (model_type + text_config)."""
    text = {"model_type": "qwen3_5_moe_text", "hidden_size": hidden, "num_hidden_layers": layers,
            "layer_types": ["linear_attention", "full_attention"] * (layers // 2)
            + ["linear_attention"] * (layers % 2),
            "full_attention_interval": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16, "linear_num_key_heads": 2,
            "linear_num_value_heads": 4, "linear_key_head_dim": 8,
            "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4,
            "intermediate_size": 24, "vocab_size": DISTILL_VOCAB, "rms_norm_eps": 1e-6,
            "hidden_act": "silu", "max_position_embeddings": 512, "attn_output_gate": True,
            "num_experts": 6, "num_experts_per_tok": 2, "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": 10, "tie_word_embeddings": False,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0,
                                "partial_rotary_factor": 0.5}}
    return {"model_type": "qwen3_5_moe", "text_config": text}


def tiny_vq_hybrid_moe(layers: int = 2, k: int = 16, dim: int = 2,
                       materialize: bool = True, seed: int = 0, group: int = 0,
                       hidden: int = 32, moe_inter: int = 12):
    """tiny_hybrid_moe_lm (`seed`) with every expert stack a random
    VQSwitchLinear (tiny_vq_switch; `group`, default min(32, IN), the down
    projections being 12 wide), in eval mode as a loaded model is ->
    (model, vq_modules entries). materialize=False: nothing evaluated, the
    skeleton for a lazy load_weights."""
    model = tiny_hybrid_moe_lm(seed, layers, materialize=materialize, hidden=hidden,
                               moe_inter=moe_inter)
    entries = {}
    for li, layer in enumerate(model.language_model.model.layers):
        sw = layer.mlp.switch_mlp
        for pi, proj in enumerate(PROJS):
            e, out_d, in_d = getattr(sw, proj).weight.shape
            g = group or min(32, in_d)
            setattr(sw, proj, tiny_vq_switch(seed=100 * seed + 10 * li + pi, n_exp=e,
                                             out_d=out_d, in_d=in_d, k=k, dim=dim,
                                             group=g)[0])
            entries[f"language_model.model.layers.{li}.mlp.switch_mlp.{proj}"] = {
                "experts": e, "out": out_d, "in": in_d, "k": k, "dim": dim,
                "group": g}
    model.eval()
    if materialize:
        mx.eval(model.parameters())
    return model, entries


SZ_AFFINE = {"group_size": 32, "bits": 4, "mode": "affine"}


def tiny_dead_row_moe(seed: int = 0, layers: int = 2, dead_frac: float = 0.4,
                      k: int = 16, dim: int = 4, group: int = 4,
                      hidden: int = 32, moe_inter: int = 12):
    """`tiny_vq_hybrid_moe` as a VQ base with dead expert rows, the plain
    form `sz-pack` packs: its linears of input width 32 affine 4-bit
    (`SZ_AFFINE`), every routed expert stack's dead output rows (a share
    `dead_frac`, expert 0 dead whole) code 0 and scale +0 -> (model, its
    config's vq_modules entries)."""
    from mlx import nn
    model, entries = tiny_vq_hybrid_moe(layers, k, dim, seed=seed, group=group,
                                        hidden=hidden, moe_inter=moe_inter)
    nn.quantize(model, SZ_AFFINE["group_size"], SZ_AFFINE["bits"],
                class_predicate=lambda _p, m: isinstance(m, nn.Linear)
                and m.weight.shape[-1] % SZ_AFFINE["group_size"] == 0)
    rng = np.random.default_rng(seed + 1)
    modules = dict(model.named_modules())
    for name in sorted(entries):
        m = modules[name]
        live = rng.random(tuple(m.vq_scales.shape[:2])) >= dead_frac
        live[0] = False
        keep = mx.array(live)[..., None]
        m.codes = mx.where(keep, m.codes, mx.zeros((1,), m.codes.dtype))
        m.vq_scales = mx.where(keep, m.vq_scales, mx.zeros((1,), m.vq_scales.dtype))
    mx.eval(model.parameters())
    return model, entries


def save_tiny_skipzero_artifact(model, entries: dict, d: pathlib.Path) -> pathlib.Path:
    """A `tiny_dead_row_moe` model as a skip-zero artifact at `d`: written
    plain beside it (`<d>.plain`), then packed by `sz-pack` itself."""
    from vqlab.skipzero import sz_pack
    plain = save_tiny_moe_artifact(model, entries, d.with_name(f"{d.name}.plain"),
                                   {"model_type": "qwen3_5_moe", "quantization": SZ_AFFINE})
    (plain / "model.py").write_text("")
    if sz_pack.main([str(plain), "--out", str(d), "--allow-any-out"]) != 0:
        raise RuntimeError(f"sz-pack failed on {plain}")
    return d


def load_tiny_skipzero(d: pathlib.Path, seed: int = 0, layers: int = 2):
    """The skip-zero artifact at `d` (`save_tiny_skipzero_artifact`) as the
    runtime serves it: each packed expert stack a row-table VQSwitchLinear
    built from `vq_switch.skipzero_weights` of the shard (the runtime's own
    load-time conversion), the rest loaded as stored."""
    from vqlab.runtime.vq_switch import VQSwitchLinear, skipzero_weights
    cfg = read_json(d / "config.json")
    sz = cfg["vq_skipzero"]["modules"]
    model, _ = tiny_dead_row_moe(seed, layers)
    weights = skipzero_weights(
        {k: v for f in sorted(d.glob("*.safetensors")) for k, v in mx.load(str(f)).items()},
        sz)
    modules = dict(model.named_modules())
    for name in sz:
        parent, attr = name.rsplit(".", 1)
        setattr(modules[parent], attr, VQSwitchLinear(
            weights[f"{name}.codes"], weights[f"{name}.codebook"],
            weights[f"{name}.vq_scales"], group_size=cfg["vq_modules"][name]["group"],
            row_table=weights[f"{name}.row_table"]))
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    return model


def save_tiny_moe_artifact(model, entries: dict, d: pathlib.Path,
                           config: dict | None = None) -> pathlib.Path:
    """`model`'s parameters as a one-shard indexed MoE artifact whose config
    lists its VQ expert stacks (`entries`), `config`'s keys over the defaults."""
    from mlx.utils import tree_flatten

    from vqlab.core.artifacts.artifact import write_index
    d.mkdir(parents=True)
    tensors = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(d / "model.safetensors"), tensors)
    write_index(d, dict.fromkeys(tensors, "model.safetensors"))
    write_json(d / "config.json", {"model_type": "qwen3_moe", "vocab_size": DISTILL_VOCAB,
                                   "vq_modules": entries, **(config or {})})
    (d / "tokenizer.json").write_text("{}")
    return d


# the tiny staged base's widths (hidden, MoE intermediate): a geometry the
# Metal kernels serve
STAGED_HIDDEN = STAGED_MOE_INTER = 128


def tiny_staged_artifact(root: pathlib.Path, layers: int = 2, stages: int = 2,
                         skipzero: bool = False, k: int = 16, dim: int = 4,
                         width: int = STAGED_HIDDEN) -> pathlib.Path:
    """A bundled tiny qwen3_5_moe VQ base (d`dim`-K`k`, default d4-K16;
    `skipzero`: its dead rows as a row table) with `stages` refinement
    stages on every expert stack (the stage geometry refine_write picks for
    it: d8-K256 on a d8 base), fitted by `fit refine write` against a
    differently seeded teacher of its shape -> the staged artifact dir
    (root/"staged"). `width` is the hidden and MoE widths: a d8 base wants
    256, whose in/8 subvectors fill whole 32-code pack blocks (the training
    graph's unpack reads whole blocks only). CPU only; written under `root`
    wherever it is (the write's storage check is its command line's, not
    this fixture's)."""
    from mlx.utils import tree_flatten

    from vqlab.bundle import add_model_file
    from vqlab.fit import refine_write
    widths = {"hidden": width, "moe_inter": width}
    model, entries = tiny_dead_row_moe(layers=layers, k=k, dim=dim, group=64, **widths)
    cfg = {**hybrid_moe_config(layers, **widths), "quantization": SZ_AFFINE}
    if skipzero:
        base = save_tiny_skipzero_artifact(model, entries, root / "base")
        write_json(base / "config.json", {**read_json(base / "config.json"), **cfg})
    else:
        base = save_tiny_moe_artifact(model, entries, root / "base", cfg)
    if add_model_file.main(["--artifact", str(base), "--k", str(k), "--dim", str(dim),
                            "--group", "64"]):
        raise RuntimeError("bundling the tiny staged base failed")
    teacher = root / "teacher"
    teacher.mkdir()
    t = tiny_hybrid_moe_lm(seed=3, layers=layers, **widths)
    mx.save_safetensors(str(teacher / "model.safetensors"), dict(tree_flatten(t.parameters())))
    write_json(teacher / "config.json", hybrid_moe_config(layers, **widths))
    out = root / "staged"
    if refine_write.write(refine_write.parse_args(
            ["--artifact", str(base), "--target", str(teacher), "--out", str(out),
             "--layers", f"0-{layers - 1}", "--stages", str(stages), "--expert-chunk", "2"])):
        raise RuntimeError("fit refine write on the tiny staged base failed")
    return out


def load_bundled(d: pathlib.Path) -> Any:
    """An artifact dir's model through its own bundled model.py (mlx-lm's
    load_model, lazily; no tokenizer)."""
    from mlx_lm import utils

    from vqlab.family.model_loader import trust_remote_code_kwargs
    kw: dict[str, Any] = trust_remote_code_kwargs(utils.load_model)
    return utils.load_model(d, lazy=True, **kw)[0]
