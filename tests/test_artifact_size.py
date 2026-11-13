"""core/artifacts/artifact_size.py: whole-model text bpw counted at every
weight's ORIGINAL shape (plain, affine, stacked experts, VQ, skip-zero, PLE
tables, vq_embed), tower and MTP excluded, and the name check. Fake
artifacts are raw safetensors headers: no MLX, no GPU."""
import json
import struct

import pytest

from vqlab.core.artifacts.artifact_size import name_bpw, name_check, text_bpw
from vqlab.ship import size as size_cmd

ITEM = {"BF16": 2, "F16": 2, "U8": 1, "U32": 4, "I64": 8}


def fake(path, tensors: dict, config: dict | None = None):
    """A single-file artifact: {name: (dtype, shape)} as zero bytes."""
    path.mkdir(parents=True, exist_ok=True)
    hdr, off = {}, 0
    for k, (dt, shape) in tensors.items():
        n = ITEM[dt]
        for s in shape:
            n *= s
        hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(hdr).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * off)
    (path / "config.json").write_text(json.dumps(config or {}))
    return path


def test_plain_bf16_with_tied_embedding_is_16_bits(tmp_path):
    a = fake(tmp_path / "m", {"model.embed_tokens.weight": ("BF16", (10, 4)),
                              "model.norm.weight": ("BF16", (4,))})
    r = text_bpw(a)
    assert (r.text_params, r.text_bytes, r.bpw, r.vq_params) == (44, 88, 16.0, 0)


def test_affine_counts_scales_times_group_and_stacked_experts(tmp_path):
    # 4-bit, group 32: a [8, 4] uint32 weight holds 8 x 32 weights
    a = fake(tmp_path / "m", {
        "a.q.weight": ("U32", (8, 4)), "a.q.scales": ("BF16", (8, 1)),
        "a.q.biases": ("BF16", (8, 1)),
        "a.e.weight": ("U32", (3, 8, 4)), "a.e.scales": ("BF16", (3, 8, 1)),
        "a.e.biases": ("BF16", (3, 8, 1)),
        "lm_head.weight": ("U32", (10, 4)), "lm_head.scales": ("BF16", (10, 1)),
        "lm_head.biases": ("BF16", (10, 1))},
        {"quantization": {"group_size": 32, "bits": 4}})
    r = text_bpw(a)
    assert r.text_params == 8 * 32 + 3 * 8 * 32 + 10 * 32
    assert r.bpw == pytest.approx(4 + 2 * 16 / 32)      # codes + scale + bias per group


def _vq(out_rows: int, skipzero: bool = False) -> tuple[dict, dict]:
    """A switch VQ module, 2 experts x 8 out x 16 in at d2/K4 (codes stored
    with `out_rows` rows: fewer when skip-zero dropped dead ones)."""
    m = "model.layers.0.mlp.switch_mlp.up_proj"
    tensors = {f"{m}.codes": ("U8", (2, out_rows, 8)), f"{m}.codebook": ("BF16", (4, 2)),
               f"{m}.vq_scales": ("BF16", (2, out_rows, 1))}
    cfg = {"vq_modules": {m: {"experts": 2, "out": 8, "in": 16, "k": 4, "dim": 2, "group": 16}}}
    if skipzero:
        cfg["vq_skipzero"] = {"format": "vq-skipzero", "version": 1,
                              "modules": {m: {"experts": 2, "out": 8, "live_rows": out_rows * 2}}}
    return tensors, cfg


def test_vq_counts_the_original_weight_not_the_codes(tmp_path):
    r = text_bpw(fake(tmp_path / "m", *_vq(8)))
    assert r.text_params == r.vq_params == 2 * 8 * 16
    assert r.text_bytes == r.vq_bytes == 128 + 16 + 32
    assert r.vq_bpw == r.bpw == pytest.approx(8 * 176 / 256)


def test_skipzero_is_not_credited_with_fewer_weights(tmp_path):
    full = text_bpw(fake(tmp_path / "full", *_vq(8)))
    sz = text_bpw(fake(tmp_path / "sz", *_vq(4, skipzero=True)))
    assert sz.text_params == full.text_params
    assert sz.text_bytes < full.text_bytes and sz.bpw < full.bpw


def test_flash_next_like_ple_tower_and_mtp(tmp_path):
    """PLE n-gram shards are VQ tables with no vq_modules entry: their codes
    are packed bytes ([rows, 3] for a [rows, 16] table), so counting the
    codes' shape is the Flash-Next miscount. Tower and MTP are not text."""
    ple = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0"
    vq_t, vq_cfg = _vq(8)
    a = fake(tmp_path / "m", {
        **vq_t,
        "model.embed_tokens.weight": ("U32", (10, 8)),
        "model.embed_tokens.scales": ("BF16", (10, 1)),
        "model.embed_tokens.biases": ("BF16", (10, 1)),
        f"{ple}.codes": ("U8", (100, 3)), f"{ple}.codebook": ("BF16", (16, 4)),
        f"{ple}.vq_scales": ("BF16", (100, 1)),
        "model.layers.1.ple.ple_embedding.ngram_heads_offsets": ("I64", (4,)),
        "model.visual.blocks.0.w.weight": ("BF16", (64, 64)),
        "mtp.fc.weight": ("BF16", (64, 64))},
        {**vq_cfg, "quantization": {"group_size": 32, "bits": 8},
         "vq_ple": {"geometry": {"k": 16, "dim": 4, "group": 16}, "keys": [ple],
                    "shapes": {ple: [100, 16]}}})
    r = text_bpw(a)
    assert r.text_params == 256 + 10 * 32 + 100 * 16 + 4
    assert r.vq_params == 256 + 1600
    assert r.text_bytes == 176 + (320 + 40) + (300 + 128 + 200) + 32


def test_vq_embed_table_counts_rows_by_in(tmp_path):
    a = fake(tmp_path / "m", {"e.codes": ("U8", (50, 4)), "e.codebook": ("BF16", (16, 2)),
                              "e.vq_scales": ("BF16", (50, 1))},
             {"vq_embed": {"e": {"rows": 50, "in": 8, "k": 16, "dim": 2, "group": 8}}})
    assert text_bpw(a).vq_params == 400


def test_a_packed_tensor_nothing_explains_is_refused(tmp_path):
    with pytest.raises(ValueError, match="packed"):
        text_bpw(fake(tmp_path / "m", {"x.weight": ("U32", (4, 4))}))


def test_name_check_and_size_command(tmp_path, capsys):
    a = fake(tmp_path / "Org--M-VQ-16.0bpw", {"w.weight": ("BF16", (4, 4))})
    off = fake(tmp_path / "Org--M-VQ-3.2bpw", {"w.weight": ("BF16", (4, 4))})
    assert name_bpw("Org--Model-VQCD-2.2bpw") == 2.2 and name_bpw("plain") is None
    assert name_check(a) == (16.0, 16.0, "ok")
    assert name_check(off)[2] == "off by +12.80"
    nameless = fake(tmp_path / "nameless", {"w.weight": ("BF16", (2,))})
    assert name_check(nameless)[2] == "no bpw in name"
    assert size_cmd.main([str(a), "--name-check"]) == 0
    assert size_cmd.main([str(off), "--name-check"]) == 1
    capsys.readouterr()
    assert size_cmd.main([str(a), "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    assert (s["whole_model_bpw"], s["vq_bpw"], s["text_params"]) == (16.0, 0.0, 16)
    size_cmd.main([str(a)])
    out = capsys.readouterr().out
    assert "whole-model bpw (text)" in out and "VQ-surface bpw" in out
