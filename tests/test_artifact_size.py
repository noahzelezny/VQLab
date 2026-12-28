"""core/artifacts/artifact_size.py: whole-model text bpw counted at every
weight's ORIGINAL shape (plain, affine, mxfp4, stacked experts, VQ,
skip-zero, PLE tables, vq_embed, refinement stages), tower and MTP
excluded, what it refuses to count, and the name check (with check-release's
warning). Fake artifacts are raw safetensors headers: no MLX, no GPU."""
import json
import struct

import pytest

from vqlab.core.artifacts import artifact_size
from vqlab.core.artifacts.artifact import SZ_LEAVES
from vqlab.core.artifacts.artifact_size import (
    TextBpw,
    name_bpw,
    name_check,
    size_report,
    text_bpw,
)
from vqlab.gate.check_release import name_warning
from vqlab.ship import size as size_cmd

ITEM = {"BF16": 2, "F16": 2, "U8": 1, "U16": 2, "U32": 4, "I32": 4, "I64": 8}
M = "model.layers.0.mlp.switch_mlp.up_proj"


def fake(path, tensors: dict, config: dict | None = None):
    """A single-file artifact: {name: (dtype, shape[, I32 values])}, zero
    bytes unless values are given."""
    path.mkdir(parents=True, exist_ok=True)
    hdr, data = {}, b""
    for k, (dt, shape, *vals) in tensors.items():
        n = ITEM[dt]
        for s in shape:
            n *= s
        hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [len(data), len(data) + n]}
        data += struct.pack(f"<{len(vals[0])}i", *vals[0]) if vals else b"\0" * n
    raw = json.dumps(hdr).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    (path / "config.json").write_text(json.dumps(config or {}))
    return path


def _vq(skipzero: bool = False, sz_shape=(2, 8, 8, 1)) -> tuple[dict, dict]:
    """A switch VQ module, 2 experts x 8 out x 16 in at d2/K4. Skip-zero
    stores only its 8 live rows of 16 (sz_codes [live, nsub]) and the
    original shape in sz_shape."""
    if skipzero:
        tensors = {f"{M}.sz_codes": ("U8", (8, 8)), f"{M}.sz_scales": ("BF16", (8, 1)),
                   f"{M}.sz_rowmask": ("U8", (2, 1)), f"{M}.sz_shape": ("I32", (4,), sz_shape)}
    else:
        tensors = {f"{M}.codes": ("U8", (2, 8, 8)), f"{M}.vq_scales": ("BF16", (2, 8, 1))}
    tensors[f"{M}.codebook"] = ("BF16", (4, 2))
    cfg = {"vq_modules": {M: {"experts": 2, "out": 8, "in": 16, "k": 4, "dim": 2, "group": 16}}}
    if skipzero:
        cfg["vq_skipzero"] = {"format": "vq-skipzero", "version": 1,
                              "modules": {M: {"experts": 2, "out": 8, "live_rows": 8}}}
    return tensors, cfg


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


def test_mxfp4_counts_u8_scales_without_biases(tmp_path):
    a = fake(tmp_path / "m", {"a.q.weight": ("U32", (8, 4)), "a.q.scales": ("U8", (8, 1))},
             {"quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}})
    r = text_bpw(a)
    assert r.text_params == 8 * 32 and r.bpw == pytest.approx(4 + 8 / 32)


def test_vq_counts_the_original_weight_not_the_codes(tmp_path):
    r = text_bpw(fake(tmp_path / "m", *_vq()))
    assert r.text_params == r.vq_params == 2 * 8 * 16
    assert r.text_bytes == r.vq_bytes == 128 + 16 + 32
    assert r.vq_bpw == r.bpw == pytest.approx(8 * 176 / 256)


def test_skipzero_is_not_credited_with_fewer_weights(tmp_path):
    full = text_bpw(fake(tmp_path / "full", *_vq()))
    sz = text_bpw(fake(tmp_path / "sz", *_vq(skipzero=True)))
    assert sz.text_params == full.text_params
    assert sz.text_bytes < full.text_bytes and sz.bpw < full.bpw


def test_by_input_rows_are_the_inputs(tmp_path):
    # 2 experts x 8 out x 16 in stored one row an INPUT: 16 rows of 4 pairs
    tensors, cfg = _vq()
    tensors[f"{M}.codes"], tensors[f"{M}.vq_scales"] = ("U8", (2, 16, 4)), ("BF16", (2, 16, 1))
    cfg["vq_modules"][M]["group"] = 8
    with pytest.raises(ValueError, match="config entry says"):
        text_bpw(fake(tmp_path / "unmarked", tensors, cfg))
    cfg["vq_modules"][M]["by_input"] = True
    assert text_bpw(fake(tmp_path / "marked", tensors, cfg)).text_params == 2 * 8 * 16


def test_a_vq_entry_its_tensors_contradict_is_refused(tmp_path):
    t, cfg = _vq()
    t[f"{M}.vq_scales"] = ("BF16", (2, 6, 1))
    with pytest.raises(ValueError, match="2 x 8 rows"):
        text_bpw(fake(tmp_path / "scales", t, cfg))
    with pytest.raises(ValueError, match="store 2 x 6"):
        text_bpw(fake(tmp_path / "sz", *_vq(skipzero=True, sz_shape=(2, 6, 8, 1))))


def test_flash_next_like_ple_tower_and_mtp(tmp_path):
    """PLE n-gram shards are VQ tables with no vq_modules entry: their codes
    are packed bytes ([rows, 3] for a [rows, 16] table), so counting the
    codes' shape is the Flash-Next miscount. Tower and MTP (the 397B's
    top-level norms too) are not text; an I64 buffer is bytes, no weights."""
    ple = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0"
    vq_t, vq_cfg = _vq()
    a = fake(tmp_path / "m", {
        **vq_t,
        "model.embed_tokens.weight": ("U32", (10, 8)),
        "model.embed_tokens.scales": ("BF16", (10, 1)),
        "model.embed_tokens.biases": ("BF16", (10, 1)),
        f"{ple}.codes": ("U8", (100, 3)), f"{ple}.codebook": ("BF16", (16, 4)),
        f"{ple}.vq_scales": ("BF16", (100, 1)),
        "model.layers.1.ple.ple_embedding.ngram_heads_offsets": ("I64", (4,)),
        "model.visual.blocks.0.w.weight": ("BF16", (64, 64)),
        "mtp.fc.weight": ("BF16", (64, 64)), "norm_e.weight": ("BF16", (64,))},
        {**vq_cfg, "quantization": {"group_size": 32, "bits": 8},
         "vq_ple": {"geometry": {"k": 16, "dim": 4, "group": 16}, "keys": [ple],
                    "shapes": {ple: [100, 16]}}})
    r = text_bpw(a)
    assert r.text_params == 256 + 10 * 32 + 100 * 16
    assert r.vq_params == 256 + 1600
    assert r.text_bytes == 176 + (320 + 40) + (300 + 128 + 200) + 32


def test_vq_embed_table_counts_rows_by_in(tmp_path):
    a = fake(tmp_path / "m", {"e.codes": ("U8", (50, 4)), "e.codebook": ("BF16", (16, 2)),
                              "e.vq_scales": ("BF16", (50, 1))},
             {"vq_embed": {"e": {"rows": 50, "in": 8, "k": 16, "dim": 2, "group": 8}}})
    assert text_bpw(a).vq_params == 400


def test_refinement_stages_add_bytes_not_weights(tmp_path):
    t, cfg = _vq()
    base = text_bpw(fake(tmp_path / "base", t, cfg))
    for s in (0, 1):
        t[f"{M}.stage{s}.codes"] = ("U32", (2, 8, 2))
        t[f"{M}.stage{s}.codebook"] = ("BF16", (16, 2))
    staged_cfg = {**cfg, "vq_stages": {"format": "vq_stages",
                                       "modules": {M: {"stages": 2, "pack_bits": 4}}}}
    r = text_bpw(fake(tmp_path / "staged", t, staged_cfg))
    assert (r.text_params, r.vq_params) == (base.text_params, base.vq_params)
    assert r.vq_bytes == base.vq_bytes + 2 * (128 + 64)
    with pytest.raises(ValueError, match=r"\.stage0\.codebook"):   # no vq_stages explains them
        text_bpw(fake(tmp_path / "unexplained", t, cfg))


def test_a_packed_tensor_nothing_explains_is_refused(tmp_path):
    with pytest.raises(ValueError, match="packed"):
        text_bpw(fake(tmp_path / "m", {"x.weight": ("U32", (4, 4))}))


@pytest.mark.parametrize("dtype", ["U8", "U16"])
def test_vq_tensors_with_no_entry_are_refused_at_any_dtype(tmp_path, dtype):
    with pytest.raises(ValueError, match="VQ"):
        text_bpw(fake(tmp_path / "m", {"t.codes": (dtype, (100, 3)),
                                       "t.codebook": ("BF16", (16, 4))}))


def test_size_prints_the_sizes_when_bpw_cannot_be_counted(tmp_path, capsys):
    a = fake(tmp_path / "m", {"x.codes": ("U8", (4, 4))})
    assert size_cmd.main([str(a)]) == 0
    out = capsys.readouterr().out
    assert "text weights" in out and "full download" in out and "bpw unknown: x.codes" in out
    assert "x.codes" in size_report(a)["bpw_error"]


def test_name_check_and_size_command(tmp_path, capsys):
    a = fake(tmp_path / "Org--M-VQ-16.0bpw", {"w.weight": ("BF16", (4, 4))})
    off = fake(tmp_path / "Org--M-VQ-3.2bpw", {"w.weight": ("BF16", (4, 4))})
    assert name_bpw("Org--Model-VQCD-2.2bpw") == 2.2 and name_bpw("plain") is None
    assert name_bpw("LAB-pin--Qwen3.5-397B-A17B-VQCD-2.2bpw-k16experts") == 2.2
    assert name_check(a) == (16.0, 16.0, "ok")
    assert name_check(off)[2] == "off by +12.80"
    nameless = fake(tmp_path / "nameless", {"w.weight": ("BF16", (2,))})
    assert name_check(nameless)[2] == "no bpw in name"
    assert size_cmd.main([str(a), "--name-check"]) == 0
    assert size_cmd.main([str(off), "--name-check"]) == 1
    capsys.readouterr()
    assert size_cmd.main([str(a), "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    assert s == size_report(a)                      # the dict api.artifact_size returns
    assert (s["whole_model_bpw"], s["vq_bpw"], s["text_params"]) == (16.0, 0.0, 16)
    size_cmd.main([str(a)])
    out = capsys.readouterr().out
    assert "whole-model bpw (text)" in out and "VQ-surface bpw" in out


def test_name_check_reads_the_resolved_name_of_dot(tmp_path, monkeypatch):
    a = fake(tmp_path / "Org--M-VQ-16.0bpw", {"w.weight": ("BF16", (4, 4))})
    monkeypatch.chdir(a)
    assert name_check(".")[2] == "ok"
    assert size_cmd.main([".", "--name-check"]) == 0


@pytest.mark.parametrize("nbytes,state", [(3249, "ok"), (3251, "off by +0.05")])
def test_name_tolerance_is_half_a_step(tmp_path, monkeypatch, nbytes, state):
    monkeypatch.setattr(artifact_size, "text_bpw", lambda p: TextBpw(nbytes, 8000, 0, 0))
    assert name_check(tmp_path / "Org--M-VQ-3.2bpw") == (3.2, pytest.approx(nbytes / 1000),
                                                        state)


def test_check_release_warns_on_an_off_name_and_skips_a_nameless_one(tmp_path):
    off = fake(tmp_path / "Org--M-VQ-3.2bpw", {"w.weight": ("BF16", (4, 4))})
    assert name_warning(off) == "name bpw 3.2 vs whole-model bpw (text) 16.00: off by +12.80"
    ok = fake(tmp_path / "Org--M-VQ-16.0bpw", {"w.weight": ("BF16", (4,))})
    assert name_warning(ok) is None
    assert name_warning(fake(tmp_path / "scratch", {"w.weight": ("BF16", (4,))})) is None



def test_a_vq_module_with_a_tower_sibling_counts_only_its_text_tensors(tmp_path):
    """DeepSeek Vision-Exp: a routing gate's bias_vl is the tower's (by
    suffix) though it sits in a text module."""
    t, cfg = _vq()
    t[f"{M}.bias_vl"] = ("BF16", (8,))
    assert text_bpw(fake(tmp_path / "m", t, cfg)) == text_bpw(fake(tmp_path / "b", *_vq()))


def test_a_vq_table_its_scales_contradict_is_refused(tmp_path):
    with pytest.raises(ValueError, match="1 x 50 rows"):
        text_bpw(fake(tmp_path / "m", {"e.codes": ("U8", (50, 4)),
                                       "e.codebook": ("BF16", (16, 2)),
                                       "e.vq_scales": ("BF16", (40, 1))},
                      {"vq_embed": {"e": {"rows": 50, "in": 8, "k": 16, "dim": 2,
                                          "group": 8}}}))


def test_name_check_normalises_dotdot_and_keeps_a_symlinked_pin_name(tmp_path):
    a = fake(tmp_path / "Org--M-VQ-16.0bpw", {"w.weight": ("BF16", (4, 4))})
    (a / "sub").mkdir()
    assert name_check(a / "sub" / "..")[2] == "ok"
    pin = tmp_path / "PIN--M-VQ-3.2bpw"
    pin.symlink_to(a)
    assert name_check(pin)[:2] == (3.2, 16.0)


def test_name_check_command_reports_bpw_unknown(tmp_path, capsys):
    a = fake(tmp_path / "Org--M-VQ-3.2bpw", {"x.codes": ("U8", (4, 4))})
    assert size_cmd.main([str(a), "--name-check"]) == 1
    assert "bpw unknown: x.codes" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        size_cmd.main([str(a), "--name-check", "--json"])
    nameless = fake(tmp_path / "scratch", {"w.weight": ("BF16", (4,))})
    assert size_cmd.main([str(nameless), "--name-check"]) == 1


def test_the_spliced_skipzero_shim_spells_the_leaves_as_the_home_does():
    from vqlab.skipzero import skipzero_load
    assert skipzero_load.SUFFIXES == SZ_LEAVES
