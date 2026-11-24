"""mtp/dspark_sidecar (and the mtp-dspark-init CLI that drives it): the DSpark
sidecar layout, init writer and metadata for a
qwen3_5_moe trunk -- key names, shapes, dtypes, metadata, seeded bytes."""
from __future__ import annotations

import json

import numpy as np
import pytest

from vqlab.core.artifacts.artifact import read_header, write_safetensors_bytes
from vqlab.mtp import dspark_sidecar as M

D, H, KV, HD, V, LAYERS, R, INTER = 16, 2, 1, 8, 64, 4, 4, 32


def _trunk(tmp_path, gate=True):
    """A config.json plus one shard holding layer 3's (full-attention) q/k/v/o."""
    q_out = H * HD * (2 if gate else 1)
    cfg = {"model_type": "qwen3_5_moe", "text_config": {
        "model_type": "qwen3_5_moe_text", "hidden_size": D, "num_attention_heads": H,
        "num_key_value_heads": KV, "head_dim": HD, "vocab_size": V,
        "num_hidden_layers": LAYERS, "attn_output_gate": gate, "initializer_range": 0.02,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"]}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    p = "language_model.model.layers.3.self_attn."
    shapes = {"q_proj": [q_out, D], "k_proj": [KV * HD, D], "v_proj": [KV * HD, D],
              "o_proj": [D, H * HD]}
    write_safetensors_bytes(tmp_path / "model.safetensors", {
        f"{p}{k}.weight": ("BF16", s, bytes(2 * s[0] * s[1])) for k, s in shapes.items()})
    return tmp_path


def _build(tmp_path, out_name, seed=1234):
    out = tmp_path / out_name
    meta = M.build(tmp_path, out, seed=seed, targets=(0, 1, 2, 3), rank=R,
                   noise_id=V - 1, intermediate=INTER)
    return out, meta


def test_keys_shapes_dtypes(tmp_path):
    out, _ = _build(_trunk(tmp_path), "d.safetensors")
    h = read_header(out)
    stage = {"input_layernorm.weight": [D], "post_attention_layernorm.weight": [D],
             "self_attn.q_norm.weight": [HD], "self_attn.k_norm.weight": [HD],
             "self_attn.q_proj.weight": [2 * H * HD, D], "self_attn.k_proj.weight": [KV * HD, D],
             "self_attn.v_proj.weight": [KV * HD, D], "self_attn.o_proj.weight": [D, H * HD],
             "mlp.gate_proj.weight": [INTER, D], "mlp.up_proj.weight": [INTER, D],
             "mlp.down_proj.weight": [D, INTER]}
    want = {f"mtp.{s}.{k}": v for s in (0, 1) for k, v in stage.items()}
    want |= {"mtp.0.main_proj.weight": [D, 4 * D], "mtp.0.main_norm.weight": [D],
             "mtp.1.norm.weight": [D], "mtp.1.markov_head.markov_w1.weight": [V, R],
             "mtp.1.markov_head.markov_w2.weight": [V, R],
             "mtp.1.confidence_head.proj.weight": [1, D + R]}
    assert {k: v["shape"] for k, v in h.items()} == want
    for k, v in h.items():
        assert v["dtype"] == ("F32" if "norm.weight" in k else "BF16"), k


def test_norms_are_identity_gains(tmp_path):
    out, _ = _build(_trunk(tmp_path), "d.safetensors")
    h, base = read_header(out, with_base=True)
    a, b = h["mtp.0.main_norm.weight"]["data_offsets"]
    raw = out.read_bytes()[base + a:base + b]
    assert np.all(np.frombuffer(raw, "<f4") == 1.0)


def test_metadata(tmp_path):
    out, meta = _build(_trunk(tmp_path), "d.safetensors")
    stored = read_header(out, metadata=True)["__metadata__"]
    assert stored == meta
    assert json.loads(stored["dspark_target_layer_ids"]) == [0, 1, 2, 3]
    assert stored["dspark_markov_rank"] == str(R)
    assert stored["dspark_noise_token_id"] == str(V - 1)
    assert stored["dspark_block_size"] == str(M.DEFAULT_BLOCK_SIZE)
    assert stored["seed"] == "1234"


def test_seed_fixes_every_byte(tmp_path):
    trunk = _trunk(tmp_path)
    a, _ = _build(trunk, "a.safetensors")
    b, _ = _build(trunk, "b.safetensors")
    c, _ = _build(trunk, "c.safetensors", seed=7)
    assert a.read_bytes() == b.read_bytes()
    assert a.read_bytes() != c.read_bytes()


def test_refuses_a_trunk_whose_attention_does_not_match(tmp_path):
    trunk = _trunk(tmp_path, gate=False)
    cfg = json.loads((trunk / "config.json").read_text())
    cfg["text_config"]["attn_output_gate"] = True        # config claims a gate the bytes lack
    (trunk / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="q_proj"):
        _build(trunk, "d.safetensors")


def test_refuses_target_layer_past_the_trunk(tmp_path):
    with pytest.raises(SystemExit, match="target-layers"):
        M.build(_trunk(tmp_path), tmp_path / "d.safetensors", targets=(LAYERS,))


def test_bf16_rounds_to_nearest():
    assert M.to_bf16_bytes(np.array([1.0, -2.0], np.float32)) == bytes.fromhex("803f00c0")


def test_window_is_metadata(tmp_path):
    trunk = _trunk(tmp_path)
    meta = M.build(trunk, tmp_path / "w.safetensors", targets=(0, 3), rank=R, noise_id=V - 1,
                   intermediate=INTER, window=4096)
    assert meta["dspark_window"] == "4096"
    assert read_header(tmp_path / "w.safetensors")["mtp.0.main_proj.weight"]["shape"] == [D, 2 * D]
    with pytest.raises(SystemExit, match="--window"):
        M.build(trunk, tmp_path / "x.safetensors", targets=(0,), rank=R, noise_id=V - 1,
                window=4)


def test_stages_and_target_norm_are_settings(tmp_path):
    trunk = _trunk(tmp_path)
    base, meta0 = _build(trunk, "base.safetensors")
    meta = M.build(trunk, tmp_path / "s.safetensors", targets=(0, 1, 2, 3), rank=R,
                   noise_id=V - 1, intermediate=INTER, stages=3, target_norm=True)
    h0, h = read_header(base), read_header(tmp_path / "s.safetensors")
    assert (meta["dspark_num_stages"], meta["dspark_target_norm"]) == ("3", "true")
    assert "dspark_target_norm" not in meta0
    gains = {f"mtp.0.target_norms.{i}.weight" for i in range(4)}
    assert all(h[k]["shape"] == [D] and h[k]["dtype"] == "F32" for k in gains)
    moved = {k.replace("mtp.1.", "mtp.2.") for k in h0
             if k.startswith("mtp.1.") and "self_attn" not in k and "mlp" not in k
             and "layernorm" not in k}
    assert moved <= set(h) and "mtp.1.norm.weight" not in h and "mtp.1.main_proj.weight" not in h
    plain = {k.replace("mtp.0.", "mtp.1.") for k in h0
             if k.startswith("mtp.0.") and "main_" not in k}
    assert {k for k in h if k.startswith("mtp.1.")} == plain       # a middle stage: no extras
    with pytest.raises(SystemExit, match="--stages"):
        M.build(trunk, tmp_path / "z.safetensors", targets=(0,), rank=R, noise_id=V - 1,
                stages=0)
