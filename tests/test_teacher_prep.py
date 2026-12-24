"""teacher-prep (CPU): the E8M0 relabel is header-only and idempotent, the
HF-cache guard refuses symlinked blobs, and sanitize-stream's key filter keeps
model parameters plus quantization siblings while dropping unknown tensors."""
import json
import struct

import numpy as np
import pytest

from vqlab.build import teacher_prep as TP
from vqlab.build import sanitize_stream as SS


def _st(path, tensors):
    hdr, off, blob = {}, 0, b""
    for k, (dt, arr) in tensors.items():
        b = arr.tobytes()
        hdr[k] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        off += len(b); blob += b
    h = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + blob)


def test_relabel_header_only_and_idempotent(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    p = tmp_path / "a.safetensors"
    _st(p, {"w": ("I8", np.arange(8, dtype=np.int8)),
            "s": ("F8_E8M0", np.full(4, 127, np.uint8))})
    before = p.read_bytes()
    assert TP.relabel_e8m0(tmp_path) == 1
    after = p.read_bytes()
    assert len(after) == len(before)
    n = struct.unpack("<Q", after[:8])[0]
    assert after[8 + n:] == before[8 + n:]                 # tensor bytes untouched
    assert json.loads(after[8:8 + n])["s"]["dtype"] == "U8"
    assert TP.relabel_e8m0(tmp_path) == 0                  # idempotent


def test_guard_refuses_cache_symlinks(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    blob = tmp_path / "blob"; blob.write_bytes(b"x")
    (tmp_path / "m.safetensors").symlink_to(blob)
    with pytest.raises(SystemExit):
        TP.guard_source(tmp_path)


def test_key_filter():
    keys = {"layers.0.ffn.gate.weight", "layers.0.ffn.switch_mlp.gate_proj.weight", "embed.weight"}
    mods = {k.rsplit(".", 1)[0] for k in keys}
    assert SS._wanted("layers.0.ffn.gate.weight", keys, mods)
    assert SS._wanted("layers.0.ffn.switch_mlp.gate_proj.scales", keys, mods)
    assert not SS._wanted("layers.0.ffn.gate.e_score_correction_bias_vl", keys, mods)
    assert not SS._wanted("image_pad", keys, mods)
    assert not SS._wanted("vision.blocks.0.attn.wo.weight", keys, mods)


def test_a_consolidated_release_becomes_a_linked_teacher(tmp_path, monkeypatch):
    """Mistral 5 ships params.json and consolidated-* shards: teacher-prep
    links the shards under the names loaders glob and writes the config and
    tokenizer Knurlogic reads; nothing is copied or changed in the release."""
    pytest.importorskip("knurlogic.machine.consolidated",
                        reason="this knurlogic does not read consolidated releases")
    from knurlogic.engine.families.mistral5 import tokenizer
    from knurlogic.machine import consolidated

    from vqlab.core.artifacts.artifact import Artifact
    src, out = tmp_path / "release", tmp_path / "teacher"
    src.mkdir()
    f = "consolidated-00001-of-00001.safetensors"
    _st(src / f, {"layers.0.attention.wo.weight": ("U8", np.arange(4, dtype=np.uint8))})
    (src / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layers.0.attention.wo.weight": f}}))
    (src / "params.json").write_text("{}")
    (src / "tekken.json").write_text("tekken")
    before = sorted(p.name for p in src.iterdir())
    with pytest.raises(SystemExit, match="not a model Knurlogic reads"):
        TP.main(["--src", str(src), "--out", str(out)])

    class Tok:
        def save_pretrained(self, d):
            (d / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(consolidated, "to_config",
                        lambda p: {"model_type": "mistral5", "eos_token_id": 2})
    monkeypatch.setattr(tokenizer, "load", lambda path, eos_token_ids: Tok())
    assert TP.main(["--src", str(src), "--out", str(out)]) == 0
    link = out / "model-00001-of-00001.safetensors"
    assert link.is_symlink() and not link.readlink().is_absolute()
    assert link.read_bytes() == (src / f).read_bytes()
    assert Artifact(out).index == {"layers.0.attention.wo.weight": link.name}
    assert {p.name for p in out.iterdir()} >= {"config.json", "tekken.json", "tokenizer.json"}
    assert sorted(p.name for p in src.iterdir()) == before
