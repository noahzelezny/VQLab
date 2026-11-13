"""core/artifacts/artifact.py: the teacher files a build copies verbatim, the
single-file index, stored tensor bytes, and the replace-some-tensors writer
(write_with_tensors, write_rewritten), placing a shard (place), and how a
linear is stored (linear)."""
from vqlab.core.artifacts.artifact import (
    Artifact,
    copy_config_files,
    copy_tokenizer_files,
)
from vqlab.util.fs import write_json


def test_teacher_tokenizer_files_are_copied_verbatim(tmp_path):
    """A re-serialized tokenizer.json is not the teacher's: transformers 5
    flipped the Qwen3.5 ByteLevel pre_tokenizer/decoder flags on save, and
    check-release failed the artifact against its own teacher."""
    src, dst = tmp_path / "teacher", tmp_path / "out"
    src.mkdir(), dst.mkdir()
    teacher = b'{"pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false}}'
    (src / "tokenizer.json").write_bytes(teacher)
    (src / "merges.txt").write_bytes(b"a b\n")
    (src / "config.json").write_text("{}")                   # not a tokenizer file
    resaved = b'{"pre_tokenizer": {"add_prefix_space": true}}'
    (dst / "tokenizer.json").write_bytes(resaved)
    (dst / "tokenizer_config.json").write_text("{}")        # teacher has none: kept
    assert copy_tokenizer_files(src, dst) == ["tokenizer.json", "merges.txt"]
    assert (dst / "tokenizer.json").read_bytes() == teacher
    assert (dst / "tokenizer_config.json").read_text() == "{}"
    assert not (dst / "config.json").exists()


def test_linear_reads_vq_affine_and_plain_linears(tmp_path):
    """(experts, out, in) from a VQ entry, an affine module's scales x its
    group size (its own quantization entry over the top level), a plain
    weight; None for what is no linear."""
    import json

    import mlx.core as mx

    from vqlab.core.artifacts.artifact import Artifact
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {
        "a.q.weight": mx.zeros((8, 4), mx.uint32), "a.q.scales": mx.zeros((8, 2)),
        "a.e.weight": mx.zeros((3, 8, 4), mx.uint32), "a.e.scales": mx.zeros((3, 8, 4)),
        "a.p.weight": mx.zeros((5, 7)), "a.n.weight": mx.zeros((7,)),
        "a.v.codes": mx.zeros((8, 4), mx.uint8)})
    (tmp_path / "config.json").write_text(json.dumps({
        "quantization": {"group_size": 64, "bits": 4, "a.e": {"group_size": 32, "bits": 4}},
        "vq_modules": {"a.v": {"out": 8, "in": 16, "dim": 4}}}))
    art = Artifact.open(tmp_path)
    assert art.linear("a.q") == ("affine", (0, 8, 128), ["a.q.scales", "a.q.weight"])
    assert art.linear("a.e")[:2] == ("affine", (3, 8, 128))
    assert art.linear("a.p") == ("plain", (0, 5, 7), ["a.p.weight"])
    assert art.linear("a.v") == ("vq", (0, 8, 16), ["a.v.codes"])
    assert art.linear("a.n") is None


def test_teacher_processor_config_is_copied(tmp_path):
    # GLM's struct base once dropped it; a vision build cannot serve images without it
    src, dst = tmp_path / "t", tmp_path / "o"
    src.mkdir()
    dst.mkdir()
    (src / "processor_config.json").write_text("{}")
    (src / "generation_config.json").write_text("{}")
    got = copy_config_files(src, dst)
    assert got == ["generation_config.json", "processor_config.json"]
    assert (dst / "processor_config.json").read_text() == "{}"


def test_a_graft_keeps_processor_configs_the_build_already_has(tmp_path):
    src, dst = tmp_path / "t", tmp_path / "o"
    src.mkdir()
    dst.mkdir()
    (src / "preprocessor_config.json").write_text("teacher")
    (src / "video_preprocessor_config.json").write_text("teacher")
    (dst / "preprocessor_config.json").write_text("staged")
    names = ("preprocessor_config.json", "video_preprocessor_config.json")
    assert copy_config_files(src, dst, names, overwrite=False) == [names[1]]
    assert (dst / "preprocessor_config.json").read_text() == "staged"


def test_a_single_file_checkpoint_is_indexed_from_its_header(tmp_path):
    # 2026-10-18: Qwen3-Embedding-0.6B ships one model.safetensors and no
    # index file; fit-dense died reading the index that small models lack
    import json
    import struct

    from vqlab.core.artifacts.artifact import Artifact
    hdr = json.dumps({"__metadata__": {"format": "pt"},
                      "a.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]},
                      "b.weight": {"dtype": "F16", "shape": [1], "data_offsets": [2, 4]}}).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 4)
    assert Artifact(tmp_path).index == {"a.weight": "model.safetensors",
                                        "b.weight": "model.safetensors"}


def test_stored_bytes_reads_each_tensor_as_the_shards_store_it(tmp_path):
    import json

    import mlx.core as mx
    import pytest

    from vqlab.core.artifacts.artifact import INDEX, Artifact
    mx.save_safetensors(str(tmp_path / "a.safetensors"),
                        {"x.codes": mx.zeros((4, 8), mx.uint8),
                         "x.packed": mx.zeros((3,), mx.uint32)})
    mx.save_safetensors(str(tmp_path / "b.safetensors"), {"y.codes": mx.zeros((5,), mx.uint16)})
    (tmp_path / INDEX).write_text(json.dumps({"weight_map": {
        "x.codes": "a.safetensors", "x.packed": "a.safetensors", "y.codes": "b.safetensors"}}))
    art = Artifact(tmp_path)
    assert art.stored_bytes(["x.codes", "x.packed", "y.codes"]) == 32 + 12 + 10
    assert art.stored_bytes([]) == 0
    with pytest.raises(KeyError):
        art.stored_bytes(["z"])


def test_write_with_tensors_rewrites_only_the_touched_shard(tmp_path):
    import json
    import os

    import mlx.core as mx
    import pytest

    from vqlab.core.artifacts.artifact import (
        INDEX,
        RECORDS,
        Artifact,
        write_with_tensors,
    )
    src = tmp_path / "base"
    (src / "sub").mkdir(parents=True)
    mx.save_safetensors(str(src / "a.safetensors"), {"x.codebook": mx.zeros((4, 2), mx.float16)})
    mx.save_safetensors(str(src / "b.safetensors"), {"y.weight": mx.ones((3,))})
    mx.save_safetensors(str(src / "mtp-head.safetensors"), {"h": mx.ones((1,))})  # unindexed
    (src / INDEX).write_text(json.dumps({"weight_map": {"x.codebook": "a.safetensors",
                                                        "y.weight": "b.safetensors"}}))
    (src / "config.json").write_text("{}")
    (src / RECORDS[0]).write_text("{}")
    (src / "sub" / "processor.json").write_text("{}")
    want = mx.full((4, 2), 2.0, mx.float16)
    new = {"x.codebook": want}
    out = tmp_path / "out"
    assert write_with_tensors(Artifact(src), out, new) == {"a.safetensors"}
    assert new == {}                         # consumed shard by shard
    assert mx.array_equal(mx.load(str(out / "a.safetensors"))["x.codebook"], want)
    assert not (out / "a.safetensors").is_symlink()
    assert os.path.realpath(out / "b.safetensors") == os.path.realpath(src / "b.safetensors")
    assert (out / "mtp-head.safetensors").is_symlink()
    assert (out / "sub" / "processor.json").exists() and (out / "config.json").exists()
    assert not (out / RECORDS[0]).exists()
    with pytest.raises(ValueError, match="would replace"):
        write_with_tensors(Artifact(src), tmp_path / "o2", {"x.codebook": mx.zeros((4, 2))})
    assert not (tmp_path / "o2").exists()                  # a refused write leaves nothing
    with pytest.raises(ValueError, match="not in"):
        write_with_tensors(Artifact(src), tmp_path / "o3", {"z": mx.zeros((1,))})



def test_text_layer_bytes_counts_text_tensors_per_layer(tmp_path):
    import numpy as np
    from safetensors.numpy import save_file

    from vqlab.core.artifacts.artifact import text_layer_bytes
    (tmp_path / "config.json").write_text("{}")
    save_file({"model.embed_tokens.weight": np.zeros(10, np.float32),
               "model.layers.0.mlp.weight": np.zeros(4, np.float32),
               "model.layers.1.mlp.weight": np.zeros(8, np.float32),
               "vision_tower.blocks.0.weight": np.zeros(100, np.float32)},
              str(tmp_path / "model.safetensors"))
    assert text_layer_bytes(tmp_path) == {-1: 40, 0: 16, 1: 32}


def test_text_config_is_a_vlms_text_block_else_the_config():
    from vqlab.core.artifacts.artifact import text_config
    assert text_config({"text_config": {"hidden_size": 8}, "vision_config": {}}) == \
        {"hidden_size": 8}
    flat = {"hidden_size": 8, "num_hidden_layers": 2}
    assert text_config(flat) is flat
    assert text_config({"text_config": None, "hidden_size": 8})["hidden_size"] == 8


def test_place_never_writes_over_an_existing_name(tmp_path):
    """A hard link falls back to a copy across volumes, and a copy onto an
    existing symlink would write through it into another artifact."""
    import pytest

    from vqlab.core.artifacts.artifact import place
    src, base = tmp_path / "part", tmp_path / "base_sidecar"
    src.write_bytes(b"new")
    base.write_bytes(b"base")
    dst = tmp_path / "dst"
    dst.symlink_to(base)
    for kw in ({"hard": True}, {"copy": True}, {}):
        with pytest.raises(FileExistsError):
            place(str(src), dst, **kw)
    assert base.read_bytes() == b"base"
    place(str(src), tmp_path / "fresh", hard=True)
    assert src.samefile(tmp_path / "fresh")


def test_write_rewritten_drops_the_named_files(tmp_path):
    import mlx.core as mx

    from vqlab.core.artifacts.artifact import Artifact, write_rewritten
    src = tmp_path / "src"
    src.mkdir()
    for f in ("model-a.safetensors", "model-b.safetensors"):
        mx.save_safetensors(str(src / f), {f[:7]: mx.zeros((2,))})
    (src / "config.json").write_text("{}")
    write_rewritten(Artifact(src), tmp_path / "out", set(), lambda t: t,
                    drop=frozenset({"model-b.safetensors"}))
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "config.json", "model-a.safetensors"]


def test_vq_entries_merges_dense_and_switch_entries(tmp_path):
    dense, switch = {"experts": 1, "out": 4, "in": 8}, {"experts": 2, "out": 4, "in": 8}
    write_json(tmp_path / "config.json", {"vq_linear": {"a.q_proj": dense, "group_size": 64},
                                         "vq_modules": {"a.switch_mlp.up_proj": switch}})
    assert Artifact(tmp_path).vq_entries == {"a.q_proj": dense, "a.switch_mlp.up_proj": switch}
