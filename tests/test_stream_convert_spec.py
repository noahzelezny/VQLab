"""stream-convert's per-module quantization: defaults unchanged, --group and
default-mode --protect-bits (mixed affine) reach the predicate."""
import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
from vqlab.build.stream_convert import body_spec  # noqa: E402

T = "switch_mlp"
EXP = "model.layers.3.mlp.switch_mlp.gate_proj"
ATT = "model.layers.3.self_attn.q_proj"
SHE = "model.layers.3.mlp.shared_expert.up_proj"


def test_defaults_are_the_old_uniform_g64():
    for p in (EXP, ATT, SHE, "model.embed_tokens", "lm_head"):
        assert body_spec(p, target=T, bits=3) == {"group_size": 64, "bits": 3}
    assert body_spec("model.layers.3.mlp.gate", target=T, bits=3) is False
    assert body_spec("model.ngram_embedding", target=T, bits=3) is True


def test_group_reaches_the_body():
    assert body_spec(ATT, target=T, bits=4, group=128) == {"group_size": 128, "bits": 4}
    assert body_spec(EXP, target=T, bits=4, group=32) == {"group_size": 32, "bits": 4}


def test_protect_in_default_mode_is_mixed_affine():
    kw = dict(target=T, bits=2, group=128, protect_bits=8)
    assert body_spec(EXP, **kw) == {"group_size": 128, "bits": 2}
    for p in (ATT, SHE, "model.embed_tokens", "lm_head"):
        assert body_spec(p, **kw) == {"group_size": 64, "bits": 8}
    assert body_spec("model.layers.3.mlp.gate", **kw) is False


def test_struct_unchanged():
    kw = dict(target=T, bits=4, group=128, protect_bits=8, struct=True)
    assert body_spec(EXP, **kw) == {"group_size": 64, "bits": 2}
    assert body_spec(ATT, **kw) == {"group_size": 64, "bits": 8}


def test_slabbed_quantize_is_exactly_the_whole_stack(monkeypatch):
    """An expert stack quantized a slab of experts at a time (the 397B's 4 GiB
    stacks ran past the Metal watchdog in one kernel) is the same bytes."""
    import mlx.core as mx

    from vqlab.build import stream_convert as sc
    monkeypatch.setattr(sc, "SLAB_BYTES", 3 * 64 * 128 * 2)       # 3 experts per slab
    w = mx.random.normal((8, 64, 128), key=mx.random.key(0)).astype(mx.bfloat16)
    want = mx.quantize(w, group_size=64, bits=2)
    slabs = sc._SlabQuantizer()
    got = slabs.wrap(mx.quantize)(w, group_size=64, bits=2)
    src, parts = slabs.pop(got[1])
    assert src is w and len(parts) == 3
    assert all(slabs.pop(g) is None for g in got)      # one pop releases all three
    for g, x in zip(got, want):
        assert mx.array_equal(g, x).item()
    assert slabs.pop(mx.quantize(w[:1], group_size=64, bits=2)[0]) is None


def test_family_keeps_its_gates_full_precision():
    """qwen3_5 keeps the shared-expert gate bf16 like every published rung;
    a struct base once quantized it to 8-bit and check-release refused the
    draft head beside it."""
    from vqlab.family import keep_fp
    gate = "model.layers.3.mlp.shared_expert_gate"
    kw = {"target": T, "bits": 2, "struct": True, "protect_bits": 8}
    assert body_spec(gate, keep=keep_fp("qwen3_5"), **kw) is False
    assert body_spec(gate, keep=keep_fp("qwen4_exp"), **kw) == {"group_size": 64,
                                                                 "bits": 8}
    assert keep_fp("no-such-family") == ("mlp.gate",)


def test_gemma4_keeps_its_router_projection_full_precision():
    """The 26B's struct base kept router.proj bf16, as the published 6.2bpw
    build ships it (no router entry among its 8-bit per-module entries)."""
    from vqlab.family import keep_fp
    router = "language_model.model.layers.7.router.proj"
    kw = {"target": "switch_glu", "bits": 2, "struct": True, "protect_bits": 8}
    assert body_spec(router, keep=keep_fp("gemma4"), **kw) is False
    assert body_spec("language_model.model.layers.7.self_attn.q_proj",
                     keep=keep_fp("gemma4"), **kw) == {"group_size": 64, "bits": 8}


def test_mistral5_keeps_its_gates_and_carries_its_tower(tmp_path):
    """The router and the small state gates stay bf16; the tower, which the
    runtime's sanitize drops, is copied from the release."""
    import json

    import mlx.core as mx

    from vqlab.build.stream_convert import carried
    from vqlab.family import get
    p = get("mistral5")
    kw = {"target": p.fit["target_substr"], "bits": 2, "struct": True, "protect_bits": 8,
          "keep": p.keep_fp}
    block = "language_model.model.layers.3"
    for m in ("ffn.gate", "attention.w_decay", "attention.w_beta",
              "attention.indexer.weights_proj"):
        assert body_spec(f"{block}.{m}", **kw) is False, m
    for m in ("attention.wo_gate", "attention.qkv", "ffn.shared_experts.w1"):
        assert body_spec(f"{block}.{m}", **kw) == {"group_size": 64, "bits": 8}, m
    f = "model-00001-of-00001.safetensors"
    t = {"vision_encoder.ln_pre.weight": mx.ones((4,)), "patch_merger.merging_layer.weight":
         mx.zeros((2, 2)), "layers.0.attention.wo.weight": mx.ones((2, 2))}
    mx.save_safetensors(str(tmp_path / f), t)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(t, f)}))
    assert set(carried(tmp_path, p.carry)) == set(t) - {"layers.0.attention.wo.weight"}
    assert carried(tmp_path, ()) == {}


def test_mistral5_tower_is_stored_as_the_module_names_it(tmp_path):
    # mlx-vlm skips its renaming for files marked format=mlx, so the maker's
    # names would reach its strict load ("272 parameters not in model")
    import json

    import mlx.core as mx
    from tiny_models import tiny_vendored_factory

    from vqlab.build.stream_convert import carried
    from vqlab.family import get
    tiny_vendored_factory("mistral5")               # the architecture, or a skip
    p, old = get("mistral5"), "vision_encoder.transformer.layers.0."
    wq = mx.arange(8 * 3).reshape(8, 3)             # 2 heads x 4 rows, each rotated in pairs
    f = "model-00001-of-00001.safetensors"
    t = {old + "attention.wq.weight": wq, old + "feed_forward.w3.weight": mx.ones((2, 2)),
         "vision_encoder.patch_conv.weight": mx.zeros((5, 3, 4, 4)),
         "patch_merger.merging_layer.weight": mx.zeros((2, 2))}
    mx.save_safetensors(str(tmp_path / f), t)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(t, f)}))
    got = carried(tmp_path, p.carry, p.carried_as, {"vision_config": {"num_attention_heads": 2}})
    new = "vision_tower.vision_model."
    assert set(got) == {new + "transformer.layers.0.attention.q_proj.weight",
                        new + "transformer.layers.0.feed_forward.up_proj.weight",
                        new + "patch_conv.weight", "patch_merger.merging_layer.weight"}
    assert got[new + "patch_conv.weight"].shape == (5, 4, 4, 3)
    q = got[new + "transformer.layers.0.attention.q_proj.weight"]
    assert q[:, 0].tolist() == [wq[i, 0].item() for i in (0, 2, 1, 3, 4, 6, 5, 7)]


def test_mistral5_fc2_is_stored_whole():
    """whole_fc2 undoes the four-way cut Knurlogic's loader makes on Flash
    (partition_experts: [E, out, in] -> [4E, out, in / 4], part first)."""
    import mlx.core as mx

    from vqlab.family.mistral5 import whole_fc2
    cfg = {"text_config": {"moe": {"num_experts": 3}}}
    w = mx.arange(3 * 5 * 16).reshape(3, 5, 16)
    cut = w.reshape(3, 5, 4, 4).transpose(2, 0, 1, 3).flatten(0, 1)
    name = "language_model.model.layers.3.ffn.experts.fc2.scales"
    assert mx.array_equal(whole_fc2(name, cut, cfg), w).item()
    assert whole_fc2(name, w, cfg) is w
    assert whole_fc2(name.replace("fc2", "fc1"), cut, cfg) is cut


def test_a_struct_base_holds_prequantized_experts_as_scales_alone(tmp_path, monkeypatch):
    """Experts that arrive as mxfp4 keep their names, shapes and config entry
    for the fitter, but not the weights the fit replaces; the trunk is
    quantized and the router is not."""
    import json

    import mlx.core as mx
    from tiny_models import MISTRAL5, tiny_artifact, tiny_vendored_factory

    from vqlab.build import stream_convert as sc
    from vqlab.core.artifacts.artifact import Artifact

    class Tok:
        def save_pretrained(self, d):
            pass
    mx.set_default_device(mx.cpu)
    # four heads: every projection's input a multiple of the 64 group, as released
    monkeypatch.setitem(MISTRAL5, "gdp", {**MISTRAL5["gdp"], "n_qk_heads": 4, "n_v_heads": 4})
    cfg, _, weights = tiny_vendored_factory("mistral5")
    src = tiny_artifact(tmp_path / "src", cfg, weights)
    monkeypatch.setattr(sc, "load_tokenizer", lambda p: Tok())
    monkeypatch.setattr(sc.runtime_load, "require_vendored_arch", lambda: None)
    assert sc.main(["--src", str(src), "--out", str(tmp_path / "out"), "--struct",
                    "--family", "mistral5"]) == 0
    base = Artifact.open(tmp_path / "out")
    fc1 = "language_model.model.layers.3.ffn.experts.fc1"
    assert f"{fc1}.scales" in base.index and f"{fc1}.weight" not in base.index
    q = json.loads((tmp_path / "out" / "config.json").read_text())["quantization"]
    assert q[fc1] == {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    assert q["language_model.model.layers.3.ffn.shared_experts.w1"]["bits"] == 8
    assert "language_model.model.layers.3.ffn.gate" not in q
