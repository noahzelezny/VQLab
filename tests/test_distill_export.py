"""fit/distill_export.py: the materialized export (VQ modules decoded to plain
weights, the vq-offsets probe's only way out) and the LoRA merge (plain,
affine and VQ bases)."""
import mlx.core as mx
import numpy as np
import pytest

from vqlab.core.artifacts.artifact import Artifact, write_index
from vqlab.fit import distill_export
from vqlab.fit.vq_train import DistillError
from vqlab.runtime import vq_pack
from vqlab.selftest import synthetic_model as sm
from vqlab.util.fs import read_json, write_json

E, OUT, IN, K, DIM, G = 3, 4, 64, 16, 2, 32


def _mod(layer: int) -> str:
    return f"model.layers.{layer}.mlp.switch_mlp.up_proj"


def _vq_artifact(d):
    """Two VQ switch modules (layer 1's codes packed at 4 bits), one plain
    tensor sharing layer 0's shard, and an unindexed sidecar."""
    d.mkdir()
    rng = np.random.default_rng(0)
    entries, index = {}, {}
    for layer, pack in ((0, 0), (1, 4)):
        codes, cb, sc = sm.random_vq(rng, E * OUT, IN, K, DIM, G)
        codes = codes.reshape(E, OUT, -1)
        stored = vq_pack.pack(codes, pack) if pack else codes
        m, shard = _mod(layer), f"model-{layer}.safetensors"
        tens = {f"{m}.codes": mx.array(stored), f"{m}.codebook": mx.array(cb),
                f"{m}.vq_scales": mx.array(sc.reshape(E, OUT, -1))}
        if layer == 0:
            tens["model.norm.weight"] = mx.ones((IN,), mx.bfloat16)
        mx.save_safetensors(str(d / shard), tens)
        index.update(dict.fromkeys(tens, shard))
        entries[m] = {"experts": E, "out": OUT, "in": IN, "k": K, "dim": DIM, "group": G,
                      "pack_bits": pack}
    mx.save_safetensors(str(d / "mtp-head.safetensors"), {"x": mx.zeros((2,))})
    write_json(d / "config.json", {"model_type": "qwen3_5_moe", "vq_modules": entries,
                                   "text_config": {"dtype": "bfloat16"}})
    write_index(d, index)
    return Artifact.open(d)


def test_materialize_decodes_every_module_with_its_offsets(tmp_path):
    """Every VQ module becomes `<module>.weight` = scales*codebook[codes] +
    offset (decode_all's float32 reference, rounded to the model dtype),
    taking tuned params where given; its VQ tensors and config entry are
    gone and everything else is kept."""
    base = _vq_artifact(tmp_path / "base")
    ref = sm.decode_all(base.dir)
    off = mx.array(np.random.default_rng(1).standard_normal((E, OUT, IN // G)).astype(np.float16))
    cb = mx.load(str(base.dir / "model-1.safetensors"))[f"{_mod(1)}.codebook"] * 2
    params = {f"{_mod(0)}.vq_offsets": off, f"{_mod(1)}.codebook": cb}
    out = tmp_path / "plain"
    distill_export.materialize(base, out, params, mx.bfloat16, lambda *_: None)
    got = Artifact.open(out)
    assert read_json(out / "config.json")["vq_modules"] == {}
    assert not any(k.endswith((".codes", ".codebook", ".vq_scales")) for k in got.index)
    assert got.index["model.norm.weight"] == "model-0.safetensors"
    assert (out / "mtp-head.safetensors").is_symlink()
    # mlx-lm's loader globs model*.safetensors: a weight file it skips is a missing weight
    assert all(f.startswith("model") for f in got.index.values())
    w = {m: mx.load(str(out / got.index[f"{m}.weight"]))[f"{m}.weight"] for m in map(_mod, (0, 1))}
    assert all(v.dtype == mx.bfloat16 and v.shape == (E, OUT, IN) for v in w.values())
    want0 = ref[_mod(0)].reshape(E, OUT, IN // G, G) + off.astype(mx.float32)[..., None]
    want1 = ref[_mod(1)] * 2
    for m, want in ((_mod(0), want0), (_mod(1), want1)):
        err = mx.max(mx.abs(w[m].astype(mx.float32) - want.reshape(E, OUT, IN))).item()
        assert err <= 2 ** -7 * mx.max(mx.abs(want)).item(), (m, err)


def test_materialize_decodes_each_expert_with_its_own_codebook(tmp_path):
    """A per-expert codebook stack replaces the shared codebook: expert e's
    weight is its scales times ITS codebook at its codes (E identical copies
    give the base's decode bit for bit)."""
    base = _vq_artifact(tmp_path / "base")
    ref = sm.decode_all(base.dir)
    cb = mx.load(str(base.dir / "model-0.safetensors"))[f"{_mod(0)}.codebook"]
    same = mx.repeat(cb[None], E, axis=0)
    scaled = same * mx.arange(1, E + 1, dtype=cb.dtype)[:, None, None]
    arms = (("same", same, [1] * E), ("scaled", scaled, range(1, E + 1)))
    for name, stack, mult in arms:
        out = tmp_path / name
        distill_export.materialize(base, out, {f"{_mod(0)}.expert_codebooks": stack},
                                   mx.bfloat16, lambda *_: None)
        got = Artifact.open(out)
        w = mx.load(str(out / got.index[f"{_mod(0)}.weight"]))[f"{_mod(0)}.weight"]
        for e, k in enumerate(mult):
            want = ref[_mod(0)].reshape(E, OUT, IN)[e] * k
            err = mx.max(mx.abs(w[e].astype(mx.float32) - want)).item()
            assert err <= 2 ** -7 * mx.max(mx.abs(want)).item(), (name, e, err)


def test_materialize_refuses_formats_it_does_not_cover(tmp_path):
    base = _vq_artifact(tmp_path / "base")
    cfg = read_json(base.dir / "config.json")
    write_json(base.dir / "config.json", dict(cfg, vq_skipzero={"x": {}}))
    with pytest.raises(DistillError, match="vq_modules only"):
        distill_export.materialize(Artifact.open(base.dir), tmp_path / "o", {}, mx.bfloat16,
                                   lambda *_: None)


def test_init_export_is_for_materialized_runs_only(tmp_path):
    """--init (the step-0 reference) of a run without vq-offsets would be
    the base itself; it is refused before anything is read."""
    write_json(tmp_path / "run.json", {"config": {"groups": ["codebooks", "scales"]}})
    with pytest.raises(DistillError, match="materialized"):
        distill_export.export(tmp_path, tmp_path / "o", 0, None, None, print, at_init=True)


def _dense_vq_artifact(d, pack: int):
    """One dense VQ linear (`vq_linear`, codes [OUT, *], packed at `pack`
    bits or uint8) and a plain tensor."""
    d.mkdir()
    codes, cb, sc = sm.random_vq(np.random.default_rng(2), OUT, IN, K, DIM, G)
    stored = vq_pack.pack(codes[None], pack)[0] if pack else codes.astype(np.uint8)
    m = "model.layers.0.mlp.up_proj"
    tens = {f"{m}.codes": mx.array(stored), f"{m}.codebook": mx.array(cb),
            f"{m}.vq_scales": mx.array(sc), "model.norm.weight": mx.ones((IN,), mx.bfloat16)}
    mx.save_safetensors(str(d / "model-0.safetensors"), tens)
    write_index(d, dict.fromkeys(tens, "model-0.safetensors"))
    write_json(d / "config.json", {"vq_linear": {m: {
        "experts": 1, "out": OUT, "in": IN, "k": K, "dim": DIM, "group": G,
        **({"pack_bits": pack} if pack else {})}}})
    return Artifact.open(d), m, codes


@pytest.mark.parametrize("pack", [0, 4])
def test_latent_export_writes_the_argmin_codes_as_the_base_stores_them(tmp_path, pack):
    """A vq-latent run's export replaces the latent by its nearest-codebook
    codes under the tuned scales, stored exactly as the base stores codes:
    unpacking them gives the argmin, and an untouched latent (the
    reconstruction) round-trips to the base's own bytes."""
    from vqlab.fit import vq_train
    base, m, codes = _dense_vq_artifact(tmp_path / "base", pack)
    t = mx.load(str(base.dir / "model-0.safetensors"))
    spec = vq_train.VQSpec(IN, OUT, DIM, G, pack)
    recon = vq_train.reconstruction(mx.array(codes.astype(np.uint16)), t[f"{m}.codebook"],
                                    t[f"{m}.vq_scales"], spec)
    same, changed = distill_export.latent_codes(base, {f"{m}.vq_latent": recon})
    assert set(same) == {f"{m}.codes"} and changed == {m: 0.0}
    assert mx.array_equal(same[f"{m}.codes"], t[f"{m}.codes"])
    assert same[f"{m}.codes"].dtype == t[f"{m}.codes"].dtype
    lat = recon + mx.array(np.random.default_rng(3).standard_normal(recon.shape)
                           .astype(np.float32)) * 0.3
    sc = t[f"{m}.vq_scales"] * 1.5
    got, changed = distill_export.latent_codes(base, {f"{m}.vq_latent": lat,
                                                      f"{m}.vq_scales": sc})
    want = vq_train.nearest_codes(lat, t[f"{m}.codebook"], sc, spec,
                                  mx.array(codes.astype(np.uint16)))
    unpacked = (vq_pack.unpack(np.array(got[f"{m}.codes"])[None], IN // DIM, pack)[0] if pack
                else np.array(got[f"{m}.codes"]))
    assert (unpacked == np.array(want)).all()
    assert changed[m] == pytest.approx(float((np.array(want) != codes).mean()))
    assert changed[m] > 0 and mx.array_equal(got[f"{m}.vq_scales"], sc)


def test_apply_tuned_spec_parses_run_and_step(monkeypatch):
    from pathlib import Path

    from vqlab.fit import distill_export
    seen = []
    monkeypatch.setattr(distill_export, "apply_tuned",
                        lambda m, d, r, s: seen.append((d, r, s)) or {"step": s})
    assert distill_export.apply_tuned_spec("model", "base", None) is None
    assert distill_export.apply_tuned_spec("model", "base", "/runs/a:40") == {"step": 40}
    distill_export.apply_tuned_spec("model", "base", "/runs/a")
    assert seen == [(Path("base"), Path("/runs/a"), 40), (Path("base"), Path("/runs/a"), 0)]


def test_a_v1_identity_is_checked_in_v1_and_says_it_is_weaker(tmp_path, caplog):
    from vqlab.records import provenance
    base = _vq_artifact(tmp_path / "base").dir
    v1, v2 = (provenance.shard_fingerprint(base, version=v) for v in (1, 2))
    with caplog.at_level("WARNING", logger=distill_export.__name__):
        assert distill_export.trained_on(base, {"artifact_fingerprint": v2}, tmp_path)
        assert not caplog.records
        assert distill_export.trained_on(base, {"artifact_fingerprint": v1}, tmp_path)
    assert "v1 shard fingerprint" in caplog.text


# ------------------------------------------------------------- merge_lora
def _adapt(model, groups, seed=0):
    """`model` LoRA-wrapped (rank 4, alpha 8) with random B -> its adapter params."""
    from mlx.utils import tree_flatten

    from vqlab.fit import vq_train
    vq_train.add_lora(model, groups, 4, 8.0, seed=seed)
    for name, m in model.named_modules():
        if type(m).__name__ in vq_train.LORA_CLASSES:
            m.lora_b = 0.05 * mx.random.normal(m.lora_b.shape, key=mx.random.key(len(name)))
    return {k: v for k, v in tree_flatten(model.parameters())
            if k.rsplit(".", 1)[-1] in vq_train.LORA_PARAMS}


def _merged_model(make, out):
    m = make()
    m.load_weights([(k, v) for f in sorted(out.glob("model*.safetensors"))
                    for k, v in mx.load(str(f)).items()])
    return m


def test_merge_lora_dequantizes_an_affine_base_and_reproduces_its_logits(tmp_path):
    """An affine base cannot hold W + scale*B*A in its format: the merged
    modules are written dequantized in the model dtype, their quantization
    switched off in the config, and the merged model computes what the
    adapted quantized one did."""
    from mlx import nn

    from vqlab.fit import vq_train
    G = vq_train.Group
    model = sm.tiny_lm()
    nn.quantize(model, group_size=32, bits=4,
                class_predicate=lambda p, m: ".layers." in p and isinstance(m, nn.Linear))
    d = sm.save_tiny_artifact(model, tmp_path / "base")
    cfg = read_json(d / "config.json")
    write_json(d / "config.json", {**cfg, "quantization": {"group_size": 32, "bits": 4}})
    params = _adapt(model, frozenset({G.LORA_ATTN, G.LORA_MLP}))
    out = tmp_path / "out"
    kinds = distill_export.merge_lora(Artifact.open(d), out, params, 2.0, mx.float32,
                                      lambda _m: None)
    assert {k["kind"] for k in kinds.values()} == {"affine"} and len(kinds) == 14
    q = read_json(out / "config.json")["quantization"]
    assert q["model.layers.0.self_attn.q_proj"] is False
    merged = _merged_model(sm.tiny_lm, out)
    x = mx.array(np.arange(20, dtype=np.int32)[None])
    assert np.allclose(np.array(merged(x)), np.array(model(x)), atol=1e-4)


def test_merge_lora_on_vq_experts_reproduces_the_adapted_logits(tmp_path):
    """The 35B's escalation: adapters on VQ expert stacks, merged into each
    expert's decoded weight (its VQ config entry dropped)."""
    from vqlab.fit import vq_train
    student, entries = sm.tiny_vq_moe_student(sm.tiny_moe_lm())
    d = sm.save_tiny_moe_artifact(student, entries, tmp_path / "base")
    params = _adapt(student, frozenset({vq_train.Group.LORA_EXPERTS}))
    x = mx.array(np.arange(20, dtype=np.int32)[None])
    with vq_train.train_graph(student, checkpoint_layers=False):
        want = student(x)
    out = tmp_path / "out"
    kinds = distill_export.merge_lora(Artifact.open(d), out, params, 2.0, mx.float32,
                                      lambda _m: None)
    assert {k["kind"] for k in kinds.values()} == {"vq"} and len(kinds) == len(entries)
    assert read_json(out / "config.json")["vq_modules"] == {}
    merged = _merged_model(sm.tiny_moe_lm, out)
    assert np.allclose(np.array(merged(x)), np.array(want), atol=1e-3)


def test_merge_lora_refuses_vanished_adapters_on_a_vq_base(tmp_path):
    """A VQ base's fp16 decode re-rounded to bf16 is not a merged update:
    adapters that round away are refused there too."""
    from vqlab.fit import vq_train
    student, entries = sm.tiny_vq_moe_student(sm.tiny_moe_lm())
    d = sm.save_tiny_moe_artifact(student, entries, tmp_path / "base")
    params = _adapt(student, frozenset({vq_train.Group.LORA_EXPERTS}))
    tiny = {k: v * 1e-12 if k.endswith("lora_b") else v for k, v in params.items()}
    with pytest.raises(DistillError, match="round away"):
        distill_export.merge_lora(Artifact.open(d), tmp_path / "out", tiny, 2.0,
                                  mx.bfloat16, lambda _m: None)
    assert not (tmp_path / "out").exists()          # refused before any write
    got = distill_export.merge_lora(Artifact.open(d), tmp_path / "out2", params, 2.0,
                                    mx.bfloat16, lambda _m: None)
    assert all(0.5 < v["retained"] < 1.5 for v in got.values())


def test_merge_lora_refuses_a_module_the_base_does_not_store(tmp_path):
    d = sm.save_tiny_artifact(sm.tiny_lm(), tmp_path / "base")
    m = "model.layers.9.self_attn.q_proj"
    params = {f"{m}.lora_a": mx.zeros((4, 64)), f"{m}.lora_b": mx.zeros((64, 4))}
    with pytest.raises(DistillError, match="stores no linear"):
        distill_export.merge_lora(Artifact.open(d), tmp_path / "out", params, 2.0,
                                  mx.float32, lambda _m: None)


def test_merge_lora_records_what_rounding_kept_and_refuses_a_vanished_update(tmp_path):
    """bf16(W + delta) rounds an update under half an ulp of W away: each
    module's `retained` fraction is recorded and a low one warned about,
    and an export whose every merged module stores its base's bits is
    refused (nothing was merged)."""
    from vqlab.fit import vq_train
    model = sm.tiny_lm()
    model.set_dtype(mx.bfloat16)
    d = sm.save_tiny_artifact(model, tmp_path / "base")
    params = _adapt(model, frozenset({vq_train.Group.LORA_ATTN}))
    logs = []
    got = distill_export.merge_lora(Artifact.open(d), tmp_path / "out", params, 2.0,
                                    mx.bfloat16, logs.append)
    assert all(0.5 < v["retained"] < 1.5 for v in got.values())
    tiny = {k: v * 1e-12 if k.endswith("lora_b") else v for k, v in params.items()}
    with pytest.raises(DistillError, match="round away"):
        distill_export.merge_lora(Artifact.open(d), tmp_path / "out2", tiny, 2.0,
                                  mx.bfloat16, logs.append)
    assert not (tmp_path / "out2").exists()
    some = {k: v * (1e-12 if ".layers.0." in k else 1.0) if k.endswith("lora_b") else v
            for k, v in params.items()}
    got = distill_export.merge_lora(Artifact.open(d), tmp_path / "out3", some, 2.0,
                                    mx.bfloat16, logs.append)
    assert got["model.layers.0.self_attn.q_proj"]["retained"] < 0.5
    assert any(m.startswith("WARNING") for m in logs)


# ------------------------------------------------------------- start_from
def _source(tmp_path, groups, params, **config):
    """A finished source run on a tiny llama base: its run.json (groups,
    config) and final.safetensors (`params`) -> (run, base)."""
    from vqlab.fit import distill_train as T
    from vqlab.records import provenance
    base = sm.save_tiny_artifact(sm.tiny_lm(), tmp_path / "base")
    run = tmp_path / "source"
    run.mkdir()
    write_json(run / T.RUN_JSON, {"artifact": str(base), "targets_meta_sha256": "t" * 8,
                                  "artifact_fingerprint": provenance.shard_fingerprint(base),
                                  "config": {"groups": groups, **config}})
    mx.save_safetensors(str(run / T.FINAL), params)
    T.State(step=2, done=True).write(run)
    return run, base


def _cfg(*groups, **over):
    from vqlab.fit import distill_train as T
    from vqlab.fit import vq_train
    return T.TrainConfig(groups=frozenset(map(vq_train.Group, groups)), **over)


def test_start_from_loads_a_finished_run_and_records_its_identity(tmp_path):
    w = mx.arange(4, dtype=mx.float32)
    run, base = _source(tmp_path, ["norms"], {"a.weight": w})
    start, rec = distill_export.start_from(str(run), base, _cfg("norms", "scales"),
                                           {"a.weight": mx.zeros(4, mx.float16)})
    assert start["a.weight"].dtype == mx.float32 and mx.array_equal(start["a.weight"], w)
    assert rec == {"run": str(run.resolve()), "step": 0, "groups": ["norms"],
                   "params_sha256": distill_export.params_sha256(start),
                   "targets_meta_sha256": "t" * 8, "trainable": ["a.weight"],
                   "source_config": {"groups": ["norms"]}, "source_init_from": None}
    chained = read_json(run / "run.json") | {"init_from": rec}
    write_json(run / "run.json", chained)
    _, hop = distill_export.start_from(str(run), base, _cfg("norms"), {"a.weight": w})
    assert hop["source_init_from"] == rec
    assert distill_export.params_sha256({"a.weight": w + 1}) != rec["params_sha256"]


def test_start_from_refuses_what_it_cannot_continue(tmp_path):
    from vqlab.fit import distill_train as T
    w = {"a.weight": mx.zeros(4)}
    run, base = _source(tmp_path, ["norms"], w)
    other = sm.save_tiny_artifact(sm.tiny_lm(seed=3), tmp_path / "other")
    with pytest.raises(DistillError, match="same base"):
        distill_export.start_from(str(run), other, _cfg("norms"), w)
    with pytest.raises(DistillError, match=r"trained \['norms'\], which --train does not"):
        distill_export.start_from(str(run), base, _cfg("scales"), w)
    with pytest.raises(DistillError, match="not this run's trainable tensors"):
        distill_export.start_from(str(run), base, _cfg("norms"), {"a.weight": mx.zeros(5)})
    with pytest.raises(DistillError, match="kept no params at step 3"):
        distill_export.start_from(f"{run}:3", base, _cfg("norms"), w)
    (run / T.STATE).unlink()
    with pytest.raises(DistillError, match="not finished"):
        distill_export.start_from(str(run), base, _cfg("norms"), w)
    gone = tmp_path / "gone"
    with pytest.raises(DistillError, match=rf"{gone} holds no run record"):
        distill_export.start_from(f"{gone}:2", base, _cfg("norms"), w)


def test_start_from_refuses_other_adapters_and_vq_latent(tmp_path):
    w = {"a.lora_a": mx.zeros(4)}
    run, base = _source(tmp_path, ["lora-attn"], w, lora_rank=4, lora_alpha=8.0)
    same = _cfg("lora-attn", "lora-mlp", lora_rank=4, lora_alpha=8.0)
    assert distill_export.start_from(str(run), base, same, w)[1]["groups"] == ["lora-attn"]
    with pytest.raises(DistillError, match=r"lora_rank 4, lora_alpha 8\.0"):
        distill_export.start_from(str(run), base, _cfg("lora-attn", lora_rank=2,
                                                       lora_alpha=4.0), w)
    lat, base = _source(tmp_path / "latent", ["vq-latent"], {})
    with pytest.raises(DistillError, match="keeps its latents as codes"):
        distill_export.start_from(str(lat), base, _cfg("vq-latent"), {})


@pytest.mark.usefixtures("cpu")
def test_start_from_on_the_35b_shape_with_expert_adapters(tmp_path):
    """qwen3_5_moe (linear attention, routed + shared experts): a run
    --init-from a lora-experts snapshot that adds lora-attn starts at the
    snapshot's expert adapters and a B = 0 attention adapter, so its step-0
    logits are the snapshot's tuned model's exactly."""
    from vqlab.fit import distill_train as T
    from vqlab.fit import vq_train
    from vqlab.fit.targets import Targets
    G = vq_train.Group
    teacher = sm.tiny_hybrid_moe_lm(seed=1)
    base = sm.save_tiny_moe_artifact(sm.tiny_hybrid_moe_lm(), {}, tmp_path / "base")
    rows = np.random.default_rng(3).integers(0, sm.DISTILL_VOCAB, (2, 16)).astype(np.int32)
    tg = Targets.load(sm.tiny_targets(teacher, rows, tmp_path / "targets"))

    def fresh(groups):
        m = sm.tiny_hybrid_moe_lm()
        vq_train.add_lora(m, groups, 4, 8.0, seed=5)
        vq_train.unfreeze(m, groups)
        return m
    experts = frozenset({G.LORA_EXPERTS})
    cfg = T.TrainConfig(groups=experts, steps=2, lr=1e-2, lora_rank=4, lora_alpha=8.0,
                        snapshot_every=2, grad_checkpoint=False)
    source = tmp_path / "source"
    source.mkdir()
    model = fresh(experts)
    T.train(model, tg, source, cfg, [], lambda *_: None)
    write_json(source / T.RUN_JSON, T.run_record(base, tmp_path / "targets", [], cfg,
                                                 T.masters(model)[1]))
    both = experts | {G.LORA_ATTN}
    new = T.TrainConfig(groups=both, steps=0, lora_rank=4, lora_alpha=8.0)
    model = fresh(both)
    start, _ = distill_export.start_from(f"{source}:2", base, new, T.flat_trainable(model))
    run = tmp_path / "new"
    run.mkdir()
    T.train(model, tg, run, new, [], lambda *_: None, start=start)
    zero = dict(mx.load(str(run / T.FINAL)))
    assert all(not mx.any(v).item() for k, v in zero.items()
               if "self_attn" in k and k.endswith("lora_b"))
    T.apply_params(model, zero, T.masters(model)[1])
    tuned = fresh(experts)
    T.apply_params(tuned, dict(mx.load(str(T.snapshot(source, 2)))), T.masters(tuned)[1])
    x = mx.array(rows[:1])
    assert mx.array_equal(model(x), tuned(x)).item()
    assert not mx.array_equal(fresh(experts)(x), tuned(x)).item()


# ------------------------------------------------------------- stage-alpha
def _stage_ones(art, mode):
    from vqlab.fit import vq_train
    out = {}
    for m, e in art.config["vq_stages"]["modules"].items():
        n = int(e["stages"])
        out[f"{m}.{vq_train.STAGE_ALPHA}"] = (
            mx.ones((n,)) if mode == "scalar" else mx.ones((n, *(
                art.header(art.index[f"{m}.stage0.codes"])[f"{m}.stage0.codes"]["shape"][:2]))))
    return out


@pytest.mark.usefixtures("cpu")
def test_untrained_stage_alpha_exports_the_base_bit_for_bit(staged_artifact, tmp_path):
    art = Artifact.open(staged_artifact)
    got = distill_export.stage_tensors(art, _stage_ones(art, "scalar"))
    assert not got.rows and len(got.tensors) == 12 and not any(got.moved.values())
    for k, v in got.tensors.items():           # every refolded codebook is the base's
        assert np.array_equal(np.array(v), np.array(distill_export._base_tensor(art, k)))
        assert v.dtype == distill_export._base_tensor(art, k).dtype
    got = distill_export.stage_tensors(art, _stage_ones(art, "row"))
    assert got.rows == set(art.config["vq_stages"]["modules"]) and not any(got.moved.values())
    assert all(k.endswith(".row_alpha") and v.dtype == mx.float32 and np.all(np.array(v) == 1)
               for k, v in got.tensors.items())


@pytest.mark.usefixtures("cpu")
def test_stage_factors_are_judged_by_what_they_store(staged_artifact):
    """A scalar factor 1 + 1e-5 rounds away in the fp16 codebook (0 entries
    moved); the same factor as an fp32 row alpha is stored, every entry
    moved."""
    art = Artifact.open(staged_artifact)
    for mode, moved in (("scalar", False), ("row", True)):
        tiny = {k: v * (1 + 1e-5) for k, v in _stage_ones(art, mode).items()}
        got = distill_export.stage_tensors(art, tiny)
        assert all(bool(n) == moved for n in got.moved.values())
        if moved:
            assert got.moved == got.entries


@pytest.mark.usefixtures("cpu")
def test_row_alphas_refuse_a_base_not_bundled_with_the_current_stage_runtime(
        staged_artifact, tmp_path):
    import shutil
    stale = tmp_path / "stale"
    shutil.copytree(staged_artifact, stale, symlinks=True)
    (stale / "model.py").write_text((stale / "model.py").read_text() + "\n# older\n")
    art = Artifact.open(stale)
    got = distill_export.stage_tensors(art, _stage_ones(art, "row"))
    with pytest.raises(DistillError, match="rebundle"):
        distill_export.write_row_alphas(art, tmp_path / "out", got.tensors, got.rows)


@pytest.mark.usefixtures("cpu")
def test_materialize_refuses_refinement_stages(staged_artifact, tmp_path):
    """A materialized export decodes base terms only: it would drop stages."""
    with pytest.raises(DistillError, match="refinement stages"):
        distill_export.materialize(Artifact.open(staged_artifact), tmp_path / "out", {},
                                   mx.float16, lambda *_: None)
