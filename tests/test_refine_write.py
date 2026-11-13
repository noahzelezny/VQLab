"""fit/refine_write.py: refinement stages written as a sidecar artifact over a
tiny qwen3_5_moe VQ base (plain and skip-zero), loaded back through the
bundle's own model.py (mlx_lm load_model, the loader stream_score / kl-ladder
use). Fitting and the sidecar are CPU; the loaded forwards run the Metal
kernels on tiny shapes (marked gpu)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from vqlab.core.artifacts import staged_bundle
from vqlab.core.artifacts.artifact import Artifact
from vqlab.fit import refine, refine_write
from vqlab.runtime import vq_pack, vq_stage
from vqlab.selftest import synthetic_model as sm
from vqlab.util.fs import read_json, write_json

LAYERS = 2
WIDTH = {"hidden": 128, "moe_inter": 128}    # a geometry the Metal kernels serve
SRC = Path(__file__).resolve().parents[1] / "src"


def _bundle(d: Path) -> None:
    r = subprocess.run([sys.executable, str(SRC / "vqlab/bundle/add_model_file.py"),
                        "--artifact", str(d), "--k", "16", "--dim", "4", "--group", "64"],
                       capture_output=True, text=True, check=False,
                       env=dict(os.environ, PYTHONPATH=str(SRC)))
    assert r.returncode == 0, r.stdout + r.stderr


def _base(root: Path, skipzero: bool) -> Path:
    model, entries = sm.tiny_dead_row_moe(layers=LAYERS, group=64, **WIDTH)
    cfg = {**sm.hybrid_moe_config(LAYERS, **WIDTH), "quantization": sm.SZ_AFFINE}
    if skipzero:
        d = sm.save_tiny_skipzero_artifact(model, entries, root / "sz")
        c = read_json(d / "config.json")
        write_json(d / "config.json", {**c, **cfg})
    else:
        d = sm.save_tiny_moe_artifact(model, entries, root / "plain", cfg)
    _bundle(d)
    return d


def _teacher(root: Path) -> Path:
    t = sm.tiny_hybrid_moe_lm(seed=3, layers=LAYERS, **WIDTH)
    d = root / "teacher"
    d.mkdir()
    mx.save_safetensors(str(d / "model.safetensors"), dict(tree_flatten(t.parameters())))
    write_json(d / "config.json", sm.hybrid_moe_config(LAYERS, **WIDTH))
    return d


@pytest.fixture(params=[False, True], ids=["plain", "skipzero"])
def built(request, tmp_path, lab_dirs):
    base, teacher = _base(tmp_path, request.param), _teacher(tmp_path)
    out = lab_dirs.scratch / "staged"
    argv = ["--artifact", str(base), "--target", str(teacher), "--out", str(out),
            "--layers", f"0-{LAYERS - 1}", "--stages", "2", "--expert-chunk", "2"]
    return base, teacher, out, argv


def _loaded(d: Path):
    import inspect

    from mlx_lm import utils
    kw = ({"trust_remote_code": True} if "trust_remote_code" in
          inspect.signature(utils.load_model).parameters else {})
    return utils.load_model(d, lazy=True, **kw)[0]


def test_sidecar_links_the_base_and_round_trips(built):
    base, _t, out, argv = built
    assert refine_write.main(argv) == 0
    cfg, src = read_json(out / "config.json"), Artifact(base)
    vs = cfg["vq_stages"]
    assert set(vs["modules"]) == set(cfg["vq_modules"])
    assert vs["codebooks"] == {"d4k16": {"k": 16, "dim": 4, "seed": 1234,
                                         "samples": refine.CODEBOOK_SAMPLES,
                                         "iters": refine.CODEBOOK_ITERS}}
    for f in set(src.index.values()):                   # base bytes linked, not rewritten
        assert (out / f).is_symlink()
    idx = Artifact(out).index
    assert {k: v for k, v in idx.items() if k in src.index} == src.index
    C = refine.universal_codebook(1234, 16, 4)
    for n, m in vs["modules"].items():
        rep = read_json(out.with_name("staged.parts") / (n + ".safetensors.json"))
        assert rep["rel_err"][2] < rep["rel_err"][1] < rep["rel_err"][0]
        assert (rep["seed"], rep["expert_chunk"], rep["codebook"]) == (1234, 2, "d4k16")
        for s in range(2):                               # two shards per unit, linked
            for keys, part in zip(refine_write.unit_shards(n, s), refine_write.unit_parts(n, s),
                                  strict=True):
                shard = out / idx[keys[0]]
                assert not shard.is_symlink() and sorted(mx.load(str(shard))) == keys
                assert shard.samefile(out.with_name("staged.parts") / part)
            assert idx[f"{n}.stage{s}.codes"] != idx[f"{n}.stage{s}.codebook"]
        codes = np.array(mx.load(str(out / idx[f"{n}.stage0.codes"]))[f"{n}.stage0.codes"])
        assert codes.dtype == np.uint32 and m["pack_bits"] == 4
        book = mx.load(str(out / idx[f"{n}.stage1.codebook"]))[f"{n}.stage1.codebook"]
        assert book.dtype == mx.load(str(base / src.index[n + ".codebook"]))[
            n + ".codebook"].dtype                   # folded, the base codebook's dtype
        assert np.array_equal(np.array(book), np.array(
            refine_write.fold(rep["alphas"][1], C, book.dtype)))
        lead = (m["live_rows"],) if "vq_skipzero" in cfg else (6, cfg["vq_modules"][n]["out"])
        assert codes.shape[:-1] == lead
    text = (out / "model.py").read_text()
    assert text == staged_bundle.compose((base / "model.py").read_text(), cfg)
    assert staged_bundle.split(text) == ((base / "model.py").read_text(), True)


def test_write_resumes_per_module_and_refuses_other_parts(built, monkeypatch):
    _b, _t, out, argv = built
    assemble = refine_write.assemble
    monkeypatch.setattr(refine_write, "assemble", lambda *a: (_ for _ in ()).throw(
        RuntimeError("stopped")))
    with pytest.raises(RuntimeError):
        refine_write.main(argv)
    parts = out.with_name("staged.parts")
    first = {p.name: p.read_bytes() for p in parts.iterdir()}
    # 2 units x (codes, book) + the record, per module; no temp file left
    assert len(first) == 5 * 3 * LAYERS and not out.exists()
    assert not [f for f in first if "partial" in f or f.endswith(".tmp")]
    monkeypatch.setattr(refine_write, "assemble", assemble)
    for other in (["--seed", "7"], ["--stages", "1"], ["--expert-chunk", "3"]):
        with pytest.raises(SystemExit, match="was fitted with"):
            refine_write.main([*argv, *other])
    monkeypatch.setattr(refine_write, "fit_module", lambda *a: pytest.fail("refit"))
    assert refine_write.main(argv) == 0
    assert {p.name: p.read_bytes() for p in parts.iterdir()} == first


def test_resume_refuses_other_teacher_bytes(built, monkeypatch):
    """A part's identity holds the base's and the teacher's shard
    fingerprints: the same paths with other bytes are refused."""
    _b, teacher, _o, argv = built
    monkeypatch.setattr(refine_write, "assemble", lambda *a: (_ for _ in ()).throw(
        RuntimeError("stopped")))
    with pytest.raises(RuntimeError):
        refine_write.main(argv)
    t = sm.tiny_hybrid_moe_lm(seed=4, layers=LAYERS, **WIDTH)
    mx.save_safetensors(str(teacher / "model.safetensors"), dict(tree_flatten(t.parameters())))
    with pytest.raises(SystemExit, match="was fitted with"):
        refine_write.main(argv)


def test_a_module_without_its_record_is_refitted_whole(built, monkeypatch):
    """A kill between a module's parts and its record leaves parts and no
    record: that module (only) is fitted again, its record removed first."""
    _b, _t, out, argv = built
    monkeypatch.setattr(refine_write, "assemble", lambda *a: (_ for _ in ()).throw(
        RuntimeError("stopped")))
    with pytest.raises(RuntimeError):
        refine_write.main(argv)
    parts = out.with_name("staged.parts")
    recs = sorted(parts.glob("*.json"))
    recs[0].unlink()
    fitted = []
    real = refine_write.fit_module
    monkeypatch.setattr(refine_write, "fit_module",
                        lambda data, *a: fitted.append(data.name) or real(data, *a))
    with pytest.raises(RuntimeError):
        refine_write.main(argv)
    assert fitted == [recs[0].name.removesuffix(".safetensors.json")]
    assert recs[0].exists()


def test_refuses_an_out_outside_the_configured_storage(built, tmp_path):
    _b, _t, _o, argv = built
    argv[argv.index("--out") + 1] = str(tmp_path / "elsewhere")
    with pytest.raises(SystemExit, match="outside the configured storage"):
        refine_write.main(argv)


def test_refuses_a_staged_base(built):
    _b, _t, out, argv = built
    assert refine_write.main(argv) == 0
    again = [a if a != str(out) else str(out) + "2" for a in argv]
    again[again.index("--artifact") + 1] = str(out)
    with pytest.raises(SystemExit, match="already carries vq_stages"):
        refine_write.main(again)


@pytest.mark.parametrize("layout", ["module", "unit"])
def test_resume_refuses_a_part_of_an_earlier_layout(built, layout):
    """One part per module, or one per unit holding codes and codebook."""
    _b, _t, out, argv = built
    parts = out.with_name("staged.parts")
    parts.mkdir()
    n = min(read_json(_b / "config.json")["vq_modules"])
    from vqlab.fit import reselect
    old = reselect.module_file(n) if layout == "module" else refine_write.legacy_part(n, 1)
    (parts / old).write_bytes(b"")
    with pytest.raises(SystemExit, match="earlier layout"):
        refine_write.main(argv)


def test_rebundle_keeps_a_staged_artifact_staged_and_check_bundle_gates_it(built):
    from vqlab.gate import check_bundle
    _b, _t, out, argv = built
    assert refine_write.main(argv) == 0
    cfg = read_json(out / "config.json")
    for f in ("model.py", "config.json"):        # real copies, as a pin's small files are
        assert not (out / f).is_symlink()
    _bundle(out)
    after = read_json(out / "config.json")
    assert after["vq_modules"] == cfg["vq_modules"] and after["vq_stages"] == cfg["vq_stages"]
    text = (out / "model.py").read_text()
    assert staged_bundle.split(text)[1]
    code, lines = check_bundle.check(out)
    assert code == 0, lines
    (out / "model.py").write_text(text.replace("acc = acc + ", "acc = acc - "))
    code, lines = check_bundle.check(out)
    assert code == 1 and any("vq_stage.py" in ln for ln in lines)


def test_chunked_fit_is_refines_greedy_derived_stage(built):
    base, teacher, _o, _a = built
    from vqlab.fit import reselect
    cfg = read_json(base / "config.json")
    n = min(cfg["vq_modules"])
    data = refine_write.ModuleData(reselect.TensorIndex(str(base)),
                                   reselect.TensorIndex(str(teacher)),
                                   {}, n, cfg["vq_modules"][n])
    cb = refine.universal_codebook(1234, 16, 4)
    whole = refine_write.chunks(data.base.live, 99)[0]
    t, b, s = data.rows(whole)
    want = refine.fit_stages(t - b, s[..., 0], cb, stages=1, scales=refine.Scales.DERIVED,
                             method=refine.Method.GREEDY, group=data.group)
    for step in (1, 99):
        st = refine_write.fit_module(data, cb, 2, step)
        assert st[0].alpha == pytest.approx(want.alphas[0], rel=1e-5)
        got = refine_write.decode_rows(cb, st[0].ids[:, :], st[0].alpha * s, data.group)
        assert np.allclose(got, want.contribs[0], rtol=1e-4, atol=1e-7)


def test_select_modules_refuses():
    vqm = {"a.layers.3.mlp.switch_mlp.up_proj": {}}
    assert refine_write.select_modules(vqm, None, "2-4") == list(vqm)
    with pytest.raises(SystemExit, match="no VQ expert stack"):
        refine_write.select_modules(vqm, None, "5-9")
    with pytest.raises(SystemExit, match="not VQ modules"):
        refine_write.select_modules(vqm, "nope", None)


def test_stage_geometry_aligns_d8():
    assert refine.stage_geometry(8) == (256, 8)
    assert refine.stage_geometry(4) == (16, 4)
    assert refine.stage_geometry(8, 16, 4) == (16, 4)
    with pytest.raises(refine.RefineError):
        refine.stage_geometry(8, 16)


def _dense(lin) -> np.ndarray:
    """A loaded (staged) VQSwitchLinear's weight [E, OUT, IN] as numpy, from
    its own tensors: base + every stage, dead skip-zero rows 0."""
    IN, G = lin.input_dims, lin.group_size
    sc = np.array(lin["vq_scales"].astype(mx.float32))
    rows = sc.shape[:-1]

    def dec(codes, cb, bits):
        dim = cb.shape[1]
        ids = vq_pack.unpack(np.array(codes).reshape(-1, 1, codes.shape[-1]), IN // dim, bits)
        w = np.array(cb.astype(mx.float32))[ids.reshape(-1, IN // dim).astype(np.int64)]
        return (w.reshape(-1, IN // G, G) * sc.reshape(-1, IN // G, 1)).reshape(*rows, IN)
    b = lin["codes"]
    w = (dec(b, lin["codebook"], lin.pack_bits) if b.dtype == mx.uint32 else
         dec(vq_pack.pack(np.array(b).reshape(-1, 1, b.shape[-1]).astype(np.uint32), 4),
             lin["codebook"], 4))
    for s in range(getattr(lin, "n_stages", 0)):
        w = w + dec(lin[f"stage{s}"]["codes"], lin[f"stage{s}"]["codebook"],
                    lin.stage_pack_bits)
    if not lin.skipzero:
        return w
    tbl = np.array(lin["row_table"])
    full = np.zeros((*tbl.shape, IN), np.float32)
    full[tbl >= 0] = w[tbl[tbl >= 0]]
    return full


@pytest.mark.gpu
@pytest.mark.parametrize("T", [3, 300])
def test_loaded_staged_forward_is_the_dense_reconstruction(built, T):
    base, _t, out, argv = built
    assert refine_write.main(argv) == 0
    staged, plain = _loaded(out), _loaded(base)
    rng = np.random.default_rng(T)
    for layer, ref in zip(staged.language_model.model.layers,
                          plain.language_model.model.layers, strict=True):
        for proj in sm.PROJS:
            lin, b = getattr(layer.mlp.switch_mlp, proj), getattr(ref.mlp.switch_mlp, proj)
            assert lin.n_stages == 2 and type(b).__name__ == "VQSwitchLinear"
            E, IN = lin.num_experts, lin.input_dims
            x = mx.array(rng.standard_normal((T, 1, 1, IN)).astype(np.float16))
            idx = mx.array(rng.integers(0, E, (T, 2)).astype(np.uint32))
            y = np.array(lin(x, idx).astype(mx.float32))[:, :, 0]
            W = _dense(lin)
            want = np.einsum("ti,tkoi->tko", np.array(x.astype(mx.float32))[:, 0, 0],
                             W[np.array(idx)])
            assert np.abs(y - want).max() <= 4e-3 * np.abs(want).max()
            for name in ("codes", "codebook", "vq_scales"):     # base tensors untouched
                assert np.array_equal(np.array(lin[name]), np.array(b[name]))
    ids = mx.array([[1, 2, 3, 4, 5]])
    assert not np.array_equal(np.array(staged(ids)), np.array(plain(ids)))


@pytest.mark.gpu
def test_unstaged_base_loads_as_before(built):
    base, *_ = built
    m = _loaded(base)
    lin = m.language_model.model.layers[0].mlp.switch_mlp.up_proj
    assert type(lin).__name__ == "VQSwitchLinear" and "stage0" not in lin
    assert "staged_model" not in (base / "model.py").read_text()
    assert vq_stage.staged_model(type(m), {}, None, None, None) is type(m)


@pytest.mark.gpu
def test_shard_by_shard_load_serves_the_stages_or_refuses(built):
    """The stored stage tensors are the parameters: a loader filling the
    model one shard at a time (strict=False) gets the same staged forward,
    and one that never reaches a stage shard is refused, not served the base."""
    _b, _t, out, argv = built
    assert refine_write.main(argv) == 0
    whole = _loaded(out)
    shards = sorted(set(Artifact(out).index.values()))
    ids = mx.array([[1, 2, 3, 4, 5]])

    def by_shard(files):
        from mlx import nn
        m = type(whole)(whole.args)
        index = Artifact(out).index
        q = sm.SZ_AFFINE
        nn.quantize(m, q["group_size"], q["bits"],
                    class_predicate=lambda p, _m: f"{p}.scales" in index)
        for f in files:
            m.load_weights(list(m.sanitize(mx.load(str(out / f))).items()), strict=False)
        m.eval()
        return m
    got = by_shard(shards)
    assert np.array_equal(np.array(got(ids)), np.array(whole(ids)))
    for pattern in (refine_write.STAGES_SHARD, refine_write.BOOKS_SHARD):
        missing = by_shard([f for f in shards if f != pattern.format(0)])
        with pytest.raises(RuntimeError, match="never loaded"):
            missing(ids)


def test_module_data_takes_a_dense_module_as_one_expert(tmp_path):
    """A dense VQ linear (experts 1, [out, in] teacher) reads as a one-expert
    stack: one chunk, its teacher rows and exact decode."""
    from vqlab.fit import reselect
    rng = np.random.default_rng(0)
    name, out_d, in_d, k, dim, group = "m.layers.0.mlp.up_proj", 4, 8, 16, 2, 4
    codes = rng.integers(0, k, (out_d, in_d // dim)).astype(np.uint16)
    book = rng.standard_normal((k, dim)).astype(np.float32)
    scales = rng.uniform(0.5, 1.5, (out_d, in_d // group)).astype(np.float32)
    teacher = rng.standard_normal((out_d, in_d)).astype(np.float32)
    for d, t in ((tmp_path / "a", {f"{name}.codes": codes, f"{name}.codebook": book,
                                   f"{name}.vq_scales": scales}),
                 (tmp_path / "t", {f"{name}.weight": teacher})):
        d.mkdir()
        mx.save_safetensors(str(d / "model.safetensors"), {k_: mx.array(v) for k_, v in t.items()})
    data = refine_write.ModuleData(reselect.TensorIndex(str(tmp_path / "a")),
                                   reselect.TensorIndex(str(tmp_path / "t")), {}, name,
                                   {"experts": 1, "out": out_d, "in": in_d, "group": group})
    (c,) = refine_write.chunks(data.base.live, 1)
    t, b, _ = data.rows(c)
    np.testing.assert_array_equal(t, teacher)
    want = (book[codes.astype(np.int64)].reshape(out_d, -1, group) * scales[..., None])
    np.testing.assert_allclose(b, want.reshape(out_d, in_d), atol=1e-6)
