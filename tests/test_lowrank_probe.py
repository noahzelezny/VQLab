"""fit/lowrank_probe.py: the residual math on synthetic matrices and the
CLI end to end on a tiny written artifact + teacher."""
import argparse
import json

import mlx.core as mx
import numpy as np
import pytest

from vqlab.core.artifacts.codepack import pack_codes
from vqlab.fit import lowrank_probe as lp

pytestmark = pytest.mark.usefixtures("cpu")


def _lowrank_residual(m=48, n=32, rank=4, noise=1e-3, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((m, n)).astype(np.float32)
    r = rng.standard_normal((m, rank)) @ rng.standard_normal((rank, n))
    r = r.astype(np.float32)
    r += noise * rng.standard_normal((m, n)).astype(np.float32)
    return w, w - r


def test_correction_bytes():
    assert lp.correction_bytes(17408, 5120, 32) == (2 * 32 * 22528,
                                                    32 * 22528 // 8 + 2 * (22528 + 32))


def test_top_svd_is_exact_on_a_flat_spectrum():
    """A flat spectrum is where a randomized range finder is worst; the eigh
    path must match LAPACK's SVD, values and the rank-k reconstruction."""
    a = np.random.default_rng(1).standard_normal((60, 40)).astype(np.float32)
    u, s, vt = np.linalg.svd(a.astype(np.float64), full_matrices=False)
    for x in (a, a.T):
        f = lp.top_svd(x, 12)
        np.testing.assert_allclose(f.s, s[:12], rtol=1e-5)
    f = lp.top_svd(a, 12)
    np.testing.assert_allclose((f.u * f.s) @ f.vt, (u[:, :12] * s[:12]) @ vt[:12], atol=1e-4)


def test_top_svd_pads_past_the_rank():
    a = np.outer(np.arange(1, 6), np.arange(1, 4)).astype(np.float32)
    f = lp.top_svd(a, 4)
    assert f.u.shape == (5, 4) and f.vt.shape == (4, 3)
    np.testing.assert_allclose((f.u * f.s) @ f.vt, a, atol=1e-4)
    assert np.allclose(f.s[1:], 0, atol=1e-3)


def test_fp_correction_removes_a_lowrank_residual():
    w, w_vq = _lowrank_residual()
    base, rows = lp.probe_matrix(w, w_vq, [2, 4, 8])
    rel = {r.rank: r.rel_fp for r in rows}
    assert base["rel"] > 0.5
    assert rel[2] > rel[4] and rel[4] < 1e-3 * 5
    assert all(r.wrel_fp is None for r in rows)


def test_binary_ls_scales_beat_the_dual_svid_init():
    w, w_vq = _lowrank_residual(rank=8, noise=0.0)
    r = w - w_vq
    f = lp.top_svd(r, 8)
    for rotate in (0, 5):
        init = lp.dual_svid(f, 8, rotate)
        fit = lp.refit_scales(r, init)
        assert set(np.unique(fit.su)) <= {-1.0, 1.0}
        assert np.array_equal(fit.su, init.su) and np.array_equal(fit.sv, init.sv)
        assert np.linalg.norm(r - fit.dense()) < np.linalg.norm(r - init.dense())


def test_rotation_leaves_the_latent_product_unchanged():
    w, w_vq = _lowrank_residual(rank=6)
    f = lp.top_svd(w - w_vq, 6)
    up0, vp0 = lp.latent_factors(f, 6, 0)
    up5, vp5 = lp.latent_factors(f, 6, 5)
    assert not np.allclose(up0, up5)
    np.testing.assert_allclose(up5 @ vp5.T, up0 @ vp0.T, atol=1e-4)


def test_itq_rotation_is_orthogonal():
    x = np.random.default_rng(2).standard_normal((50, 6)).astype(np.float32)
    q = lp.itq_rotation(x, 4)
    assert np.allclose(q.T @ q, np.eye(6), atol=1e-5)


def test_weighted_identity_gram_equals_plain():
    w, w_vq = _lowrank_residual()
    _, rows = lp.probe_matrix(w, w_vq, [2], gram=np.eye(w.shape[1], dtype=np.float32))
    r = rows[0]
    assert r.wrel_fp == pytest.approx(r.rel_fp, rel=1e-3)
    assert r.wrel_binary == pytest.approx(r.rel_binary, rel=1e-3)
    assert r.wrel_fp_gopt <= r.wrel_fp + 1e-6


def test_weighted_columns_under_a_skewed_gram():
    w, w_vq = _lowrank_residual()
    n = w.shape[1]
    x = np.random.default_rng(4).standard_normal((200, n)) * np.linspace(0.1, 3, n)
    _, rows = lp.probe_matrix(w, w_vq, [1, 2], gram=(x.T @ x / 200).astype(np.float32))
    for r in rows:
        assert r.wrel_fp_gopt <= r.wrel_fp + 1e-6
        assert r.wrel_binary > 0
    assert rows[1].wrel_fp_gopt < rows[0].wrel_fp_gopt


def test_gram_factor_clips_and_refuses_a_wrong_side():
    g = np.diag([4.0, 1.0, -1e-9]).astype(np.float32)
    lf = lp.gram_factor(g, 3)
    np.testing.assert_allclose(lf @ lf.T, np.diag([4.0, 1.0, 0.0]), atol=1e-6)
    with pytest.raises(SystemExit, match="does not fit"):
        lp.gram_factor(g, 4)


def test_probed_modules():
    names = [f"lm.layers.{i}.mlp.{p}" for i in (0, 1, 10)
             for p in ("gate_proj", "down_proj")]
    assert lp.probed_modules(names, [1, 99], ["gate_proj"]) == [
        "lm.layers.1.mlp.gate_proj"]
    assert lp.probed_modules(names, [10, 0], ["down_proj"]) == [
        "lm.layers.10.mlp.down_proj", "lm.layers.0.mlp.down_proj"]


def test_default_layers_span_the_stack():
    assert lp.default_layers(64) == [0, 16, 32, 47, 63]
    assert lp.default_layers(40) == [0, 10, 20, 29, 39]
    assert lp.default_layers(3) == [0, 1, 2]


def test_layers_and_rotate_parsing():
    assert lp._layers("3,0-2,2") == [0, 1, 2, 3]
    with pytest.raises(argparse.ArgumentTypeError):
        lp._layers("a")
    with pytest.raises(argparse.ArgumentTypeError):
        lp._rotate("-1")


def test_ranks_parsing():
    assert lp._ranks("32,8,8,16") == [8, 16, 32]
    for bad in ("", ",", "0,8", "-4", "x"):
        with pytest.raises(argparse.ArgumentTypeError):
            lp._ranks(bad)


def test_report_summary_means_with_a_gram():
    w, w_vq = _lowrank_residual()
    g = np.eye(w.shape[1], dtype=np.float32) * 2
    recs = []
    for scale in (1.0, 3.0):
        base, rows = lp.probe_matrix(w, w_vq + (scale - 1) * 0.01, [2], gram=g)
        recs.append({"module": f"m{scale}", "shape": list(w.shape), **base,
                     "ranks": [r._asdict() for r in rows]})
    text = lp.report(recs)
    mean_w = np.mean([r["ranks"][0]["wrel_fp"] for r in recs])
    assert lp._pct(float(mean_w)) in text.split("SUMMARY")[1]
    assert f"weighted {lp._pct(float(np.mean([r['wrel'] for r in recs])))}" in \
        text.split("baseline mean")[1]


OUT_D, IN_D, DIM, GROUP, K = 8, 16, 2, 8, 16
MOD = "model.layers.0.mlp.gate_proj"


def _write_artifact(path, rng, experts=1, packed=False):
    """A one-module d=2, K=16, group 8 artifact (`experts` > 1: an expert
    stack; `packed`: 4-bit packed codes) -> its exact fp32 decode [E, OUT, IN],
    computed here independently of the probe."""
    path.mkdir()
    codes = rng.integers(0, K, (experts, OUT_D, IN_D // DIM)).astype(np.uint16)
    book = rng.standard_normal((K, DIM)).astype(np.float32)
    scales = rng.uniform(0.5, 1.5, (experts, OUT_D, IN_D // GROUP)).astype(np.float16)
    stored = codes
    pack_bits = 0
    if packed:
        stored, pack_bits = pack_codes(MOD, codes, K, always=True)
        stored = np.array(stored)
    entry = {"experts": experts, "out": OUT_D, "in": IN_D, "k": K, "dim": DIM,
             "group": GROUP, "pack_bits": pack_bits}
    key = "vq_modules" if experts > 1 else "vq_linear"
    (path / "config.json").write_text(json.dumps({"num_hidden_layers": 1, key: {MOD: entry}}))
    lead = slice(None) if experts > 1 else 0
    mx.save_safetensors(str(path / "model.safetensors"), {
        f"{MOD}.codes": mx.array(stored[lead]), f"{MOD}.codebook": mx.array(book),
        f"{MOD}.vq_scales": mx.array(scales[lead])})
    w = book[codes.astype(np.int64)].reshape(experts, OUT_D, -1, GROUP)
    return (w * scales.astype(np.float32)[..., None]).reshape(experts, OUT_D, IN_D)


def _write_teacher(path, w):
    path.mkdir()
    (path / "config.json").write_text("{}")
    mx.save_safetensors(str(path / "model.safetensors"),
                        {f"{MOD}.weight": mx.array(w if len(w) > 1 else w[0])})


def _rank1(rng, experts):
    return np.stack([np.outer(rng.standard_normal(OUT_D), rng.standard_normal(IN_D))
                     for _ in range(experts)]).astype(np.float32)


def _module_data(art, teacher):
    entry = lp.Artifact.open(art).vq_entries[MOD]
    return lp.module_data(lp.reselect.TensorIndex(str(art)),
                          lp.reselect.TensorIndex(str(teacher)), {}, teacher, MOD, entry)


@pytest.mark.parametrize("packed", [False, True])
def test_decode_is_exact(tmp_path, packed):
    w_vq = _write_artifact(tmp_path / "art", np.random.default_rng(1), packed=packed)
    _write_teacher(tmp_path / "t", w_vq + 1)
    data = _module_data(tmp_path / "art", tmp_path / "t")
    t, b, _ = data.rows(lp.chunks(data.base.live, 1)[0])
    np.testing.assert_allclose(b, w_vq[0], atol=1e-6)
    np.testing.assert_allclose(t, w_vq[0] + 1, atol=1e-6)


def test_expert_stack_is_probed_per_expert(tmp_path):
    """Each expert gets its own rank-1 residual, so rank 1 removes every one
    (a pooled correction could not); the stack aggregates its experts."""
    rng = np.random.default_rng(6)
    w_vq = _write_artifact(tmp_path / "art", rng, experts=3)
    _write_teacher(tmp_path / "t", w_vq + _rank1(rng, 3))
    data = _module_data(tmp_path / "art", tmp_path / "t")
    rec = lp.probe_module(data, [1, 2], 0, None)
    assert rec["experts"] == rec["experts_probed"] == 3
    assert rec["ranks"][0]["rel_fp"] < 1e-4
    assert all(e["ranks"][0]["rel_fp"] < 1e-4 for e in rec["per_expert"])
    assert rec["ranks"][0]["bytes_fp16"] == 3 * lp.correction_bytes(OUT_D, IN_D, 1)[0]
    assert "3/3 experts probed" in lp.report([rec])


def test_teacher_missing_the_module_refuses_for_this_command(tmp_path):
    _write_artifact(tmp_path / "art", np.random.default_rng(1))
    (tmp_path / "t").mkdir()
    mx.save_safetensors(str(tmp_path / "t" / "model.safetensors"),
                        {"other.weight": mx.zeros((2,))})
    with pytest.raises(SystemExit, match="lowrank-probe: teacher"):
        _module_data(tmp_path / "art", tmp_path / "t")


def test_teacher_of_the_wrong_shape_refuses(tmp_path):
    _write_artifact(tmp_path / "art", np.random.default_rng(1))
    _write_teacher(tmp_path / "t", np.zeros((1, OUT_D + 1, IN_D), np.float32))
    with pytest.raises(SystemExit, match="does not match the artifact"):
        _module_data(tmp_path / "art", tmp_path / "t")


def test_a_module_with_no_live_rows_is_skipped(tmp_path):
    w_vq = _write_artifact(tmp_path / "art", np.random.default_rng(1))
    _write_teacher(tmp_path / "t", w_vq)
    data = _module_data(tmp_path / "art", tmp_path / "t")
    data.base.live[:] = False
    assert lp.probe_module(data, [1], 0, None) is None


def test_cli_refuses_a_staged_artifact(tmp_path):
    art = tmp_path / "art"
    _write_artifact(art, np.random.default_rng(1))
    cfg = json.loads((art / "config.json").read_text())
    (art / "config.json").write_text(json.dumps({**cfg, "vq_stages": {"modules": {}}}))
    with pytest.raises(SystemExit, match="vq_stages"):
        lp.main(["--artifact", str(art), "--teacher", str(art), "--ranks", "1"])


def test_main_restores_the_default_device(tmp_path):
    """main runs on the CPU and hands the caller's device back, even on a refusal."""
    before = mx.default_device()
    mx.set_default_device(mx.gpu)       # a marker only: nothing is evaluated on it
    try:
        test_cli_refuses_a_staged_artifact(tmp_path)
        assert mx.default_device() == mx.gpu
    finally:
        mx.set_default_device(before)


def test_cli_refuses_a_rank_above_the_module(tmp_path):
    _write_artifact(tmp_path / "art", np.random.default_rng(1))
    with pytest.raises(SystemExit, match="exceeds min"):
        lp.main(["--artifact", str(tmp_path / "art"), "--teacher", str(tmp_path / "art"),
                 "--ranks", "9"])


def test_cli_end_to_end(tmp_path, capsys):
    """Teacher = decoded + a rank-1 residual, so rank 1 removes it; --layers
    left to its default (the config's one layer); ranks recorded sorted."""
    rng = np.random.default_rng(3)
    art, teacher = tmp_path / "art", tmp_path / "teacher"
    w_vq = _write_artifact(art, rng, packed=True)
    _write_teacher(teacher, w_vq + _rank1(rng, 1))
    out = tmp_path / "res.json"
    assert lp.main(["--artifact", str(art), "--teacher", str(teacher),
                    "--projs", "gate_proj", "--ranks", "2,1", "--out", str(out)]) == 0
    assert "per-module MEAN" in capsys.readouterr().out
    res = json.loads(out.read_text())
    assert res["ranks"] == [1, 2]
    rec = res["modules"][0]
    assert rec["rel"] > 0.1 and rec["ranks"][0]["rel_fp"] < 1e-4


def test_cli_with_grams(tmp_path, capsys):
    """--grams through main: the weighted columns appear, an identity-scaled
    Gram's weighted residual equals the plain one."""
    rng = np.random.default_rng(8)
    art, teacher, bank = tmp_path / "art", tmp_path / "teacher", tmp_path / "bank"
    w_vq = _write_artifact(art, rng, experts=2)
    _write_teacher(teacher, w_vq + _rank1(rng, 2) + 0.01 * rng.standard_normal(w_vq.shape))
    lp.reselect.bank_path(bank, MOD).parent.mkdir(parents=True)
    mx.save_safetensors(str(lp.reselect.bank_path(bank, MOD)),
                        {"gram": mx.array(np.eye(IN_D, dtype=np.float32) * 3)})
    out = tmp_path / "res.json"
    assert lp.main(["--artifact", str(art), "--teacher", str(teacher), "--ranks", "1",
                    "--grams", str(bank), "--out", str(out)]) == 0
    assert "weighted" in capsys.readouterr().out
    rec = json.loads(out.read_text())["modules"][0]
    r = rec["ranks"][0]
    assert rec["wrel"] == pytest.approx(rec["rel"], rel=1e-4)
    assert r["wrel_fp"] == pytest.approx(r["rel_fp"], rel=1e-3)
    assert r["wrel_binary"] == pytest.approx(r["rel_binary"], rel=1e-3)
