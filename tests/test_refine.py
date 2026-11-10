"""fit/refine.py: graduated refinement stages on a frozen base (CPU, synthetic sample)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from vqlab.fit import refine as R

G = 64


def _geo(k: int, dim: int, bits: int) -> dict:
    return {"experts": 4, "out": 8, "in": 128, "k": k, "dim": dim, "group": G,
            "pack_bits": bits}


def _write_sample(tmp_path, *, bad_scales: bool = False):
    """A two-expert module whose base error follows its own group scales."""
    rng = np.random.default_rng(7)
    shape = (2, 8, 128)
    teacher = (0.02 * rng.standard_normal(shape)).astype(np.float16)
    scales = (0.005 * (1 + rng.random((2, 8, 2)))).astype(np.float32)
    noise = rng.standard_normal(shape) * np.repeat(scales, G, axis=2)
    live = np.ones((2, 8), bool)
    live[1, 3] = False
    arrays = {
        "M.teacher": teacher,
        "M.w22": (teacher + noise).astype(np.float16),
        "M.w35": (teacher + 0.4 * noise).astype(np.float16),
        "M.live": live,
        "M.codebook22": np.zeros((16, 8), np.float32),
        "M.scales22": scales[..., :1] if bad_scales else scales,
    }
    np.savez(tmp_path / "s.npz", **arrays)
    meta = {"modules": {"M": {"geo22": _geo(16384, 8, 14), "geo35": _geo(2048, 4, 11)}}}
    (tmp_path / "s.json").write_text(json.dumps(meta))
    return tmp_path / "s.npz", tmp_path / "s.json"


@pytest.fixture(scope="module")
def cb():
    return R.universal_codebook(1234)


@pytest.fixture
def mod(tmp_path):
    return R.load_sample(*_write_sample(tmp_path))[0]


def _s1_stage(r, cb):
    """The S1 arm's stage, an independent reimplementation of its arithmetic."""
    rg = r.reshape(r.shape[0], -1, G)
    s = np.sqrt((rg ** 2).mean(-1, keepdims=True)) + 1e-12
    s = s.astype(np.float16).astype(np.float32)
    v = (rg / s).reshape(-1, 4)
    out = cb[((v[:, None, :] - cb[None]) ** 2).sum(-1).argmin(1)]
    return (out.reshape(rg.shape) * s).reshape(r.shape)


def test_greedy_stored_reproduces_s1(mod, cb):
    row = R.run_arm(mod, cb, stages=2, scales=R.Scales.STORED, method=R.Method.GREEDY)
    r, rec, nw = mod.teacher - mod.base, np.zeros_like(mod.teacher), np.linalg.norm(mod.teacher)
    for k in (1, 2):
        st = _s1_stage(r, cb)
        rec, r = rec + st, r - st
        s1 = np.linalg.norm(mod.teacher - (mod.base + rec)) / nw
        assert row.err[k] == pytest.approx(float(s1), rel=1e-5)
    assert row.err[2] < row.err[1] < row.err[0]


@pytest.mark.parametrize("scales", list(R.Scales))
def test_joint_never_worse_than_greedy(mod, cb, scales):
    """Joint keeps the best nested objective from the greedy start, so the
    objective never rises; at the deepest stage it is no worse either."""
    res = mod.teacher - mod.base
    kw = {"stages": 3, "scales": scales, "group": G}
    greedy = R.fit_stages(res, mod.base_scales, cb, method=R.Method.GREEDY, **kw)
    joint = R.fit_stages(res, mod.base_scales, cb, method=R.Method.JOINT, **kw)
    w = [1.0] * 3
    assert R.nested_objective(res, joint, w) <= R.nested_objective(res, greedy, w)
    deep = [R.rel_err(mod.teacher, mod.base + f.prefix(3)) for f in (greedy, joint)]
    assert deep[1] <= deep[0] + 1e-9


def test_derived_scales_cost_zero_bytes_per_weight(mod, cb):
    assert R.stage_bits(R.Scales.DERIVED, G) == (1.0, 0.0)
    assert R.stage_bits(R.Scales.STORED, G) == (1.0, 0.25)
    row = R.run_arm(mod, cb, stages=2, scales=R.Scales.DERIVED, method=R.Method.GREEDY)
    assert row.bits[1] - row.bits[0] == pytest.approx(1.0)
    assert row.fixed_bytes == 2 * R.ALPHA_BYTES and len(row.alphas) == 2


def test_seeded_and_deterministic(mod):
    a, b = R.universal_codebook(1234), R.universal_codebook(1234)
    assert np.array_equal(a, b) and not np.array_equal(a, R.universal_codebook(1))
    rows = [R.run_arm(mod, a, stages=2, scales=R.Scales.DERIVED, method=R.Method.JOINT)
            for _ in range(2)]
    assert rows[0] == rows[1]


def test_refuses_mismatched_shapes(tmp_path):
    with pytest.raises(R.RefineError, match="scales22"):
        R.load_sample(*_write_sample(tmp_path, bad_scales=True))


def test_matched_bytes_interpolation():
    pts = [(2.0, 0.4), (3.0, 0.2), (4.0, 0.1)]
    assert R.bits_to_reach(pts, 0.2) == (pytest.approx(3.0), False)
    assert R.err_at_bits(pts, 3.5)[0] == pytest.approx(0.2 * 0.5 ** 0.5)
    assert R.bits_to_reach(pts, 0.05) == (pytest.approx(5.0), True)
    flat = [(2.0, 0.4), (3.0, 0.2), (4.0, 0.2)]
    assert R.bits_to_reach(flat, 0.2) == (pytest.approx(3.0), False)
    assert R.bits_to_reach(flat, 0.1) == (pytest.approx(4.0), True)   # last falling segment
    b, extrap = R.bits_to_reach([(2.0, 0.4), (3.0, 0.4)], 0.1)
    assert extrap and np.isnan(b)


def test_geometry_without_pack_bits_prices_byte_aligned_codes():
    geo = R.Geometry.from_json({"experts": 1, "out": 256, "in": 256, "k": 256, "dim": 4,
                                "group": 64})
    assert geo.pack_bits == 0
    assert geo.bits_per_weight() == pytest.approx(8 / 4 + 16 / 64 + 256 * 4 * 16 / 65536)


def test_cli_refuses_unknown_modules_and_bad_weights(tmp_path):
    npz, _ = _write_sample(tmp_path)
    base = ["--sample", str(npz), "--out", str(tmp_path / "r.json")]
    with pytest.raises(SystemExit, match="not in the sample"):
        R.main([*base, "--modules", "M,nope"])
    with pytest.raises(SystemExit, match="weights"):
        R.main([*base, "--weights", "1,1,1"])


def test_cli_writes_report(tmp_path):
    npz, _ = _write_sample(tmp_path)
    out = tmp_path / "r.json"
    assert R.main(["--sample", str(npz), "--out", str(out), "--sweeps", "2"]) == 0
    rep = json.loads(out.read_text())
    assert {r["arm"] for r in rep["rows"]} == {"greedy/derived", "greedy/stored",
                                               "joint/derived", "joint/stored"}
    assert "not KL" in rep["note"]
