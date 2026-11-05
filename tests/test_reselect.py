"""fit/reselect.py: per-expert Gram blocks (calibrate --per-expert) and their
use in apply. CPU only, synthetic tensors, no model."""
from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from vqlab.core.box.device import default_device  # noqa: E402
from vqlab.fit import reselect as R  # noqa: E402

E, IN, D, K, OUT = 3, 16, 4, 8, 5
NSUB = IN // D


@pytest.fixture(autouse=True)
def _cpu():
    with default_device("cpu"):
        yield


def _bank(X, idx):
    """Accumulate as calibrate's hook does (in two calls, as two capture
    chunks would), check the row counts, return the banked tensors."""
    acc = mx.zeros((E, NSUB, D, D), dtype=mx.float32)
    rows = mx.zeros((E,), dtype=mx.int32)
    half = len(X) // 2
    for sl in (slice(0, half), slice(half, None)):
        acc, rows = R.accumulate_expert_blocks(acc, rows, mx.array(X[sl]),
                                               mx.array(idx[sl]), D)
    assert np.array_equal(np.array(rows), np.bincount(idx, minlength=E))
    return R.expert_bank(np.array(acc), np.array(rows))


def test_routed_rows_matches_the_runtime_broadcast():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3, 1, 1, IN)).astype(np.float32)   # gate/up, unsorted
    ind = rng.integers(0, E, (2, 3, 2))
    X, idx = R.routed_rows(mx.array(x), mx.array(ind))
    assert X.shape == (12, IN) and np.array_equal(np.array(idx), ind.reshape(-1))
    assert np.allclose(np.array(X)[1], x[0, 0, 0, 0])   # token repeated per expert


def test_routed_rows_sorted_path():
    """mlx-lm's SwitchGLU sorts once indices.size >= 64: x [N, 1, IN], indices [N]."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal((12, 1, IN)).astype(np.float32)
    ind = np.sort(rng.integers(0, E, 12))
    X, idx = R.routed_rows(mx.array(x), mx.array(ind))
    assert np.array_equal(np.array(X), x[:, 0]) and np.array_equal(np.array(idx), ind)


def test_one_expert_blocks_equal_pooled_blocks():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((2200, IN)).astype(np.float32)   # > OUTER_ROWS: chunked
    idx = np.full(len(X), 2)
    bank = _bank(X, idx)
    pooled = R.gram_blocks(X.T @ X / len(X), D)
    assert np.allclose(bank["expert_blocks"][2], pooled, rtol=1e-4, atol=1e-4)
    assert np.allclose(bank["blocks"], pooled, rtol=1e-4, atol=1e-4)
    assert not bank["expert_blocks"][0].any()


def test_row_weighted_expert_blocks_sum_to_pooled():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((700, IN)).astype(np.float32)
    idx = rng.integers(0, E, len(X))
    rows = np.bincount(idx, minlength=E)
    bank = _bank(X, idx)
    weighted = np.einsum("e,ejab->jab", rows, bank["expert_blocks"]) / rows.sum()
    pooled = R.gram_blocks(X.T @ X / len(X), D)
    assert np.allclose(weighted, pooled, rtol=1e-4, atol=1e-4)
    for e in range(E):
        Xe = X[idx == e]
        own = R.gram_blocks(Xe.T @ Xe / len(Xe), D)
        assert np.allclose(bank["expert_blocks"][e], own, rtol=1e-4, atol=1e-4)


def test_expert_below_min_rows_falls_back_to_pooled():
    rng = np.random.default_rng(3)
    eb = rng.standard_normal((E, NSUB, D, D)).astype(np.float32)
    pooled = rng.standard_normal((NSUB, D, D)).astype(np.float32)
    tensors = {"expert_blocks": eb, "expert_rows": np.array([100, 10, 64]),
               "blocks": pooled}
    got, n_fallback = R.bank_blocks(tensors, D, min_rows=64)
    assert n_fallback == 1
    assert np.array_equal(got[1], pooled) and np.array_equal(got[[0, 2]], eb[[0, 2]])
    tensors["expert_rows"] = np.array([0, 100, 100])
    got, n_fallback = R.bank_blocks(tensors, D, min_rows=0)
    assert n_fallback == 1 and np.array_equal(got[0], pooled)
    with pytest.raises(SystemExit):
        R.main(["apply", "--artifact", "a", "--grams", "g", "--target", "t",
                "--out", "o", "--min-rows", "0"])
    G = rng.standard_normal((IN, IN)).astype(np.float32)
    assert R.bank_blocks({"gram": G}, D, 64)[1] == 0


def _brute_force(Wn, cb, blocks):
    """Every (row, subvector), every code: the per-expert argmin, enumerated."""
    per = Wn.shape[0] // blocks.shape[0]
    out = np.empty((Wn.shape[0], NSUB), dtype=np.int64)
    for r in range(Wn.shape[0]):
        for j in range(NSUB):
            G = blocks[r // per, j].astype(np.float64)
            e = Wn[r, j * D:(j + 1) * D].astype(np.float64) - cb.astype(np.float64)
            out[r, j] = int(np.argmin(np.einsum("kd,de,ke->k", e, G, e)))
    return out


def test_per_expert_reselect_equals_brute_force():
    rng = np.random.default_rng(4)
    Wn = rng.standard_normal((E * OUT, IN)).astype(np.float32)
    cb = rng.standard_normal((K, D)).astype(np.float32)
    A = rng.standard_normal((E, NSUB, D, D)).astype(np.float32)
    A[..., 0] *= 6.0                                  # anisotropic, distinct per expert
    blocks = np.einsum("ejab,ejcb->ejac", A, A)
    want = _brute_force(Wn, cb, blocks)
    got = R.reselect_codes(Wn, cb, blocks, rows_per_chunk=2 * OUT)
    assert np.array_equal(got, want)
    pooled = R.reselect_codes(Wn, cb, blocks[0])
    assert np.array_equal(pooled, _brute_force(Wn, cb, blocks[[0, 0, 0]]))
    err = R.blockdiag_error(Wn, want, cb, blocks)
    assert err.shape == (E * OUT,)
    assert np.all(err <= R.blockdiag_error(Wn, pooled, cb, blocks) + 1e-4)


def test_a_saved_pool_is_reused_only_from_its_own_model(tmp_path):
    model, other = tmp_path / "art", tmp_path / "other"
    model.mkdir()
    other.mkdir()
    rec = R.write_pool(tmp_path, list(range(10)), str(model), 1234, 7)
    f = tmp_path / "tokens.npy"
    assert rec["tokens"] == 10 and rec["seed"] == 1234
    assert R.load_pool(f, 4, str(model)) == ([0, 1, 2, 3], rec)
    assert R.load_pool(f, 10, str(model))[0] == list(range(10))
    with pytest.raises(SystemExit, match="fewer than --tokens 11"):
        R.load_pool(f, 11, str(model))
    with pytest.raises(SystemExit, match="was generated by"):
        R.load_pool(f, 4, str(other))
    np.save(f, np.arange(10, 20, dtype=np.int64))     # swapped beside a stale record
    with pytest.raises(SystemExit, match="does not match"):
        R.load_pool(f, 4, str(model))
    (tmp_path / R.POOL_RECORD).unlink()
    with pytest.raises(SystemExit, match=r"no pool\.json"):
        R.load_pool(f, 4, str(model))
