"""fit/reselect.py: per-expert Gram blocks (calibrate --per-expert) and their
use in apply. CPU only, synthetic tensors, no model."""
from __future__ import annotations

import contextlib
import gc
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mlx.utils import tree_flatten  # noqa: E402

from vqlab import config  # noqa: E402
from vqlab.core.box.device import default_device  # noqa: E402
from vqlab.family import model_loader  # noqa: E402
from vqlab.fit import reselect as R  # noqa: E402
from vqlab.selftest.synthetic_model import tiny_vq_hybrid_moe  # noqa: E402
from vqlab.util.fs import read_json, write_json  # noqa: E402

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


# ----------------------------------------------- calibrate --stream (F218)
POOL = [int(t) for t in np.random.default_rng(6).integers(0, 96, 40)]
CHUNK = 16     # 40 tokens: two whole pieces and a partial one
GATE0 = "language_model.model.layers.0.mlp.switch_mlp.gate_proj"


def _lazy_copy(model, d: Path, layers: int):
    """`model` saved and loaded back into an unevaluated skeleton, as
    load_artifact(lazy=True) holds an artifact: nothing read until evaluated."""
    d.mkdir()
    f = d / "model.safetensors"
    mx.save_safetensors(str(f), dict(tree_flatten(model.parameters())))
    lazy, _ = tiny_vq_hybrid_moe(layers=layers, materialize=False)
    lazy.load_weights(list(mx.load(str(f)).items()))
    return lazy


def _read_bank(d: Path) -> dict:
    return {p.name: {k: np.array(v) for k, v in mx.load(str(p)).items()}
            for p in sorted((d / R.GRAMS_DIR).iterdir())}


@pytest.mark.parametrize("per_expert", [False, True])
def test_streamed_capture_banks_the_resident_grams(tmp_path, per_expert):
    """4 layers: linear and full attention twice, every piece cache-free."""
    model, entries = tiny_vq_hybrid_moe(layers=4)
    lazy = _lazy_copy(model, tmp_path / "art", 4)
    want, got = tmp_path / "resident", tmp_path / "streamed"
    want.mkdir()
    got.mkdir()
    grams, counts = R._capture(model, POOL, per_expert=per_expert, chunk=CHUNK)
    rows = R._write_bank(want, grams, counts, per_expert=per_expert)
    assert R.stream_capture(lazy, POOL, got, per_expert=per_expert, chunk=CHUNK) == rows
    assert sorted(rows) == sorted(entries)
    a, b = _read_bank(want), _read_bank(got)
    assert a.keys() == b.keys() and len(a) == 12
    for name in a:
        assert a[name].keys() == b[name].keys()
        for k in a[name]:
            assert np.allclose(a[name][k], b[name][k], rtol=1e-5, atol=1e-6), (name, k)


def test_the_capture_chunk_changes_the_grams():
    """The equality above is not vacuous: pieces carry no state, so another
    chunk gives other Grams past the first layer."""
    model, _ = tiny_vq_hybrid_moe(layers=2)
    g16, _ = R._capture(model, POOL, per_expert=False, chunk=CHUNK)
    g40, _ = R._capture(model, POOL, per_expert=False, chunk=40)
    name = "language_model.model.layers.1.mlp.switch_mlp.gate_proj"
    assert not np.allclose(g16[name], g40[name], rtol=1e-4)


def _streamed_peak(d: Path, layers: int) -> tuple[int, int]:
    """(peak bytes over the lazy model during stream_capture, one layer's
    weight bytes)."""
    model, _ = tiny_vq_hybrid_moe(layers=layers)
    lazy = _lazy_copy(model, d / "art", layers)
    layer = sum(v.nbytes for _, v in
                tree_flatten(model.language_model.model.layers[0].parameters()))
    del model
    gc.collect()
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    R.stream_capture(lazy, POOL, d, per_expert=True, chunk=CHUNK)
    return mx.get_peak_memory() - base, layer


def test_streamed_peak_does_not_grow_with_the_layer_count(tmp_path):
    """Four times the layers: the streamed peak stays within one layer's
    weights of the shallow model's (a held module or a bank kept past its
    layer would add every extra layer's weights or Grams)."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    p2, layer = _streamed_peak(tmp_path / "a", 2)
    p8, _ = _streamed_peak(tmp_path / "b", 8)
    assert p8 - p2 < layer, (p2, p8, layer)


def test_the_streamed_host_bank_holds_one_layer(tmp_path, monkeypatch):
    """The host bank is written and emptied layer by layer: at every write
    it holds only the current layer's modules (3), and nothing at the end."""
    model, _ = tiny_vq_hybrid_moe(layers=4)
    lazy = _lazy_copy(model, tmp_path / "art", 4)
    hooked, write = R._hooked, R._write_module
    banks, held = [], []

    @contextlib.contextmanager
    def watched(m, *, per_expert):
        with hooked(m, per_expert=per_expert) as (grams, counts):
            banks.append(grams)
            yield grams, counts

    def counted(*args, **kw):
        held.append(len(banks[0]) + 1)      # the module being written was popped
        return write(*args, **kw)

    monkeypatch.setattr(R, "_hooked", watched)
    monkeypatch.setattr(R, "_write_module", counted)
    rows = R.stream_capture(lazy, POOL, tmp_path, per_expert=True, chunk=CHUNK)
    assert len(rows) == 12 and banks[0] == {}
    assert max(held) <= 3, held


def test_calibrate_stream_from_a_saved_pool(tmp_path, monkeypatch):
    model, entries = tiny_vq_hybrid_moe(layers=2)
    art = tmp_path / "artifact"
    held = _lazy_copy(model, art, 2)
    write_json(art / "config.json",
               {"model_type": "qwen3_5_moe", "vq_modules": entries})
    pool = tmp_path / "pool"
    pool.mkdir()
    R.write_pool(pool, POOL, str(art), 1234, 3)
    loads = []

    def fake_load(path, lazy=False):
        loads.append(lazy)
        return held, None

    monkeypatch.setattr(model_loader, "load_artifact", fake_load)
    monkeypatch.setattr(config, "require_storage", lambda _p: None)
    out = tmp_path / "bank"
    assert R.main(["calibrate", "--model", str(art), "--out", str(out), "--stream",
                   "--tokens", str(len(POOL)), "--capture-chunk", str(CHUNK),
                   "--tokens-from", str(pool / "tokens.npy")]) == 0
    assert loads == [True]                      # one lazy load, no resident one
    man = read_json(str(out / R.MANIFEST))
    assert man["capture"]["stream"] and man["modules"] == sorted(entries)
    assert man["rows"][GATE0] == len(POOL)      # pooled gate: each token once
    want = R._capture(model, POOL, per_expert=False, chunk=CHUNK)[0][GATE0]
    got = np.array(mx.load(str(R.bank_path(out, GATE0)))["gram"])
    assert np.allclose(got, want / len(POOL), rtol=1e-5, atol=1e-6)


def test_calibrate_stream_refuses_another_family(tmp_path):
    art = tmp_path / "artifact"
    art.mkdir()
    write_json(art / "config.json", {"model_type": "qwen4_exp", "vq_modules": {}})
    for dry in ([], ["--dry-run"]):         # a dry run refuses what the run would
        with pytest.raises(SystemExit, match="--stream walks"):
            R.main(["calibrate", "--model", str(art), "--out", str(tmp_path / "o"),
                    "--stream", *dry])


def test_calibrate_without_vq_modules_writes_nothing(tmp_path, monkeypatch):
    art = tmp_path / "artifact"
    art.mkdir()
    write_json(art / "config.json", {"model_type": "qwen3_5_moe", "vq_modules": {}})
    monkeypatch.setattr(config, "require_storage", lambda _p: None)
    with pytest.raises(SystemExit, match="no vq_modules"):
        R.main(["calibrate", "--model", str(art), "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()
