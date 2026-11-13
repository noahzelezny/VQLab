"""fit/reselect.py: per-expert Gram blocks (calibrate --per-expert) and their
use in apply. CPU only, synthetic tensors, no model."""
from __future__ import annotations

import argparse
import contextlib
import gc
import warnings
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mlx import nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from vqlab import config  # noqa: E402
from vqlab.core.artifacts.artifact import write_index  # noqa: E402
from vqlab.core.box.device import default_device  # noqa: E402
from vqlab.family import model_loader  # noqa: E402
from vqlab.fit import reselect as R  # noqa: E402
from vqlab.runtime import vq_pack  # noqa: E402
from vqlab.runtime import vq_switch as VS  # noqa: E402
from vqlab.selftest.synthetic_model import tiny_vq_hybrid_moe  # noqa: E402
from vqlab.skipzero import skipzero_load, sz_pack  # noqa: E402
from vqlab.util.fs import PARTIAL, read_json, write_json  # noqa: E402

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


# ------------------------------------------------------------- skip-zero
SZ = "model.layers.0.mlp.switch_mlp.gate_proj"
SZ_E, SZ_OUT, SZ_IN, SZ_GROUP, SZ_K = 3, 8, 64, 32, 16
SZ_BITS = vq_pack.bits_for_k(SZ_K)


def _stub_switch(module):
    """`module` re-classed as a VQSwitchLinear whose call returns zeros: the
    hook's own work is under test, and the row-table kernels need a GPU."""
    class Stub(VS.VQSwitchLinear):
        def __call__(self, x, indices, sorted_indices=False):
            return mx.zeros((1,))
    Stub.__name__ = R.MODULE_CLASS
    module.__class__ = Stub
    return module


def _sz_plain_pair(tmp_path):
    """(plain artifact, its sz-pack copy, teacher dir, live mask): a packed d4
    expert stack whose teacher has whole dead rows (expert 1 wholly dead),
    stored as the build stores them (scale 0 on a dead row, so sz-pack drops
    it), packed to skip-zero by the runtime's own packer."""
    rng = np.random.default_rng(7)
    W = rng.standard_normal((SZ_E, SZ_OUT, SZ_IN)).astype(np.float32)
    live = rng.random((SZ_E, SZ_OUT)) > 0.4
    live[1], live[2, 0] = False, True
    W[~live] = 0
    Wn, scl = R.normalize(W, SZ_GROUP)
    scl[~live] = 0
    cb = rng.standard_normal((SZ_K, D)).astype(np.float32)
    nsub = SZ_IN // D
    km = np.argmin(((Wn.reshape(-1, nsub, 1, D) - cb) ** 2).sum(-1), -1)
    km[~live.reshape(-1)] = 0
    plain, tgt = tmp_path / "plain", tmp_path / "teacher"
    plain.mkdir()
    tgt.mkdir()
    write_json(plain / "config.json", {"model_type": "synthetic", "vq_modules": {SZ: {
        "experts": SZ_E, "out": SZ_OUT, "in": SZ_IN, "k": SZ_K, "dim": D,
        "group": SZ_GROUP, "pack_bits": SZ_BITS}}})
    (plain / "model.py").write_text("# synthetic\n")
    tensors = {SZ + ".codes": mx.array(vq_pack.pack(km.reshape(SZ_E, SZ_OUT, nsub), SZ_BITS)),
               SZ + ".codebook": mx.array(cb).astype(mx.float16),
               SZ + ".vq_scales": mx.array(scl).astype(mx.float16)}
    mx.save_safetensors(str(plain / "model.safetensors"), tensors)
    write_index(plain, dict.fromkeys(tensors, "model.safetensors"))
    write_json(tgt / "config.json", {"model_type": "synthetic"})
    mx.save_safetensors(str(tgt / "model.safetensors"), {SZ + ".weight": mx.array(W)})
    sz = tmp_path / "sz"
    assert sz_pack.main([str(plain), "--out", str(sz), "--allow-any-out"]) == 0
    return plain, sz, tgt, live


def _sz_bank(tmp_path, per_expert):
    rng = np.random.default_rng(8)
    A = rng.standard_normal((SZ_IN, SZ_IN)).astype(np.float32)
    A[:, ::D] *= 8.0
    G = A.T @ A / SZ_IN
    bank = tmp_path / ("bank_e" if per_expert else "bank_p")
    (bank / R.GRAMS_DIR).mkdir(parents=True)
    if per_expert:      # a distinct Gram per expert, every one above min_rows
        own = np.stack([R.gram_blocks(G * (1 + e) + np.diag(np.arange(SZ_IN) * e), D)
                        for e in range(SZ_E)]).astype(np.float32)
        tensors = {"expert_blocks": own, "expert_rows": np.full(SZ_E, 10 * R.MIN_ROWS),
                   "blocks": R.gram_blocks(G, D)}
    else:
        tensors = {"gram": G}
    mx.save_safetensors(str(R.bank_path(bank, SZ)), {k: mx.array(v) for k, v in tensors.items()})
    write_json(bank / R.MANIFEST, {"schema": R.SCHEMA, "modules": [SZ], "seed": 1234,
                                   "tokens": 0, "model": "synthetic"})
    return bank


def _tensors(d: Path) -> dict:
    return {k: v for f in sorted(d.glob("*.safetensors")) for k, v in mx.load(str(f)).items()}


def _unpack_rows(codes) -> np.ndarray:
    return R.unpack_rows(np.array(codes), SZ_IN // D, SZ_BITS)


@pytest.mark.parametrize("per_expert", [False, True])
@pytest.mark.parametrize("scales", ["recompute", "keep"])
def test_apply_on_skipzero_equals_plain_on_live_rows(tmp_path, per_expert, scales):
    """The skip-zero result maps onto the plain result row for row: its live
    rows' codes and scales are the plain ones, read both through the stored
    compact order and through the shipped loader's row table."""
    plain, sz, tgt, live = _sz_plain_pair(tmp_path)
    bank = _sz_bank(tmp_path, per_expert)
    outs = {}
    for tag, art in (("plain", plain), ("sz", sz)):
        outs[tag] = tmp_path / f"out_{tag}"
        with warnings.catch_warnings():
            warnings.simplefilter("error")      # no 0/0 on a dead row's shipped scale
            assert R.main(["apply", "--artifact", str(art), "--grams", str(bank),
                           "--target", str(tgt), "--out", str(outs[tag]), "--device", "cpu",
                           "--scales", scales, "--allow-any-out"]) == 0
        r = read_json(outs[tag] / "reselect_report.json")[SZ]
        assert all(np.isfinite(r[k]) for k in
                   ("J_train_base_codes", "J_train_new", "J_train_gain", "changed_frac")), r
    p, s, s0 = _tensors(outs["plain"]), _tensors(outs["sz"]), _tensors(sz)
    lf = live.reshape(-1)
    sc = _unpack_rows(s[SZ + ".sz_codes"])
    assert sc.shape[0] == lf.sum()
    assert np.array_equal(sc, _unpack_rows(p[SZ + ".codes"])[lf])
    ps = np.array(p[SZ + ".vq_scales"]).reshape(-1, SZ_IN // SZ_GROUP)
    assert np.array_equal(np.array(s[SZ + ".sz_scales"]), ps[lf])
    for leaf in ("sz_rowmask", "sz_shape", "codebook"):
        assert np.array(s[SZ + "." + leaf]).tobytes() == np.array(s0[SZ + "." + leaf]).tobytes()
    assert SZ + ".codes" not in s and SZ + ".vq_scales" not in s
    if scales == "keep":
        assert np.array_equal(np.array(s[SZ + ".sz_scales"]), np.array(s0[SZ + ".sz_scales"]))
    rep = read_json(outs["sz"] / "reselect_report.json")[SZ]
    assert rep["skipzero"] and rep["rows"] == lf.sum()

    # the shipped loader (skipzero_weights -> skipzero_row_table, what the
    # bundle's model.py runs) maps every live (expert, row) to the plain
    # result's codes and names the true geometry and the dead rows. The
    # forward below goes through the stage-1 expansion shim (the row-table
    # kernels need a GPU), so it checks the same mapping, not those kernels.
    cfg_sz = read_json(outs["sz"] / "config.json")["vq_skipzero"]["modules"]
    rt = VS.skipzero_weights(dict(s), cfg_sz)
    m = VS.VQSwitchLinear(rt[SZ + ".codes"], rt[SZ + ".codebook"], rt[SZ + ".vq_scales"],
                          group_size=SZ_GROUP, pack_bits=SZ_BITS, in_features=SZ_IN,
                          row_table=rt[SZ + ".row_table"])
    assert (m.num_experts, m.output_dims, m.input_dims) == (SZ_E, SZ_OUT, SZ_IN)
    tbl = np.array(m.row_table)
    assert np.array_equal(tbl < 0, ~live)
    assert np.array_equal(_unpack_rows(np.array(rt[SZ + ".codes"])[tbl[live]]),
                          _unpack_rows(p[SZ + ".codes"])[lf])
    ex = skipzero_load.expand_weights(dict(s))
    pz_codes, pz_scales = np.array(p[SZ + ".codes"]), np.array(p[SZ + ".vq_scales"])
    pz_codes[~live], pz_scales[~live] = 0, 0
    x = mx.array(np.random.default_rng(9).standard_normal((4, 1, 1, SZ_IN)).astype(np.float16))
    idx = mx.array(np.array([[0, 2], [1, 2], [2, 0], [1, 0]], dtype=np.uint32))
    ys = [np.array(VS.VQSwitchLinear(mx.array(c), s[SZ + ".codebook"], mx.array(v),
                                     group_size=SZ_GROUP, pack_bits=SZ_BITS,
                                     in_features=SZ_IN)(x, idx))
          for c, v in ((ex[SZ + ".codes"], ex[SZ + ".vq_scales"]), (pz_codes, pz_scales))]
    assert np.array_equal(ys[0], ys[1]) and ys[0].any()
    assert not ys[0].reshape(4, 2, -1)[1, 0].any()     # token 1's slot on dead expert 1


@pytest.mark.parametrize("skipzero", [False, True])
def test_per_expert_hook_takes_the_runtime_expert_count(skipzero):
    """F218: codes.shape[0] is the live-row count on a skip-zero module, so the
    per-expert bank is sized by the runtime's num_experts, packed or skip-zero."""
    nE, nO, nI = 4, 32, 64
    nsub = nI // D
    codes = vq_pack.pack(np.zeros((nE, nO, nsub), np.uint32), SZ_BITS)
    scales = np.ones((nE, nO, nI // 32), np.float16)
    kw = {"group_size": 32, "pack_bits": SZ_BITS, "in_features": nI}
    if skipzero:
        live = np.zeros((nE, nO), bool)
        live[:, :3] = True                          # 12 live rows over 4 experts
        tbl = np.full((nE, nO), -1, np.int32)
        tbl[live] = np.arange(live.sum())
        mod = VS.VQSwitchLinear(mx.array(codes[live]), mx.zeros((SZ_K, D)),
                                mx.array(scales[live]), row_table=mx.array(tbl), **kw)
        assert mod.codes.shape[0] == 12
    else:
        mod = VS.VQSwitchLinear(mx.array(codes), mx.zeros((SZ_K, D)), mx.array(scales), **kw)
    holder = nn.Module()
    holder.sw = _stub_switch(mod)
    x = mx.ones((5, 1, 1, nI))
    with R._hooked(holder, per_expert=True) as (grams, counts):
        holder.sw(x, mx.array(np.array([[0, 3]] * 5, dtype=np.uint32)))
        assert grams["sw"].shape == (nE, nsub, D, D)
        assert counts["sw"].tolist() == [5, 0, 0, 5]
        with pytest.raises(AssertionError):
            holder.sw(x, mx.array(np.full((5, 2), nE, np.uint32)))


class _DictIndex:
    """TensorIndex's has/get over an in-memory dict."""

    def __init__(self, d):
        self.d = d

    def has(self, k):
        return k in self.d

    def get(self, k):
        return self.d[k]


def test_a_wholly_dead_skipzero_module_is_left_as_shipped():
    wpr = SZ_IN // D * SZ_BITS // 32
    tensors = {SZ + ".codebook": mx.zeros((SZ_K, D), dtype=mx.float16),
               SZ + ".sz_shape": mx.array(np.array([SZ_E, SZ_OUT, wpr, SZ_IN // SZ_GROUP],
                                                   np.int32)),
               SZ + ".sz_rowmask": mx.zeros((SZ_E, SZ_OUT // 8), dtype=mx.uint8),
               SZ + ".sz_codes": mx.zeros((0, wpr), dtype=mx.uint32),
               SZ + ".sz_scales": mx.zeros((0, SZ_IN // SZ_GROUP), dtype=mx.float16)}
    args = argparse.Namespace(scales="recompute", grams="unused", min_rows=1, row_chunk=1)
    W = np.zeros((SZ_E, SZ_OUT, SZ_IN), np.float32)
    out, r = R._reselect_module(args, _DictIndex(tensors), {SZ: {"group": SZ_GROUP}}, SZ, W)
    assert out[SZ + ".sz_codes"] is tensors[SZ + ".sz_codes"]
    assert out[SZ + ".sz_scales"] is tensors[SZ + ".sz_scales"]
    assert r["rows"] == 0 and r["J_train_gain"] == 0.0 and r["changed_frac"] == 0.0


def test_a_fused_hf_teacher_reads_as_mlx_lm_sanitizes_it():
    """The fallback for a Hugging Face teacher equals mlx-lm's own
    qwen3_5_moe sanitize on the same tensors (the path a teacher loaded
    through mlx-lm takes)."""
    import types

    import mlx.core as mx
    from mlx_lm.models import qwen3_5_moe

    E, inter, H = 3, 4, 5
    gu = mx.array(np.arange(E * 2 * inter * H, dtype=np.float32).reshape(E, 2 * inter, H))
    dn = mx.array(np.arange(E * H * inter, dtype=np.float32).reshape(E, H, inter) + 1000)
    raw = {"model.language_model.layers.0.mlp.experts.gate_up_proj": gu,
           "model.language_model.layers.0.mlp.experts.down_proj": dn}

    class Ix:
        def has(self, k):
            return k in raw

        def get(self, k):
            return raw[k]
    stub = types.SimpleNamespace(language_model=types.SimpleNamespace(
        args=types.SimpleNamespace(num_hidden_layers=1), sanitize=lambda w: w))
    want = qwen3_5_moe.Model.sanitize(stub, dict(raw))
    for proj in ("gate_proj", "up_proj", "down_proj"):
        n = f"language_model.model.layers.0.mlp.switch_mlp.{proj}"
        got = R._fused_expert_weight(Ix(), n)
        assert mx.array_equal(got, want[n + ".weight"]).item(), proj
    absent = "language_model.model.layers.1.mlp.switch_mlp.up_proj"
    assert R._fused_expert_weight(Ix(), absent) is None


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("live_frac", [0.0, 0.6, 1.0])
def test_full_scales_equals_the_skipzero_shim_expansion(dtype, live_frac):
    """BaseRows.full_scales over a random rowmask (padding bits set past
    OUT; no row live, some, all) equals skipzero_load.expand_np byte for
    byte, dead rows zero."""
    E, OUT, G = 3, 13, 4                               # OUT % 8 != 0: padding bits
    rng = np.random.default_rng(1234)
    live = rng.random((E, OUT)) < live_frac
    padded = np.ones((E, -(-OUT // 8) * 8), bool)      # padding bits set
    padded[:, :OUT] = live
    rowmask = np.packbits(padded, axis=-1, bitorder="little")
    nlive = int(live.sum())
    scales = rng.standard_normal((nlive, G)).astype(dtype)
    shape = np.array([E, OUT, 1, G], np.int32)
    base = R.BaseRows(mx.zeros((nlive, 1), dtype=mx.uint32), mx.array(scales),
                      VS.skipzero_live(rowmask, E, OUT), "c", "s",
                      mx.array(shape), mx.array(rowmask))
    got = np.array(base.full_scales())
    want = skipzero_load.expand_np(shape, rowmask, scales)
    assert got.dtype == want.dtype and got.tobytes() == want.tobytes()
    assert not got[~live].any()


def test_apply_reruns_over_a_stale_partial_from_its_parts(tmp_path, monkeypatch):
    """A queue stop's SIGTERM leaves <out>.partial and the .parts cache; the
    rerun replaces the partial and assembles from the cache, re-selecting
    nothing."""
    plain, _, tgt, _ = _sz_plain_pair(tmp_path)
    bank = _sz_bank(tmp_path, per_expert=False)
    out = tmp_path / "out"
    argv = ["apply", "--artifact", str(plain), "--grams", str(bank), "--target", str(tgt),
            "--out", str(out), "--device", "cpu", "--allow-any-out"]
    assert R.main(argv) == 0
    want = {k: np.array(v) for k, v in _tensors(out).items()}   # read before the tear
    stale = out.rename(tmp_path / ("out" + PARTIAL))
    (stale / "model.safetensors").write_bytes(b"torn")
    monkeypatch.setattr(R, "reselect_codes", lambda *a, **k: pytest.fail("re-selected"))
    assert R.main(argv) == 0
    assert not stale.exists() and (out / "vqlab_provenance.json").exists()
    got = _tensors(out)
    assert got.keys() == want.keys()
    assert all(np.array_equal(np.array(got[k]), want[k]) for k in want)


def test_load_gram_reads_a_pooled_bank(tmp_path):
    g = np.arange(16, dtype=np.float32).reshape(4, 4)
    R.bank_path(tmp_path, "m.a").parent.mkdir(parents=True)
    mx.save_safetensors(str(R.bank_path(tmp_path, "m.a")), {"gram": mx.array(g)})
    np.testing.assert_array_equal(R.load_gram(tmp_path, "m.a"), g)


def test_load_gram_refuses_missing_and_per_expert(tmp_path):
    with pytest.raises(SystemExit, match=r"m\.a"):
        R.load_gram(tmp_path, "m.a")
    R.bank_path(tmp_path, "m.b").parent.mkdir(parents=True)
    mx.save_safetensors(str(R.bank_path(tmp_path, "m.b")),
                        {"expert_blocks": mx.zeros((2, 1, 4, 4)),
                         "expert_rows": mx.zeros((2,))})
    with pytest.raises(SystemExit, match="per-expert"):
        R.load_gram(tmp_path, "m.b")


DENSE = "language_model.model.layers.0.mlp.gate_proj"


def _teacher(path, tensors):
    path.mkdir()
    mx.save_safetensors(str(path / "model.safetensors"),
                        {k: mx.array(v) for k, v in tensors.items()})
    return R.TensorIndex(str(path))


def test_target_tensor_falls_back_to_a_dense_family_spelling(tmp_path):
    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    tix = _teacher(tmp_path / "t", {"model.language_model.layers.0.mlp.gate_proj.weight": w})
    np.testing.assert_array_equal(np.array(R.target_tensor(tix, {}, DENSE, switch=False)), w)


def test_target_tensor_refuses_an_unreadable_layout(tmp_path):
    tix = _teacher(tmp_path / "t", {"other.weight": np.zeros((2,), np.float32)})
    with pytest.raises(SystemExit, match="layout this tool reads"):
        R.target_tensor(tix, {}, DENSE, switch=False)


def test_target_weight_refuses_a_teacher_of_another_shape(tmp_path):
    tix = _teacher(tmp_path / "t", {f"{DENSE}.weight": np.zeros((2, 3), np.float32)})
    got = R._target_weight(tix, {}, DENSE, {"experts": 1, "out": 2, "in": 3})
    assert got.shape == (1, 2, 3)
    with pytest.raises(SystemExit, match=r"\(1, 2, 3\).*\(1, 4, 3\)"):
        R._target_weight(tix, {}, DENSE, {"experts": 1, "out": 4, "in": 3})


def test_target_tensor_refuses_a_quantized_fallback(tmp_path):
    key = "model.language_model.layers.0.mlp.gate_proj"
    tix = _teacher(tmp_path / "t", {f"{key}.weight": np.zeros((2, 3), np.uint32),
                                    f"{key}.scales": np.zeros((2, 1), np.float16)})
    with pytest.raises(SystemExit, match="quantized"):
        R.target_tensor(tix, {}, DENSE, switch=False)


def test_target_tensor_fallback_reads_a_relative_teacher_dir(tmp_path, monkeypatch):
    """A relative --target: TensorIndex makes the dir absolute once, so the
    fallback (dense spelling and an unfused stack) does not double it."""
    monkeypatch.chdir(tmp_path)
    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    stack = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
    ups = [f"model.language_model.layers.0.mlp.experts.{e}.up_proj.weight" for e in range(3)]
    downs = [k.replace("up_proj", "down_proj") for k in ups]
    tix = _teacher(tmp_path / "rel", {
        "model.language_model.layers.0.mlp.gate_proj.weight": w,
        **dict(zip(ups, stack, strict=True)),
        **{k: np.zeros((4, 2), np.float32) for k in downs}})
    tix = R.TensorIndex("rel")
    assert tix.d == str(tmp_path / "rel")
    np.testing.assert_array_equal(np.array(R.target_tensor(tix, {}, DENSE, switch=False)), w)
    switch = "language_model.model.layers.0.mlp.switch_mlp.up_proj"
    np.testing.assert_array_equal(np.array(R.target_tensor(tix, {}, switch, switch=True)), stack)


def test_target_tensor_exits_on_an_unreadable_shard(tmp_path):
    tix = _teacher(tmp_path / "t", {"x.weight": np.zeros((2,), np.float32)})
    gone = str(tmp_path / "gone.safetensors")
    tix.map["model.language_model.layers.0.mlp.gate_proj.weight"] = gone
    with pytest.raises(SystemExit, match="layout this tool reads"):
        R.target_tensor(tix, {}, DENSE, switch=False)
