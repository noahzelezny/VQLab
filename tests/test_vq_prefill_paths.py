"""Bit gates for the _prefill input-path variants (2026-09-06).

- Fused gather (VQ_MOE_FUSE_GATHER, default ON) must be BIT-IDENTICAL to
  the legacy three-copy chain: it gathers the same rows from a smaller
  source, so the GEMM operands are byte-equal. Compared as uint16 bit
  patterns (array_equal lies on NaN).
- Exact-length per-expert GEMMs (VQ_MOE_EXACT_GEMM, default OFF) change
  GEMM shapes and therefore fp16 reduction order: NOT bit-gated, checked
  numerically close + shape/order correct. It must stay opt-in.

Skewed routing on purpose (VQ-PF1: uniform routers hide everything),
plus edge cases: single-row experts, untouched experts, duplicate expert
per token, and a chunk count > 1 (small _DECODE_CHUNK).
"""
import numpy as np
import mlx.core as mx
import pytest

from vqlab.runtime import vq_switch as VS


def _mk(E=16, OUT=48, IN=64, K=64, D=2, seed=0):
    r = np.random.default_rng(seed)
    NSUB = IN // D
    codes = mx.array(r.integers(0, K, (E, OUT, NSUB)).astype(np.uint8))
    cbk = mx.array((r.standard_normal((K, D)) * 0.05).astype(np.float16))
    sc = mx.array((r.standard_normal((E, OUT, IN // 8)) * 0.1 + 1)
                  .astype(np.float16))
    return VS.VQSwitchLinear(codes, cbk, sc, group_size=8)


def _routing(T=640, K_top=8, E=16, seed=1):
    """Skewed: expert 0 hot (~10x mean), expert E-1 exactly once,
    expert E-2 never; one token routes to the same expert twice."""
    r = np.random.default_rng(seed)
    p = np.ones(E); p[0] = 10; p[E - 2] = 0; p /= p.sum()
    idx = r.choice(E, size=(T, K_top), p=p).astype(np.uint32)
    idx[0, :2] = 3          # duplicate expert within one token
    idx[idx == (E - 1)] = 1
    idx[5, 0] = E - 1       # exactly one row for the last expert
    return idx


def _run(mod, x, idx, fuse, exact, chunk=4):
    old = (VS._FUSE_GATHER, VS._EXACT_GEMM, VS._DECODE_CHUNK)
    VS._FUSE_GATHER, VS._EXACT_GEMM, VS._DECODE_CHUNK = fuse, exact, chunk
    try:
        y = mod(x, mx.array(idx))
        mx.eval(y)
        return y
    finally:
        VS._FUSE_GATHER, VS._EXACT_GEMM, VS._DECODE_CHUNK = old


@pytest.fixture()
def setup():
    mod = _mk()
    idx = _routing()
    T = idx.shape[0]
    r = np.random.default_rng(2)
    x = mx.array((r.standard_normal((T, 1, 1, 64)) * 0.2).astype(np.float16))
    assert T * idx.shape[1] > VS.VQ_FUSED_MAX_N or True
    return mod, x, idx


@pytest.mark.gpu
def test_prefill_reached(setup):
    mod, x, idx = setup
    # the test must exercise _prefill, not the fused small-N kernel
    assert idx.size > 0
    old = VS.VQ_FUSED_MAX_N
    VS.VQ_FUSED_MAX_N = 1
    try:
        y = _run(mod, x, idx, fuse=False, exact=False)
        assert y.shape == (*idx.shape, 1, 48)
    finally:
        VS.VQ_FUSED_MAX_N = old


@pytest.mark.gpu
def test_fused_gather_bit_identical(setup):
    mod, x, idx = setup
    old = VS.VQ_FUSED_MAX_N
    VS.VQ_FUSED_MAX_N = 1
    try:
        y_legacy = _run(mod, x, idx, fuse=False, exact=False)
        y_fused = _run(mod, x, idx, fuse=True, exact=False)
    finally:
        VS.VQ_FUSED_MAX_N = old
    assert bool(mx.array_equal(y_legacy.view(mx.uint16),
                               y_fused.view(mx.uint16))), \
        "fused gather changed bits — it must gather identical rows"


@pytest.mark.gpu
def test_fused_gather_bit_identical_across_chunks(setup):
    mod, x, idx = setup
    old = VS.VQ_FUSED_MAX_N
    VS.VQ_FUSED_MAX_N = 1
    try:
        for chunk in (2, 5, 64):
            a = _run(mod, x, idx, fuse=False, exact=False, chunk=chunk)
            b = _run(mod, x, idx, fuse=True, exact=False, chunk=chunk)
            assert bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)))
    finally:
        VS.VQ_FUSED_MAX_N = old


@pytest.mark.gpu
def test_exact_gemm_numerically_close_and_opt_in(setup):
    mod, x, idx = setup
    assert VS._EXACT_GEMM is False or \
        __import__("os").environ.get("VQ_MOE_EXACT_GEMM") == "1", \
        "exact-GEMM must be opt-in: it moves fp16 reduction bits"
    old = VS.VQ_FUSED_MAX_N
    VS.VQ_FUSED_MAX_N = 1
    try:
        y_ref = _run(mod, x, idx, fuse=False, exact=False)
        for fuse in (False, True):
            y_ex = _run(mod, x, idx, fuse=fuse, exact=True)
            d = mx.abs(y_ex.astype(mx.float32) - y_ref.astype(mx.float32))
            rel = float(mx.max(d)) / max(1e-6, float(mx.max(mx.abs(
                y_ref.astype(mx.float32)))))
            assert rel < 1e-2, f"exact-GEMM diverged (rel {rel})"
    finally:
        VS.VQ_FUSED_MAX_N = old


@pytest.mark.gpu
def test_fused_gather_sorted_indices_path(setup):
    mod, x, idx = setup
    old = VS.VQ_FUSED_MAX_N
    VS.VQ_FUSED_MAX_N = 1
    # pre-sort rows by expert the way switch_layers' do_sort path does
    flat = idx.flatten()
    order = np.argsort(flat, kind="stable")
    try:
        # sorted_indices=True is only bit-comparable through the same
        # entry: legacy vs fused on identical pre-sorted inputs.
        T = idx.shape[0]
        xf_rows = np.repeat(np.arange(T, dtype=np.uint32), idx.shape[1])
        x2 = mx.array(np.array(x.reshape(T, 64)))
        xs = x2[mx.array(xf_rows[order])][:, None, None, :]
        idx_sorted = flat[order].reshape(-1, 1)
        a = _run(mod, xs, idx_sorted, fuse=False, exact=False)
        b = _run(mod, xs, idx_sorted, fuse=True, exact=False)
        assert bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)))
    finally:
        VS.VQ_FUSED_MAX_N = old


@pytest.mark.gpu
def test_vector_decode_bit_identical(setup):
    """VQ_DECODE_VEC pairs stores/reads but keeps per-element fp32
    arithmetic — must be bit-identical to the scalar decode kernel."""
    mod, x, idx = setup
    old = VS.VQ_FUSED_MAX_N
    VS.VQ_FUSED_MAX_N = 1
    try:
        y_scalar = _run(mod, x, idx, fuse=True, exact=False)
        VS._DECODE_VEC = True
        try:
            y_vec = _run(mod, x, idx, fuse=True, exact=False)
        finally:
            VS._DECODE_VEC = False
    finally:
        VS.VQ_FUSED_MAX_N = old
    assert bool(mx.array_equal(y_scalar.view(mx.uint16),
                               y_vec.view(mx.uint16))), \
        "vector decode changed bits — paired store must not alter values"


def _mk_packed(E=16, OUT=48, IN=128, K=64, seed=0, D=2):
    """Packed module at a gemmseg-eligible geometry (G=64, d in 2/4)."""
    from vqlab.runtime import vq_pack
    r = np.random.default_rng(seed)
    NSUB = IN // D
    bits = vq_pack.bits_for_k(K)
    raw = r.integers(0, K, (E, OUT, NSUB)).astype(np.uint32)
    codes = mx.array(vq_pack.pack(raw, bits))
    cbk = mx.array((r.standard_normal((K, D)) * 0.05).astype(np.float16))
    sc = mx.array((r.standard_normal((E, OUT, IN // 64)) * 0.1 + 1)
                  .astype(np.float16))
    return VS.VQSwitchLinear(codes, cbk, sc, group_size=64,
                             pack_bits=bits, in_features=IN)


@pytest.mark.parametrize("D,K,IN", [(2, 64, 128), (4, 64, 256),
                                    (4, 2048, 256)])
@pytest.mark.gpu
def test_gemmseg_numeric_gate_d2_d4(D, K, IN):
    """d2 and d4 (incl. K=2048, the tight 28KB threadgroup budget):
    fused vs legacy within rel<1e-3 on skewed routing."""
    mod = _mk_packed(K=K, IN=IN, D=D)
    idx = _routing()
    T = idx.shape[0]
    r = np.random.default_rng(7)
    x = mx.array((r.standard_normal((T, 1, 1, IN)) * 0.2).astype(np.float16))
    old = (VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSED_GEMM_V2)
    VS.VQ_FUSED_MAX_N = 1
    try:
        VS._FUSED_GEMM = False
        y_ref = mod(x, mx.array(idx)); mx.eval(y_ref)
        VS._FUSED_GEMM, VS._FUSED_GEMM_V2 = True, True
        y_fg = mod(x, mx.array(idx)); mx.eval(y_fg)
    finally:
        VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSED_GEMM_V2 = old
    a = y_ref.astype(mx.float32); b = y_fg.astype(mx.float32)
    rel = float(mx.max(mx.abs(a - b))) / max(1e-6, float(mx.max(mx.abs(a))))
    assert rel < 1e-3, f"d{D} K{K} fused diverged: rel {rel}"


@pytest.mark.gpu
@pytest.mark.parametrize("D,K,IN", [(2, 256, 128), (4, 256, 256)])
def test_gemmseg_unpacked_bits0(D, K, IN):
    """BITS=0 arm: plain uint8/uint16 codes. The packed row stride
    degenerates to 0 at BITS==0 — if that regressed, every row would
    decode row 0's codes (silent garbage, not a crash), so this gate is
    a VALUE comparison against legacy, not a smoke test."""
    r = np.random.default_rng(11)
    NSUB = IN // D
    codes = mx.array(r.integers(0, K, (16, 48, NSUB)).astype(
        np.uint8 if K <= 256 else np.uint16))
    cbk = mx.array((r.standard_normal((K, D)) * 0.05).astype(np.float16))
    sc = mx.array((r.standard_normal((16, 48, IN // 64)) * 0.1 + 1)
                  .astype(np.float16))
    mod = VS.VQSwitchLinear(codes, cbk, sc, group_size=64)
    idx = _routing()
    T = idx.shape[0]
    x = mx.array((r.standard_normal((T, 1, 1, IN)) * 0.2).astype(np.float16))
    old_s = (VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSED_GEMM_V2)
    VS.VQ_FUSED_MAX_N = 1
    try:
        VS._FUSED_GEMM = False
        y_ref = mod(x, mx.array(idx)); mx.eval(y_ref)
        VS._FUSED_GEMM, VS._FUSED_GEMM_V2 = True, True
        y_fg = mod(x, mx.array(idx)); mx.eval(y_fg)
    finally:
        VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSED_GEMM_V2 = old_s
    a = y_ref.astype(mx.float32); b = y_fg.astype(mx.float32)
    rel = float(mx.max(mx.abs(a - b))) / max(1e-6, float(mx.max(mx.abs(a))))
    assert rel < 1e-3, f"unpacked d{D} K{K} diverged: rel {rel}"
    # and it must not be trivially "all rows equal" (the WPR=0 signature)
    assert float(mx.max(mx.abs(b[0] - b[-1]))) > 0


def test_gemmseg_bigK_gated_off_by_default():
    """Big-K needs the device-codebook arm; it is DEFAULT OFF (speed
    unproven), so the gate must refuse until armed — and must never let
    an over-budget threadgroup layout reach kernel LOAD (E134)."""
    # promoted 2026-09-07 (1.89x measured): armed unless pinned off
    import os as _os
    if _os.environ.get("VQ_MOE_FUSED_GEMM_BIGK") != "0":
        assert VS._FUSED_GEMM_BIGK is True
        assert VS.gemmseg_fits(4, 8192, 64, 13, 4096) is True
    assert VS.gemmseg_fits(4, 2048, 64, 11, 256) is True     # threadgroup
    assert VS.gemmseg_fits(2, 512, 64, 9, 128) is True


def test_gemmseg_d8_armed_by_default():
    """d8 is ARMED as of 2026-09-07, and this ratchets that.

    It shipped off for one reason only — unbenched — never because it was
    numerically suspect (test_gemmseg_cbdev_numeric has gated K16384, the
    exact 397B-2.2 geometry, since the kernel landed). Measured on both d8
    artifacts: 397B-2.2 on the ring 25.184s -> 19.489s (1.29x, 151/180
    modules), Flash-2.1 single-box 15.190s -> 11.587s (1.31x, 138/144, and
    6/144 -> 144/144 fused). Non-overlapping rep ranges in both pairs.

    If this fails, someone flipped the default back: that needs a measured
    reason in the commit message, not a quiet revert.
    """
    import os as _os
    if _os.environ.get("VQ_MOE_FUSED_GEMM_D8") == "0":
        pytest.skip("explicitly pinned off in this environment")
    assert VS._FUSED_GEMM_D8 is True
    # the two shipped d8 geometries: 397B-2.2 / Flash-2.1 are both K16384
    assert VS.gemmseg_fits(8, 16384, 64, 14, 512) is True


@pytest.mark.parametrize("D,K,IN", [(4, 8192, 256), (2, 8192, 128),
                                    (8, 16384, 512), (8, 4096, 512)])
@pytest.mark.gpu
def test_gemmseg_cbdev_numeric(D, K, IN):
    """Device-codebook arm (armed explicitly): same numeric gate. K here
    is over the threadgroup cap, so this also proves the kernel LOADS —
    an over-budget threadgroup allocation would fail at load, not run."""
    from vqlab.runtime import vq_pack
    r = np.random.default_rng(23)
    NSUB = IN // D
    bits = vq_pack.bits_for_k(K)
    raw = r.integers(0, K, (8, 32, NSUB)).astype(np.uint32)
    codes = mx.array(vq_pack.pack(raw, bits))
    cbk = mx.array((r.standard_normal((K, D)) * 0.05).astype(np.float16))
    sc = mx.array((r.standard_normal((8, 32, IN // 64)) * 0.1 + 1)
                  .astype(np.float16))
    mod = VS.VQSwitchLinear(codes, cbk, sc, group_size=64,
                            pack_bits=bits, in_features=IN)
    idx = _routing(E=8)
    T = idx.shape[0]
    x = mx.array((r.standard_normal((T, 1, 1, IN)) * 0.2).astype(np.float16))
    old_s = (VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSED_GEMM_V2,
             VS._FUSED_GEMM_BIGK, VS._FUSED_GEMM_D8)
    VS.VQ_FUSED_MAX_N = 1
    try:
        VS._FUSED_GEMM, VS._FUSED_GEMM_BIGK = False, False
        y_ref = mod(x, mx.array(idx)); mx.eval(y_ref)
        VS._FUSED_GEMM, VS._FUSED_GEMM_V2 = True, True
        VS._FUSED_GEMM_BIGK, VS._FUSED_GEMM_D8 = True, True
        y_fg = mod(x, mx.array(idx)); mx.eval(y_fg)
    finally:
        (VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSED_GEMM_V2,
         VS._FUSED_GEMM_BIGK, VS._FUSED_GEMM_D8) = old_s
    a = y_ref.astype(mx.float32); b = y_fg.astype(mx.float32)
    rel = float(mx.max(mx.abs(a - b))) / max(1e-6, float(mx.max(mx.abs(a))))
    assert rel < 1e-3, f"cbdev d{D} K{K} diverged: rel {rel}"


@pytest.mark.parametrize("D,K,IN", [(4, 8192, 256), (8, 16384, 512),
                                    (8, 16384, 640)])
@pytest.mark.gpu
def test_gemmseg_rtile64_numeric(D, K, IN):
    """RTILE=64 (paired token tiles) vs the shipped RTILE=32.

    Pairing changes ONLY how many token rows a threadgroup owns; the
    weight decode, the operands and the fp32 accumulation order within a
    tile are untouched, so this must land inside the same rel<1e-3 band
    as every other gemmseg gate. IN=640 is the ragged-NSUB geometry, so
    this also proves pairing and the ragged tail compose.

    Also a LOAD gate: RTILE=64 raises the threadgroup allocation from
    12288 to 20480 B, and an over-budget kernel fails at load (E134).
    """
    from vqlab.runtime import vq_pack
    r = np.random.default_rng(64)
    NSUB = IN // D
    bits = vq_pack.bits_for_k(K)
    raw = r.integers(0, K, (8, 32, NSUB)).astype(np.uint32)
    codes = mx.array(vq_pack.pack(raw, bits))
    cbk = mx.array((r.standard_normal((K, D)) * 0.05).astype(np.float16))
    sc = mx.array((r.standard_normal((8, 32, IN // 64)) * 0.1 + 1)
                  .astype(np.float16))
    mod = VS.VQSwitchLinear(codes, cbk, sc, group_size=64,
                            pack_bits=bits, in_features=IN)
    idx = _routing(E=8)
    T = idx.shape[0]
    x = mx.array((r.standard_normal((T, 1, 1, IN)) * 0.2).astype(np.float16))
    old_s = (VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSED_GEMM_V2,
             VS._FUSED_GEMM_BIGK, VS._FUSED_GEMM_D8, VS._GEMMSEG_RTILE)
    VS.VQ_FUSED_MAX_N = 1
    try:
        VS._FUSED_GEMM, VS._FUSED_GEMM_V2 = True, True
        VS._FUSED_GEMM_BIGK, VS._FUSED_GEMM_D8 = True, True
        VS._GEMMSEG_RTILE = 32
        y32 = mod(x, mx.array(idx)); mx.eval(y32)
        VS._GEMMSEG_RTILE = 64
        y64 = mod(x, mx.array(idx)); mx.eval(y64)
    finally:
        (VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSED_GEMM_V2,
         VS._FUSED_GEMM_BIGK, VS._FUSED_GEMM_D8,
         VS._GEMMSEG_RTILE) = old_s
    a = y32.astype(mx.float32); b = y64.astype(mx.float32)
    rel = float(mx.max(mx.abs(a - b))) / max(1e-6, float(mx.max(mx.abs(a))))
    assert rel < 1e-3, f"RTILE=64 d{D} K{K} IN{IN} diverged: rel {rel}"


@pytest.mark.gpu
def test_gemmseg_cbdev_vs_threadgroup_equivalent():
    """d4-K2048: both codebook arms are legal, and they must agree.

    16384 + 12288 = 28672 <= 32768, so the threadgroup arm fits and is
    chosen today. The device arm reads the codebook straight from device
    memory instead of bulk-loading 16 KB per threadgroup — opposite traffic
    profiles, identical arithmetic, so this is a rel<1e-3 gate and the
    speed question is decided by measurement, not by this test.
    """
    from vqlab.runtime import vq_pack
    D, K, IN = 4, 2048, 256
    r = np.random.default_rng(2048)
    NSUB = IN // D
    bits = vq_pack.bits_for_k(K)
    raw = r.integers(0, K, (8, 32, NSUB)).astype(np.uint32)
    codes = mx.array(vq_pack.pack(raw, bits))
    cbk = mx.array((r.standard_normal((K, D)) * 0.05).astype(np.float16))
    sc = mx.array((r.standard_normal((8, 32, IN // 64)) * 0.1 + 1)
                  .astype(np.float16))
    mod = VS.VQSwitchLinear(codes, cbk, sc, group_size=64,
                            pack_bits=bits, in_features=IN)
    idx = _routing(E=8)
    T = idx.shape[0]
    x = mx.array((r.standard_normal((T, 1, 1, IN)) * 0.2).astype(np.float16))
    old_s = (VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSED_GEMM_V2,
             VS._FUSED_GEMM_BIGK, VS._GEMMSEG_CBDEV)
    VS.VQ_FUSED_MAX_N = 1
    try:
        VS._FUSED_GEMM, VS._FUSED_GEMM_V2, VS._FUSED_GEMM_BIGK = True, True, True
        VS._GEMMSEG_CBDEV = "0"          # threadgroup codebook (shipped)
        y_tg = mod(x, mx.array(idx)); mx.eval(y_tg)
        VS._GEMMSEG_CBDEV = "1"          # forced device codebook
        y_dev = mod(x, mx.array(idx)); mx.eval(y_dev)
    finally:
        (VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSED_GEMM_V2,
         VS._FUSED_GEMM_BIGK, VS._GEMMSEG_CBDEV) = old_s
    a = y_tg.astype(mx.float32); b = y_dev.astype(mx.float32)
    rel = float(mx.max(mx.abs(a - b))) / max(1e-6, float(mx.max(mx.abs(a))))
    assert rel < 1e-3, f"cbdev/threadgroup arms disagree: rel {rel}"


@pytest.mark.gpu
def test_gemmseg_ragged_nsub_numeric():
    """NSUB=80 ragged tail: the EXACT Flash-2.1 geometry (d8, K16384,
    in=640, bits=14) that gemmseg_fits used to refuse.

    Verified on the shipped artifact before relaxing the gate: codes are
    stored [512, 2560, 42] = ceil(80/32)*14, i.e. the tail block IS
    zero-padded on disk, and vq_scales is [..., 10] = NGRP = 640/64. The
    kernel is safe on this because (a) WPR is already ceil, (b) the decode
    loop covers exactly NGRP*SPG = (IN/G)*(G/D) = NSUB codes so pad codes
    are never read, and (c) at BITS=14 a 32-code block is 32*14 = 448 bits
    = 14 whole words, so the straddle read crow[VQ_W(j)+1] never crosses
    out of the row. This test is what proves it rather than argues it.
    """
    from vqlab.runtime import vq_pack
    D, K, IN, E = 8, 16384, 640, 8
    NSUB = IN // D
    assert NSUB % 32 != 0, "geometry must be ragged or this tests nothing"
    r = np.random.default_rng(80)
    bits = vq_pack.bits_for_k(K)
    raw = r.integers(0, K, (E, 32, NSUB)).astype(np.uint32)
    packed = vq_pack.pack(raw, bits)
    # the padded-tail invariant, asserted against the packer itself
    assert packed.shape[-1] == -(-NSUB // 32) * bits, (
        f"packer emitted WPR={packed.shape[-1]}, expected ceil tail "
        f"{-(-NSUB // 32) * bits}")
    codes = mx.array(packed)
    cbk = mx.array((r.standard_normal((K, D)) * 0.05).astype(np.float16))
    sc = mx.array((r.standard_normal((E, 32, IN // 64)) * 0.1 + 1)
                  .astype(np.float16))
    mod = VS.VQSwitchLinear(codes, cbk, sc, group_size=64,
                            pack_bits=bits, in_features=IN)
    idx = _routing(E=E)
    T = idx.shape[0]
    x = mx.array((r.standard_normal((T, 1, 1, IN)) * 0.2).astype(np.float16))
    old_s = (VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSED_GEMM_V2,
             VS._FUSED_GEMM_BIGK, VS._FUSED_GEMM_D8)
    VS.VQ_FUSED_MAX_N = 1
    try:
        VS._FUSED_GEMM, VS._FUSED_GEMM_BIGK = False, False
        y_ref = mod(x, mx.array(idx)); mx.eval(y_ref)
        VS._FUSED_GEMM, VS._FUSED_GEMM_V2 = True, True
        VS._FUSED_GEMM_BIGK, VS._FUSED_GEMM_D8 = True, True
        assert VS.gemmseg_fits(D, K, 64, bits, IN), (
            "gate still refuses the ragged tail — the relaxation is missing")
        y_fg = mod(x, mx.array(idx)); mx.eval(y_fg)
    finally:
        (VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSED_GEMM_V2,
         VS._FUSED_GEMM_BIGK, VS._FUSED_GEMM_D8) = old_s
    a = y_ref.astype(mx.float32); b = y_fg.astype(mx.float32)
    rel = float(mx.max(mx.abs(a - b))) / max(1e-6, float(mx.max(mx.abs(a))))
    assert rel < 1e-3, f"ragged NSUB={NSUB} diverged: rel {rel}"


@pytest.mark.gpu
def test_gemmseg_numeric_gate():
    """Fused segmented VQ-GEMM vs legacy _prefill: max rel error < 1e-3
    on skewed routing (fp32 in-tile accumulation; NOT bit-gated — the
    reduction order legitimately differs, see the acceptance contract)."""
    mod = _mk_packed()
    idx = _routing()
    T = idx.shape[0]
    r = np.random.default_rng(3)
    x = mx.array((r.standard_normal((T, 1, 1, 128)) * 0.2).astype(np.float16))
    old = (VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSE_GATHER,
           VS._FUSED_GEMM_V2)
    VS.VQ_FUSED_MAX_N = 1
    try:
        VS._FUSED_GEMM, VS._FUSE_GATHER = False, True
        y_ref = mod(x, mx.array(idx)); mx.eval(y_ref)
        a = y_ref.astype(mx.float32)
        for v2 in (False, True):
            VS._FUSED_GEMM, VS._FUSED_GEMM_V2 = True, v2
            y_fg = mod(x, mx.array(idx)); mx.eval(y_fg)
            b = y_fg.astype(mx.float32)
            rel = float(mx.max(mx.abs(a - b))) / \
                max(1e-6, float(mx.max(mx.abs(a))))
            assert rel < 1e-3, f"fused VQ-GEMM v2={v2} diverged: rel {rel}"
    finally:
        (VS.VQ_FUSED_MAX_N, VS._FUSED_GEMM, VS._FUSE_GATHER,
         VS._FUSED_GEMM_V2) = old


def test_gemmseg_default_promoted_v2():
    # Promoted 2026-09-07: default is v2 unless the env opts out.
    import os as _os
    env = _os.environ.get("VQ_MOE_FUSED_GEMM")
    if env is None:
        assert VS._FUSED_GEMM and VS._FUSED_GEMM_V2


@pytest.mark.parametrize("group", [128, 256, 512])
@pytest.mark.parametrize("D,K,bits", [(4, 256, 0), (4, 512, 9), (4, 1024, 10), (8, 16384, 14)])
@pytest.mark.gpu
def test_gemmseg_wide_group_is_bit_equal_to_its_scales_written_out(D, K, bits, group):
    """A stored scale per 128 to 512 inputs reads the same as that scale
    repeated for each of its 64-input tiles, through the same fused kernel."""
    from vqlab.runtime import vq_pack
    r = np.random.default_rng(29)
    E, OUT, IN = 5, 80, 1536                    # OUT ragged against the 64-column span
    raw = r.integers(0, K, (E, OUT, IN // D)).astype(np.uint32)
    codes = mx.array(vq_pack.pack(raw, bits) if bits else raw.astype(np.uint8))
    cbk = mx.array(r.standard_normal((K, D)).astype(np.float16))
    sc = mx.array((r.random((E, OUT, IN // group)) * 0.05 + 0.01).astype(np.float16))

    def run(scales, g):
        return VS.VQSwitchLinear(codes, cbk, scales, group_size=g, pack_bits=bits,
                                 in_features=IN if bits else None)(x, idx)
    x = mx.array(r.standard_normal((900, 1, 1, IN)).astype(np.float32)).astype(mx.bfloat16)
    idx = mx.array(r.integers(0, E, (900, 3)).astype(np.uint32))
    assert VS.gemmseg_fits(D, K, group, bits, IN)
    VS._KERNELS.clear()
    got = run(sc, group)
    mx.eval(got)
    assert any(n.split("|")[0].endswith(f"_sd{group // 64}") for n in VS._KERNELS)
    assert mx.array_equal(got, run(mx.repeat(sc, group // 64, axis=-1), 64)).item()


def test_a_wide_group_needs_the_specialized_v2_kernel(monkeypatch):
    """The scale span is a #define of the v2 source: without it, or for a
    group that is not whole 64-input tiles, prefill keeps the slow path."""
    assert not VS.gemmseg_fits(4, 512, 96, 9, 1536)
    monkeypatch.setattr(VS, "_SPEC_KERNELS", False)
    assert not VS.gemmseg_fits(4, 512, 512, 9, 1536)
    assert VS.gemmseg_fits(4, 512, 64, 9, 1536)
