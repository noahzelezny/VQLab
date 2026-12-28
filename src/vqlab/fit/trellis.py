"""Trellis-coded d2 fits: learn a table, encode rows by exact Viterbi search (GPU).

A plain d2 code picks each pair of weights from 2^step entries. A trellis code
(`vq_switch.trellis_window`, the format's one definition) stores the same `step`
bits a pair but reads them with the row's TRELLIS_HISTORY bits before them, and
hashes that window into a small table: a pair's choices depend on the row so
far, and the row is chosen as a whole. Rate is step / 2 bits a weight. On
Mistral 5 Flash experts it leaves 16-17% less error than a d4 codebook at the
same bits, within 3-8% of the Gaussian rate-distortion limit (F254).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from vqlab.runtime.vq_switch import (
    TRELLIS_HASH,
    TRELLIS_HISTORY,
    TRELLIS_WINDOW,
    trellis_window,
)


def states(step: int) -> int:
    """Trellis states at `step` bits a pair: one per history a window can hold."""
    return 1 << (min(step + TRELLIS_HISTORY, TRELLIS_WINDOW) - step)


# Window of step t: older bits LOW, the step's own bits on top. next state =
# window >> KB, previous state = window & (ST - 1). One 32-lane simdgroup a row,
# so a step needs only simdgroup barriers. Entries are read as bytes, four
# windows at a time: the search is memory-bound (2^16 branches a step).
_SRC = r"""
    const int N = dims[1], SG = dims[2];     // steps a row, steps a scale group
    const uint r = thread_position_in_grid.y, lane = thread_position_in_grid.x;
    const device char4* CX = (const device char4*)cx;
    const device char4* CY = (const device char4*)cy;
    const device float2* xr = (const device float2*)x + (size_t)r * N;
    device uchar* tb = back + (size_t)r * N * ST;
    threadgroup float4 c0[ST / 4];
    threadgroup float4 c1[ST / 4];
    threadgroup float* f0 = (threadgroup float*)c0;
    threadgroup float* f1 = (threadgroup float*)c1;
    for (uint i = lane; i < ST; i += 32) f0[i] = (i == 0) ? 0.0f : 1e9f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float wg = 0;
    for (int t = 0; t < N; ++t) {
        if (t % SG == 0) wg = gw[(size_t)r * (N / SG) + t / SG];
        const float2 v = xr[t];                          // in table units
        const threadgroup float4* a = (t & 1) ? c1 : c0;
        threadgroup float* b = (t & 1) ? f0 : f1;
        for (uint ns = lane; ns < ST; ns += 32) {
            const uint base = (ns << KB) >> 2;           // window / 4
            float4 best = float4(1e30f);
            uint4 bi = uint4(0);
            for (uint q = 0; q < (1u << KB) / 4; ++q) {
                const uint w4 = base + q;
                const float4 dx = float4(CX[w4]) - v.x, dy = float4(CY[w4]) - v.y;
                const float4 c = fma(float4(wg), fma(dx, dx, dy * dy), a[w4 & (ST / 4 - 1)]);
                const bool4 m = c < best;
                best = select(best, c, m);
                bi = select(bi, uint4(q), m);
            }
            float m = best.x;
            uint p = bi.x * 4;
            if (best.y < m) { m = best.y; p = bi.y * 4 + 1; }
            if (best.z < m) { m = best.z; p = bi.z * 4 + 2; }
            if (best.w < m) { m = best.w; p = bi.w * 4 + 3; }
            b[ns] = m;
            tb[(size_t)t * ST + ns] = (uchar)p;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (t % 16 == 15) {        // keep the running costs small for fp32
            float lo = 1e30f;
            for (uint i = lane; i < ST; i += 32) lo = min(lo, b[i]);
            lo = simd_min(lo);
            for (uint i = lane; i < ST; i += 32) b[i] -= lo;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_barrier(mem_flags::mem_device);
    if (lane != 0) return;
    const threadgroup float* e = (N & 1) ? f1 : f0;
    uint s = 0;
    for (uint i = 1; i < ST; ++i) if (e[i] < e[s]) s = i;
    for (int t = N - 1; t >= 0; --t) {
        const uint w = (s << KB) | tb[(size_t)t * ST + s];
        windows[(size_t)r * N + t] = (ushort)w;
        s = w & (ST - 1);
    }
"""
_KERNELS: dict[int, object] = {}
# The traceback is a byte a state a pair: rows are encoded 4 GB of it at a time.
_TRACEBACK_BYTES = 4_000_000_000


def _kernel(step: int):
    """The encoder at `step` bits a pair."""
    if not 2 <= step <= 8:                   # the traceback is a byte a state
        raise ValueError(f"trellis step {step}: want 2 to 8 bits a pair")
    if step not in _KERNELS:
        _KERNELS[step] = mx.fast.metal_kernel(
            name=f"vq_trellis_encode_{step}",
            input_names=["x", "gw", "cx", "cy", "dims"],
            output_names=["windows", "back"], source=_SRC,
            header=f"#define KB {step}\n#define ST {states(step)}u\n")
    return _KERNELS[step]


def table_rows(windows: mx.array, step: int, k: int) -> mx.array:
    """The table row each window reads (uint32), as the runtime hashes it."""
    window, index = trellis_window(k, step), int(k - 1).bit_length()
    if not window:
        raise ValueError(f"trellis: a table of {k} needs a step under {index} bits")
    return (windows.astype(mx.uint32) * TRELLIS_HASH & 0xFFFF) >> (16 - index)


def _unit(table: mx.array) -> mx.array:
    """What one step of the table's 8-bit grid is worth."""
    return mx.maximum(mx.abs(table.astype(mx.float32)).max(), 1e-20) / 127


def on_byte_grid(table: mx.array) -> mx.array:
    """The fp16 table with every entry a whole number of 1/127ths of the
    largest. The runtime's decode kernel reads entries as signed bytes and its
    prefill kernel as fp16 (`vq_switch._byte_table`); on this grid both multiply
    by the same weights. Costs under 0.1% relerr."""
    unit = _unit(table)
    return (mx.round(table.astype(mx.float32) / unit) * unit).astype(mx.float16)


def encode(rows: mx.array, scales: mx.array, table: mx.array, step: int) -> mx.array:
    """Every pair's window [R, IN/2] (uint16) with the least total squared error
    a row, over all bit streams. `rows` [R, IN], `scales` [R, IN/group], `table`
    [K, 2] on the byte grid."""
    r, width = rows.shape
    n, groups = width // 2, scales.shape[1]
    unit, s = _unit(table), scales.astype(mx.float32)
    entries = mx.round(table.astype(mx.float32) / unit).astype(mx.int8)
    full = entries[table_rows(mx.arange(states(step) << step), step, table.shape[0])]
    cx, cy = (mx.contiguous(full[:, i]) for i in (0, 1))
    x = (rows.astype(mx.float32).reshape(r, groups, -1) / (s * unit)[..., None]).reshape(r, width)
    weight = (s / s.max(axis=1, keepdims=True) * unit) ** 2     # error in weight units
    out, some = [], max(1, _TRACEBACK_BYTES // (n * states(step)))
    for i in range(0, r, some):
        xi, wi = mx.contiguous(x[i:i + some]), mx.contiguous(weight[i:i + some])
        ri = xi.shape[0]
        windows, _ = _kernel(step)(
            inputs=[xi, wi, cx, cy, mx.array([ri, n, n // groups], mx.int32)],
            grid=(32, ri, 1), threadgroup=(32, 1, 1),
            output_shapes=[(ri, n), (ri, n, states(step))], output_dtypes=[mx.uint16, mx.uint8])
        mx.eval(windows)
        out.append(windows)
    return mx.concatenate(out)


def newest_bits(windows: mx.array, step: int) -> mx.array:
    """What a row stores: each window's own `step` bits (uint8)."""
    return (windows >> (int(states(step)).bit_length() - 1)).astype(mx.uint8)


def max_abs_scales(rows: mx.array, group: int) -> mx.array:
    """One fp16 scale a group: its largest magnitude (fit-moe's rule)."""
    peak = mx.abs(rows.reshape(rows.shape[0], -1, group)).max(axis=-1)
    return mx.maximum(peak, 1e-6).astype(mx.float16)


def decode(windows: mx.array, scales: mx.array, table: mx.array, step: int) -> mx.array:
    """The weights [R, IN] the runtime reads back, fp32."""
    r, groups = scales.shape
    v = table.astype(mx.float32)[table_rows(windows, step, table.shape[0])]
    return (v.reshape(r, groups, -1) * scales.astype(mx.float32)[..., None]).reshape(r, -1)


def _centroids(rows, scales, at, table):
    """Table entries that minimize weight-space error at fixed table rows `at`;
    an entry no pair uses keeps its value."""
    k, s = table.shape[0], scales.astype(mx.float32)
    u = mx.repeat(s, at.shape[1] // s.shape[1], axis=1).reshape(-1)
    at, mean = at.reshape(-1), (s * s).mean()
    num = mx.zeros((k, 2)).at[at].add(rows.reshape(-1, 2) * (u / mean)[:, None])
    den = mx.zeros((k,)).at[at].add(u * u / mean)
    return mx.where(den[:, None] > 0, num / mx.maximum(den[:, None], 1e-20), table)


def fit_table(rows: mx.array, k: int, step: int, group: int, iters: int) -> mx.array:
    """Learn a [k, 2] fp16 table on `rows` [R, IN]: seeded from random pairs
    (mx.random), then `iters` rounds of encode and recentre; `on_byte_grid`."""
    s = max_abs_scales(rows, group)
    r, width = rows.shape
    pairs = (rows.reshape(r, -1, group) / s.astype(mx.float32)[..., None]).reshape(-1, 2)
    table = on_byte_grid(pairs[mx.random.randint(0, r * width // 2, (k,))])
    for _ in range(iters):
        at = table_rows(encode(rows, s, table, step), step, k)
        table = on_byte_grid(_centroids(rows, s, at, table.astype(mx.float32)))
        mx.eval(table)
    return table


class Fit(NamedTuple):
    """A coded matrix: what each row stores, its table and scales, the relerr."""
    steps: np.ndarray       # [R, W/2] uint8
    table: mx.array         # [K, 2] fp16
    scales: np.ndarray      # [R, W/group] fp16
    relerr: float


# Weights a table learns from, and its rounds. At K1024, 24 rounds over 3M
# weights left 0.1-1% less held-out error than 12 (Flash blocks 16, 36, F254).
SAMPLE, ITERS = 6_000_000, 24
_WEIGHTS_AT_ONCE = 45_000_000       # read and encoded in one go


def fit_matrix(rows: mx.array, k: int, step: int, group: int,
               dead: np.ndarray | None = None) -> Fit:
    """Learn a table on a sample of `rows` [R, W] and encode them all. A row
    that `dead` [R] marks is stored as code 0 at scale 0 and teaches nothing."""
    r, width = rows.shape
    alive = np.arange(r) if dead is None else np.flatnonzero(~dead)
    pick = mx.random.randint(0, len(alive), (max(1, SAMPLE // width),))
    sample = rows[mx.sort(mx.array(alive)[pick])].astype(mx.float32)
    table = fit_table(sample, k, step, group, ITERS)
    steps = np.zeros((r, width // 2), np.uint8)
    scales = np.zeros((r, width // group), np.float16)
    num, den, some = 0.0, 0.0, max(1, _WEIGHTS_AT_ONCE // width)
    for at in np.split(alive, range(some, len(alive), some)):
        w = rows[mx.array(at)].astype(mx.float32)
        s = max_abs_scales(w, group)
        windows = encode(w, s, table, step)
        off, size = ((decode(windows, s, table, step) - w) ** 2).sum(), (w ** 2).sum()
        mx.eval(off, size)
        steps[at], scales[at] = np.array(newest_bits(windows, step)), np.array(s)
        num, den = num + off.item(), den + size.item()
    mx.clear_cache()
    return Fit(steps, table, scales, math.sqrt(num / den))
