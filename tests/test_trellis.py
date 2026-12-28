"""Trellis codes end to end on synthetic experts: the encoder finds the optimum,
the packed words read back as the table rows it chose, and both runtime kernels
(decode and prefill) multiply by exactly those weights."""
import mlx.core as mx
import numpy as np
import pytest

from vqlab.fit import trellis
from vqlab.runtime import vq_pack, vq_switch

pytestmark = pytest.mark.gpu


def _least_error(rows, scales, table, step):
    """float64 Viterbi from state 0: the smallest squared error of each row."""
    windows = np.arange(trellis.states(step) << step)
    entries = table[(windows * vq_switch.TRELLIS_HASH & 0xFFFF)
                    >> (16 - vq_pack.bits_for_k(len(table)))]
    prev, group, out = windows & (trellis.states(step) - 1), rows.shape[1] // scales.shape[1], []
    for row, s in zip(rows, scales, strict=True):
        cost = np.full(trellis.states(step), np.inf)
        cost[0] = 0.0
        for t in range(0, len(row), 2):
            pair = ((row[t:t + 2] - s[t // group] * entries) ** 2).sum(axis=1)
            cost = (pair + cost[prev]).reshape(trellis.states(step), -1).min(axis=1)
        out.append(cost.min())
    return np.array(out)


def _case(k, width, group, n_exp=1, out=4):
    """Rows, their scales and a table on the byte grid."""
    rng = np.random.default_rng(0)
    rows = mx.array((rng.standard_normal((n_exp * out, width)) * 0.02).astype(np.float32))
    table = trellis.on_byte_grid(mx.array((rng.standard_normal((k, 2)) * 0.3).astype(np.float32)))
    return rows, trellis.max_abs_scales(rows, group), table


def _packed(windows, step):
    """The words a fit stores: each window's newest `step` bits."""
    return vq_pack.pack(np.array(trellis.newest_bits(windows, step)), step)


@pytest.mark.parametrize("k,step", [(1024, 6), (1024, 5), (1024, 4), (256, 3)])
def test_encoder_finds_the_optimum(k, step):
    rows, s, table = _case(k, 512, 256)
    w = trellis.encode(rows, s, table, step)
    exact = [np.array(a.astype(mx.float32)).astype(np.float64) for a in (rows, s, table)]
    got = ((np.array(trellis.decode(w, s, table, step)) - exact[0]) ** 2).sum(axis=1)
    np.testing.assert_allclose(got, _least_error(*exact, step), rtol=1e-3)


def test_rows_split_across_dispatches_encode_the_same(monkeypatch):
    rows, s, table = _case(1024, 512, 256)
    whole = np.array(trellis.encode(rows, s, table, 5))
    monkeypatch.setattr(trellis, "_TRACEBACK_BYTES", 256 * trellis.states(5))   # a row each
    np.testing.assert_array_equal(np.array(trellis.encode(rows, s, table, 5)), whole)


@pytest.mark.parametrize("k,step", [(1024, 6), (1024, 5), (1024, 4), (256, 3)])
def test_packed_steps_read_back_as_the_table_rows(k, step):
    rows, s, table = _case(k, 512, 256)
    w = trellis.encode(rows, s, table, step)
    np.testing.assert_array_equal(
        vq_pack.table_indices(_packed(w[None], step), 256, step, k)[0],
        np.array(trellis.table_rows(w, step, k)))


@pytest.mark.parametrize("k,step", [(1024, 6), (1024, 5), (1024, 4), (256, 3)])
@pytest.mark.parametrize("width,group", [(768, 256), (1536, 512)])
@pytest.mark.parametrize("tokens", [1, 4, 700])
def test_runtime_multiplies_by_the_decoded_weights(k, step, width, group, tokens):
    n_exp, out = 3, 96
    rows, s, table = _case(k, width, group, n_exp, out)
    w = trellis.encode(rows, s, table, step)
    weights = np.array(trellis.decode(w, s, table, step)).reshape(n_exp, out, width)
    module = vq_switch.VQSwitchLinear(
        mx.array(_packed(w.reshape(n_exp, out, -1), step)), table,
        s.reshape(n_exp, out, -1), group_size=group, pack_bits=step, in_features=width)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((tokens, 1, 1, width)).astype(np.float16)
    picks = np.stack([rng.permutation(n_exp)[:2] for _ in range(tokens)]).astype(np.uint32)
    got = np.array(module(mx.array(x), mx.array(picks))).reshape(tokens, 2, out)
    want = np.einsum("ti,tkoi->tko", x[:, 0, 0].astype(np.float64), weights[picks])
    assert np.abs(got - want).max() < 2e-3 * np.abs(want).max()


@pytest.mark.parametrize("picks", [[[0, 1], [1, 2], [1, 0], [2, 1], [0, 1], [1, 2]],
                                   [[2, 0]] * 9])
def test_pairs_that_share_an_expert_equal_each_alone(picks):
    """One decode serves two pairs: odd and even counts of an expert, and inputs
    shared by a token's pairs (fc1) or one a pair (fc2)."""
    n_exp, out, width = 3, 96, 768
    rows, s, table = _case(1024, width, 256, n_exp, out)
    w = trellis.encode(rows, s, table, 5)
    module = vq_switch.VQSwitchLinear(
        mx.array(_packed(w.reshape(n_exp, out, -1), 5)), table,
        s.reshape(n_exp, out, -1), group_size=256, pack_bits=5, in_features=width)
    idx = np.array(picks, dtype=np.uint32)
    rng = np.random.default_rng(1)
    for per_pair in (1, idx.shape[1]):
        x = mx.array(rng.standard_normal((len(idx), per_pair, 1, width)).astype(np.float16))
        together = np.array(module(x, mx.array(idx)))
        for t, row in enumerate(idx):
            for k, e in enumerate(row):
                alone = module(x[t, k % per_pair].reshape(1, 1, 1, width), mx.array([[int(e)]]))
                np.testing.assert_array_equal(together[t, k], np.array(alone)[0, 0])


def _modules(step, n_exp, units, out, group, dead):
    """The same weights by output, by input, and by input without the dead
    inputs' rows; `dead` [n_exp, units] inputs have zero weights."""
    rows, s, table = _case(1024, out, group, n_exp, units)
    w = trellis.encode(rows, s, table, step)
    s = np.where(dead.reshape(-1, 1), 0, np.array(s)).astype(np.float16)
    weights = np.array(trellis.decode(w, mx.array(s), table, step)).reshape(n_exp, units, out)
    codes = _packed(w.reshape(n_exp, units, -1), step)
    make = {"group_size": group, "pack_bits": step, "in_features": units}
    whole = vq_switch.VQSwitchByInput(
        mx.array(codes), table, mx.array(s.reshape(n_exp, units, -1)), **make)
    alive = ~dead
    row_table = vq_switch.skipzero_row_table(
        mx.array(np.packbits(alive, axis=-1, bitorder="little")), n_exp, units)
    compact = vq_switch.VQSwitchByInput(
        mx.array(codes[alive]), table, mx.array(s.reshape(n_exp, units, -1)[alive]),
        row_table=row_table, **make)
    return weights, whole, compact


@pytest.mark.parametrize("step", [6, 5, 4])
@pytest.mark.parametrize("units,out,group", [(1024, 768, 256), (7168, 1536, 512)])
@pytest.mark.parametrize("tokens,gemm_from", [(1, 6144), (4, 6144), (300, 6144), (150, 1)])
@pytest.mark.parametrize("ordered", [False, True])
def test_by_input_multiplies_the_nonzero_inputs_only(step, units, out, group, tokens,
                                                     gemm_from, ordered, monkeypatch):
    monkeypatch.setattr(vq_switch, "_BY_INPUT_GEMM_MIN_N", gemm_from)
    n_exp, rng = 2, np.random.default_rng(2)
    dead = rng.random((n_exp, units)) < 0.3
    weights, whole, compact = _modules(step, n_exp, units, out, group, dead)
    picks = np.stack([rng.permutation(n_exp) for _ in range(tokens)]).astype(np.uint32)
    shape = (tokens, n_exp, 1, units)
    x = rng.standard_normal(shape) * (rng.random(shape) < .2)
    x[:, :, 0][dead[picks]] = 0             # a dead unit's row in fc1 is dead too
    x = x.astype(np.float16)
    if ordered:                             # as a caller that sorted its pairs by expert
        x, picks = x[:, :1], np.sort(picks[:, :1], axis=0)
        x[:, 0, 0][dead[picks[:, 0]]] = 0
    want = np.einsum("tki,tkio->tko", x[:, :, 0].astype(np.float64), weights[picks])
    for module in (whole, compact):
        assert (module.input_dims, module.output_dims, module.num_experts) == (units, out, n_exp)
        got = np.array(module(mx.array(x), mx.array(picks), sorted_indices=ordered))
        assert got.shape == (*picks.shape, 1, out)
        assert np.abs(got[:, :, 0] - want).max() < 2e-3 * np.abs(want).max()
        parts = module.partials(mx.array(x), mx.array(picks), sorted_indices=ordered)
        np.testing.assert_array_equal(np.array(parts), got[None])


@pytest.mark.parametrize("tokens", [1, 4, 700])
def test_dead_rows_come_out_zero_without_stored_codes(tokens):
    n_exp, out, width, rng = 3, 96, 768, np.random.default_rng(3)
    rows, s, table = _case(1024, width, 256, n_exp, out)
    codes = _packed(trellis.encode(rows, s, table, 5).reshape(n_exp, out, -1), 5)
    scales, alive = np.array(s).reshape(n_exp, out, -1), rng.random((n_exp, out)) < 0.6
    make = {"group_size": 256, "pack_bits": 5, "in_features": width}
    whole = vq_switch.VQSwitchLinear(mx.array(codes), table, mx.array(scales), **make)
    compact = vq_switch.VQSwitchLinear(
        mx.array(codes[alive]), table, mx.array(scales[alive]),
        row_table=vq_switch.skipzero_row_table(
            mx.array(np.packbits(alive, axis=-1, bitorder="little")), n_exp, out), **make)
    x = mx.array(rng.standard_normal((tokens, 1, 1, width)).astype(np.float16))
    picks = np.stack([rng.permutation(n_exp)[:2] for _ in range(tokens)]).astype(np.uint32)
    want = np.array(whole(x, mx.array(picks)))[:, :, 0] * alive[picks]
    np.testing.assert_array_equal(np.array(compact(x, mx.array(picks)))[:, :, 0], want)


def test_byte_table_is_the_table_to_half_a_unit():
    table = mx.array((np.random.default_rng(0).standard_normal((1024, 2)) * 0.3).astype(np.float16))
    packed = np.array(vq_switch._byte_table(table))
    unit = packed[-4:].view(np.float32)[0]
    assert unit == pytest.approx(np.abs(np.array(table)).max() / 127, rel=1e-3)
    assert np.abs(packed[:-4].reshape(-1, 2) * unit - np.array(table)).max() <= 0.501 * unit
