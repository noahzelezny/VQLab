"""fit/mtp_tune: two packed MTP heads tuned in one run on the same rows:
only their affine scales and biases move, the loss falls, each snapshot is
a sidecar the head loader and `fit dspark eval --mtp-head` take, and the
chunked, cached forward the gradient runs through is the head's own."""
from __future__ import annotations

import dataclasses
import json

import mlx.core as mx
import numpy as np
import pytest
from dspark_fixtures import dataset, tiny
from mlx.utils import tree_flatten

from vqlab.fit import distill_train as dt
from vqlab.fit import dspark, mtp_tune
from vqlab.fit import dspark_data as data
from vqlab.fit.dspark_mtp import MtpDrafter
from vqlab.mtp import registry


def _packed_head(t, path, bits):
    """A random MTP head for the tiny trunk, packed at `bits`."""
    spec = registry.resolve(t.trunk.text)
    head = spec.head_cls()(t.trunk.text, spec.arch_module(t.trunk.text))
    head.norm_e, head.norm_h, head.norm_out = (head._norm(mx.zeros(head.D), 1.0)
                                               for _ in range(3))
    head.fc = mx.random.normal((head.D, 2 * head.D)) * 0.1
    if bits:                                   # 0: left unpacked, as `mtp-pack --bits 0`
        head.quantize(bits=bits, group_size=32)
    head.save(path, bits, 32)
    return path


@pytest.fixture
def setup(tmp_path, cpu, monkeypatch):
    t = tiny(tmp_path)
    # the head's own MLP widths (its block is built from the trunk's args): every
    # linear's input a multiple of the pack's group size, as the real heads' are
    monkeypatch.setattr(t.trunk.args, "moe_intermediate_size", 32)
    monkeypatch.setattr(t.trunk.args, "shared_expert_intermediate_size", 32)
    ds = data.Dataset(dataset(tmp_path / "data", [(f"r{i}", 6, 9) for i in range(8)]))
    mx.random.seed(0)
    heads = [("q6", _packed_head(t, tmp_path / "q6.safetensors", 6)),
             ("q4", _packed_head(t, tmp_path / "q4.safetensors", 4))]
    return t, ds, heads


def _row(t, ds):
    r = ds.split(data.TRAIN)[0]
    ids, c0 = ds.ids(r), r.completion[0]
    a = dspark.anchors_of(ids, c0, len(ids), 1)
    tp = dspark.trunk_pass(t.trunk, ids, c0, (t.trunk.args.num_hidden_layers - 1,))
    return tp, ids, a


def test_only_affine_scales_and_biases_train(setup):
    t, _, heads = setup
    arm = mtp_tune.Arm.load(t.trunk, *heads[1], lr=1e-3)
    assert arm.masters and all(k.endswith((".scales", ".biases")) for k in arm.masters)
    assert any("switch_mlp" in k for k in arm.masters)        # the experts too
    assert all(v.dtype == mx.float32 for v in arm.masters.values())
    assert arm.recipe[:2] == (4, 32)


def test_the_chunked_forward_is_the_one_pass_forward(setup, monkeypatch):
    """One chunk over the whole row is the plain forward; smaller chunks
    on the cache give the same loss, and a gradient for every trainable."""
    t, ds, heads = setup
    arm = mtp_tune.Arm.load(t.trunk, *heads[0], lr=1e-3)
    tp, ids, a = _row(t, ds)
    g1: dict = {}
    g2: dict = {}
    whole = mtp_tune.row_grads(arm, t.trunk, tp, ids, a, g1).first
    monkeypatch.setattr(mtp_tune, "CHUNK", 4)
    chunked = mtp_tune.row_grads(arm, t.trunk, tp, ids, a, g2).first
    again = mtp_tune.row_grads(arm, t.trunk, tp, ids, a, g2).first   # adds into the sums
    assert abs(again - chunked) < 1e-6 * chunked
    k = next(iter(g1))
    assert np.allclose(np.array(g2[k]), 2 * np.array(g1[k]), rtol=2e-2, atol=1e-6)
    assert np.isfinite(whole) and whole > 0
    assert abs(whole - chunked) < 1e-3 * whole
    assert set(g1) == set(g2) == set(arm.masters)
    assert any(float(mx.abs(v).max()) > 0 for v in g1.values())


def test_two_heads_tune_in_one_run_and_their_snapshots_are_heads(setup, tmp_path):
    t, ds, heads = setup
    out = tmp_path / "run"
    arms = [mtp_tune.Arm.load(t.trunk, label, path, lr=3e-3) for label, path in heads]
    before = {arm.label: dict(tree_flatten(arm.head.block.parameters())) for arm in arms}
    mtp_tune.train(t.trunk, ds, arms, out, max_steps=6, accum_rows=2, seed=1234,
                   snapshot_every=3, max_request=64)
    for arm in arms:
        run = out / arm.label
        assert dt.kept_steps(run) == [3, 6]
        log = (run / dt.LOSS_LOG).read_text().splitlines()
        losses = [json.loads(line)["loss"] for line in log]
        assert len(losses) == 6 and losses[-1] < losses[0]
        after = dict(tree_flatten(arm.head.block.parameters()))
        moved = {k for k in after
                 if not bool(mx.array_equal(after[k], before[arm.label][k]))}
        trained = {k.removeprefix("block.") for k in arm.masters}
        assert moved and moved <= trained             # the packed weights never move
        # the snapshot is a sidecar: it loads, keeps the pack, and is the tuned head
        again = MtpDrafter.load(t.trunk, dt.snapshot(run, 6))
        saved = dict(tree_flatten(again.head.block.parameters()))
        assert all(bool(mx.array_equal(saved[k], after[k])) for k in after)
        rows = ds.split(data.VALID) or ds.split(data.TRAIN)[:1]
        rep = dspark.score(again, t.trunk, dspark.EvalSet(ds, rows, 64, 3, 1))
        assert 0 <= rep["all"]["mean_run"] <= 1


def test_weights_train_on_an_unpacked_head_and_its_packed_copy_is_a_head(setup, tmp_path):
    """--train weights: every weight of the head's layer moves, a packed
    head is refused, and each snapshot's --pack-bits copy loads as a packed
    head close to the float one."""
    t, ds, heads = setup
    with pytest.raises(SystemExit, match="needs an unpacked head"):
        mtp_tune.Arm.load(t.trunk, *heads[0], lr=1e-3, train=mtp_tune.WEIGHTS)
    flo = _packed_head(t, tmp_path / "float.safetensors", 0)
    arm = mtp_tune.Arm.load(t.trunk, "w", flo, lr=3e-3, train=mtp_tune.WEIGHTS, pack_bits=6)
    assert any(k.endswith("q_proj.weight") for k in arm.masters)
    assert any("switch_mlp" in k and k.endswith(".weight") for k in arm.masters)
    before = {k: mx.array(v) for k, v in tree_flatten(arm.head.block.parameters())}
    tp, ids, a = _row(t, ds)
    loss_before = mtp_tune.row_grads(arm, t.trunk, tp, ids, a, {}).first   # one fixed row
    out = tmp_path / "run"
    mtp_tune.train(t.trunk, ds, [arm], out, max_steps=8, accum_rows=2, seed=1234,
                   snapshot_every=4, max_request=64, warmup_steps=2)
    after = dict(tree_flatten(arm.head.block.parameters()))
    assert not bool(mx.array_equal(after["self_attn.q_proj.weight"],
                                   before["self_attn.q_proj.weight"]))
    assert mtp_tune.row_grads(arm, t.trunk, tp, ids, a, {}).first < loss_before
    assert len((out / "w" / dt.LOSS_LOG).read_text().splitlines()) == 8
    snap = dt.snapshot(out / "w", 8)
    q6 = mtp_tune.packed(snap, 6)
    assert q6.name == "step_000008.q6.safetensors" and q6.exists()
    rows = ds.split(data.VALID) or ds.split(data.TRAIN)[:1]
    ev = dspark.EvalSet(ds, rows, 64, 3, 1)
    scores = [dspark.score(MtpDrafter.load(t.trunk, f), t.trunk, ev)["all"]["mean_run"]
              for f in (snap, q6)]
    assert all(0 <= x <= 1 for x in scores)
    packed_head = MtpDrafter.load(t.trunk, q6).head
    assert "scales" in packed_head.block.self_attn.q_proj     # packed, not float


def test_train_all_moves_the_projection_and_norms_too(setup, tmp_path):
    """--train all: the head's fc and its three norms train beside its
    layer, the head that runs is the one being updated, and a snapshot
    holds the trained fc and norms."""
    t, ds, _ = setup
    flo = _packed_head(t, tmp_path / "float.safetensors", 0)
    layer = mtp_tune.Arm.load(t.trunk, "w", flo, lr=3e-3, train=mtp_tune.WEIGHTS)
    arm = mtp_tune.Arm.load(t.trunk, "a", flo, lr=3e-3, train=mtp_tune.ALL)
    extra = set(arm.masters) - set(layer.masters)
    assert extra == {"fc", "norm_e.weight", "norm_h.weight", "norm_out.weight"}
    fc0, gain0 = mx.array(arm.head.fc), mx.array(arm.head.norm_h.weight)
    tp, ids, a = _row(t, ds)
    g: dict = {}
    loss_before = mtp_tune.row_grads(arm, t.trunk, tp, ids, a, g).first
    assert all(float(mx.abs(g[k]).max()) > 0 for k in extra)       # a gradient for each
    out = tmp_path / "run"
    mtp_tune.train(t.trunk, ds, [arm], out, max_steps=8, accum_rows=2, seed=1234,
                   snapshot_every=8, max_request=64)
    assert not bool(mx.array_equal(arm.head.fc, fc0))
    assert not bool(mx.array_equal(arm.head.norm_h.weight, gain0))
    assert arm.head.fc is arm.tuned.fc                             # one tensor, not two
    assert mtp_tune.row_grads(arm, t.trunk, tp, ids, a, {}).first < loss_before
    saved = MtpDrafter.load(t.trunk, dt.snapshot(out / "a", 8)).head
    assert bool(mx.array_equal(saved.fc, arm.head.fc))
    assert bool(mx.array_equal(saved.norm_h.weight, arm.head.norm_h.weight))
    # the layer-only arm leaves them alone
    mtp_tune.train(t.trunk, ds, [layer], out, max_steps=2, accum_rows=2, seed=1234,
                   snapshot_every=2, max_request=64)
    assert bool(mx.array_equal(layer.head.fc, fc0))


def test_served_probs_are_the_samplers_distribution():
    lp = mx.log(mx.array([[0.04, 0.9, 0.06, 1e-9], [0.25, 0.25, 0.25, 0.25]]))
    p = np.array(mtp_tune.served_probs(lp, 0.95, 20))
    # top_p 0.95: 0.9 then 0.06 reach it; the slots keep their places
    assert np.allclose(p[0], [0, 0.9375, 0.0625, 0], atol=1e-6)
    assert np.allclose(np.array(mtp_tune.served_probs(lp, 1.0, 2)).sum(-1), 1.0)
    assert (np.array(mtp_tune.served_probs(lp, 1.0, 2)) > 0).sum(-1).tolist() == [2, 2]


def test_rejected_is_the_rejection_probability():
    """A head that IS the served trunk is never rejected; one putting all
    its mass elsewhere always is; half the mass on the right token, half."""
    t_idx = mx.array([[3, 5]])
    t_lp = mx.log(mx.array([[1.0 - 1e-6, 1e-6]]))
    def z(**mass):
        v = np.full(8, 1e-9)
        for k, m in mass.items():
            v[int(k[1:])] = m
        return mx.log(mx.array(v / v.sum()))[None]
    assert float(mtp_tune.rejected(z(t3=1.0), t_idx, t_lp, 0.95, 20)[0]) < 1e-4
    assert float(mtp_tune.rejected(z(t7=1.0), t_idx, t_lp, 0.95, 20)[0]) > 1 - 1e-4
    assert abs(float(mtp_tune.rejected(z(t3=0.5, t7=0.5), t_idx, t_lp, 0.95, 20)[0]) - 0.5) < 1e-4


def test_the_acceptance_loss_trains_the_head(setup, tmp_path):
    t, ds, _ = setup
    flo = _packed_head(t, tmp_path / "float.safetensors", 0)
    arm = dataclasses.replace(mtp_tune.Arm.load(t.trunk, "w", flo, lr=3e-3, train=mtp_tune.ALL),
                              loss=mtp_tune.ACCEPT)
    tp, ids, a = _row(t, ds)
    before = mtp_tune.row_grads(arm, t.trunk, tp, ids, a, {}).first
    assert 0 < before / len(a.pos) < 1                       # a probability per anchor
    mtp_tune.train(t.trunk, ds, [arm], tmp_path / "run", max_steps=8, accum_rows=2, seed=1234,
                   snapshot_every=8, max_request=64)
    assert mtp_tune.row_grads(arm, t.trunk, tp, ids, a, {}).first < before


def _chained_arm(t, sidecar, lr):
    arm = mtp_tune.Arm.load(t.trunk, "w", sidecar, lr=lr, train=mtp_tune.ALL)
    return dataclasses.replace(arm, chain=(1.0, 0.5))


def _branch_by_hand(arm, t, tp, ids, a, depth):
    """Draft `depth` + 1's output per anchor the slow way: the committed
    rows up to the anchor on a real cache, then ONE row appended per chained
    draft, on a fresh cache each time."""
    head, nxt, outs = arm.head, mx.array(ids[1:], dtype=mx.int32), []
    for p in a.pos[:len(a.pos) - depth].tolist():
        cache = arm.new_cache()
        out = head.draft_hidden(tp.main_h[None, :p + 1], nxt[None, :p + 1], cache)[:, -1:]
        for k in range(1, depth + 1):
            out = head.chain_hidden(out, mx.array(ids[p + 1 + k:p + 2 + k])[None], cache)
        outs.append(out[0, 0])
    return mx.stack(outs)


def test_the_one_pass_chained_drafts_are_the_appended_rows(setup, tmp_path, monkeypatch):
    """Branch computes, for every row of a chunk at once, what appending
    one row per chained draft after each anchor computes; so draft k+1's
    loss is that of those rows against the trunk k positions on, in any
    chunking."""
    t, ds, _ = setup
    flo = _packed_head(t, tmp_path / "float.safetensors", 0)
    arm = _chained_arm(t, flo, 1e-3)
    tp, ids, a = _row(t, ds)
    by_hand = []
    for k in (1, 2):
        rows = mx.array(a.tpos[:len(a.pos) - k, 0] + k)
        by_hand.append(float(arm.anchor_loss(t.trunk, _branch_by_hand(arm, t, tp, ids, a, k),
                                             tp.t_idx[rows], tp.t_lp[rows])))
    g: dict = {}
    whole = mtp_tune.row_grads(arm, t.trunk, tp, ids, a, g)
    assert all(x > 0 for x in by_hand) and by_hand[0] != by_hand[1]
    assert np.allclose(whole.chained, by_hand, rtol=1e-3)
    assert set(g) == set(arm.masters)
    monkeypatch.setattr(mtp_tune, "CHUNK", 4)
    chunked = mtp_tune.row_grads(arm, t.trunk, tp, ids, a, {})
    assert np.allclose(chunked.chained, by_hand, rtol=1e-3)
    assert abs(chunked.first - whole.first) < 1e-3 * whole.first
    off = dataclasses.replace(arm, chain=())
    plain = mtp_tune.row_grads(off, t.trunk, tp, ids, a, {})
    assert plain.chained == () and abs(plain.first - chunked.first) < 1e-6 * plain.first


def test_the_chain_weights_train_the_later_drafts(setup, tmp_path):
    t, ds, _ = setup
    flo = _packed_head(t, tmp_path / "float.safetensors", 0)
    arm = _chained_arm(t, flo, 3e-3)
    tp, ids, a = _row(t, ds)
    before = mtp_tune.row_grads(arm, t.trunk, tp, ids, a, {})
    mtp_tune.train(t.trunk, ds, [arm], tmp_path / "run", max_steps=8, accum_rows=2, seed=1234,
                   snapshot_every=8, max_request=64)
    after = mtp_tune.row_grads(arm, t.trunk, tp, ids, a, {})
    assert after.first < before.first
    assert all(x < y for x, y in zip(after.chained, before.chained, strict=True))
    log = tmp_path / "run" / "w" / "loss.jsonl"
    rec = json.loads(log.read_text().splitlines()[-1])
    assert len(rec["chained"]) == 2 and all(x > 0 for x in rec["chained"])


def test_resume_continues_from_the_newest_snapshot(setup, tmp_path):
    t, ds, _ = setup
    flo = [("w", _packed_head(t, tmp_path / "float.safetensors", 0))]
    out = tmp_path / "run"
    assert mtp_tune.resume_point(out, flo, resume=True) == (flo, 0)     # nothing yet
    arm = mtp_tune.Arm.load(t.trunk, *flo[0], lr=1e-3, train=mtp_tune.WEIGHTS)
    mtp_tune.train(t.trunk, ds, [arm], out, max_steps=4, accum_rows=2, seed=1234,
                   snapshot_every=2, max_request=64)
    with pytest.raises(SystemExit, match="--resume"):
        mtp_tune.resume_point(out, flo, resume=False)
    again, start = mtp_tune.resume_point(out, flo, resume=True)
    assert start == 4 and again == [("w", dt.snapshot(out / "w", 4))]
    arm2 = mtp_tune.Arm.load(t.trunk, *again[0], lr=1e-3, train=mtp_tune.WEIGHTS)
    was = dict(tree_flatten(arm.head.block.parameters()))
    now = dict(tree_flatten(arm2.head.block.parameters()))
    assert all(bool(mx.array_equal(was[k], now[k])) for k in was)     # the step-4 head
    mtp_tune.train(t.trunk, ds, [arm2], out, max_steps=6, accum_rows=2, seed=1234,
                   snapshot_every=2, max_request=64, start=start)
    steps = [json.loads(x)["step"] for x in (out / "w" / dt.LOSS_LOG).read_text().splitlines()]
    assert steps == [1, 2, 3, 4, 5, 6] and dt.kept_steps(out / "w") == [2, 4, 6]


def test_head_specs_are_labelled_and_distinct():
    assert mtp_tune.labelled(["a=/x/q6", "b=/x/q4"])[1][0] == "b"
    for bad in (["q6"], ["a=/x", "a=/y"], ["=p"]):
        with pytest.raises(SystemExit):
            mtp_tune.labelled(bad)
