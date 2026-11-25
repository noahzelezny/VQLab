"""fit/mtp_tune: two packed MTP heads tuned in one run on the same rows:
only their affine scales and biases move, the loss falls, each snapshot is
a sidecar the head loader and `fit dspark eval --mtp-head` take, and the
chunked, cached forward the gradient runs through is the head's own."""
from __future__ import annotations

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
    whole, g1 = mtp_tune.row_grads(arm, t.trunk, tp, ids, a)
    monkeypatch.setattr(mtp_tune, "CHUNK", 4)
    chunked, g2 = mtp_tune.row_grads(arm, t.trunk, tp, ids, a)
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
        assert moved and moved <= set(arm.masters)    # the packed weights never move
        # the snapshot is a sidecar: it loads, keeps the pack, and is the tuned head
        again = MtpDrafter.load(t.trunk, dt.snapshot(run, 6))
        saved = dict(tree_flatten(again.head.block.parameters()))
        assert all(bool(mx.array_equal(saved[k], after[k])) for k in after)
        rows = ds.split(data.VALID) or ds.split(data.TRAIN)[:1]
        rep = dspark.score(again, t.trunk, dspark.EvalSet(ds, rows, 64, 3, 1))
        assert 0 <= rep["all"]["mean_run"] <= 1


def test_head_specs_are_labelled_and_distinct():
    assert mtp_tune.labelled(["a=/x/q6", "b=/x/q4"])[1][0] == "b"
    for bad in (["q6"], ["a=/x", "a=/y"], ["=p"]):
        with pytest.raises(SystemExit):
            mtp_tune.labelled(bad)
