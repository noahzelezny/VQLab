"""fit/dspark: anchors cover only completion positions, request clipping,
the online trunk pass, accepted-run counting, the train loop (seeded,
resumable to the same next step, snapshots in the mtp-dspark-init layout)
and eval over our sidecars and a published head on one table."""
from __future__ import annotations

import dataclasses
import json

import mlx.core as mx
import numpy as np
import pytest
from dspark_fixtures import BLOCK, NOISE, TARGETS, WINDOW, dataset, tiny
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.core.artifacts.artifact import read_header
from vqlab.fit import distill_train as dt
from vqlab.fit import dspark
from vqlab.fit import dspark_data as data
from vqlab.fit import dspark_drafter as dd


def test_anchors_only_draft_completion_tokens():
    ids = np.arange(20)
    a = dspark.anchors_of(ids, 12, 20, BLOCK)
    assert a.pos.tolist() == list(range(11, 18))           # p in [c0-1, c1-3]
    assert a.first.tolist() == list(range(12, 19))         # t_{p+1}
    assert np.array_equal(a.prev[:, 0], a.first)           # id_0 = t_{p+1}
    q = a.pos[:, None] + 1 + np.arange(BLOCK)              # the trunk position scored
    assert np.all(q[a.valid > 0] + 1 >= 13)                # predicts a completion token
    assert np.all(q[a.valid > 0] + 1 <= 19)                # ... never past the row
    assert a.valid[-1].tolist() == [1, 0, 0, 0]
    assert a.tpos.min() == 1 and a.tpos.max() == 20 - 12 - 1


def test_clip_request_keeps_its_last_tokens():
    ids, c0 = dspark.clip_request(np.arange(30), 20, 8)
    assert ids[0] == 12 and c0 == 8 and ids[c0] == 20
    assert dspark.clip_request(np.arange(30), 5, 8)[1] == 5


def test_accepted_runs():
    top1 = np.array([[1, 2, 3, 4]] * 3)
    nxt = np.array([[1, 2, 3, 4], [1, 9, 3, 4], [1, 2, 3, 4]])
    drafted = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 0, 4]])
    runs = dspark.accepted_runs(drafted, top1, nxt, np.ones((3, 4)))
    # all four; the real token left the trunk's argmax after depth 1; a miss at depth 2
    assert runs.tolist() == [4, 2, 2]
    # the ceiling: a drafter that drafts the argmax still stops where the row left it
    assert dspark.accepted_runs(top1, top1, nxt, np.ones((3, 4))).tolist() == [4, 2, 4]


def test_trunk_pass_shapes_and_targets(tmp_path, cpu):
    t = tiny(tmp_path)
    ids = np.random.default_rng(0).integers(0, NOISE, 16)
    tp = dspark.trunk_pass(t.trunk, ids, 10, TARGETS, top_k=8)
    assert tp.main_h.shape == (16, 2 * 32) and tp.t_idx.shape == (6, 8)
    lp = t.trunk.text(mx.array(ids[None]))[0, 9:15].astype(mx.float32)
    assert np.array_equal(np.array(dd.trunk_top1(tp.t_idx, tp.t_lp)),
                          np.array(mx.argmax(lp, axis=-1)))
    # the last target layer's output is the final norm's input
    core = t.trunk.core
    h = core.embed_tokens(mx.array(ids[None]))
    for lay in core.layers:
        h = lay(h, mask="causal" if not lay.is_linear else None)
    assert np.allclose(np.array(tp.main_h[:, 32:]), np.array(h[0]), atol=1e-4)


def _cfg(t, ds, **kw) -> dspark.TrainConfig:
    base = {"window": WINDOW, "target_layers": TARGETS, "anchor_group": 3, "ckpt_every": 1,
            "snapshot_every": 1, "lr": 1e-3}
    return dspark.TrainConfig(model=str(t.artifact), data=str(ds), **(base | kw))


@pytest.fixture
def setup(tmp_path, cpu):
    t = tiny(tmp_path)
    ds = dataset(tmp_path / "data", [(f"r{i}", 6, 7) for i in range(6)])
    return t, ds


def _run(t, ds, run, cfg):
    run.mkdir(parents=True, exist_ok=True)
    dd.init_sidecar(t.artifact, run / dspark.INIT, cfg.seed, BLOCK, cfg.target_layers,
                    cfg.window, NOISE, 4, 24, cfg.stages, cfg.target_norm)
    return dspark.train(t.trunk, data.Dataset(ds), run, cfg)


def _snap(run, step):
    tensors = dd.read_sidecar(dt.snapshot(run, step))[0]
    return {k: np.array(v.astype(mx.float32)) for k, v in tensors.items()}


def test_resume_gives_the_same_next_step(setup, tmp_path):
    t, ds = setup
    whole = tmp_path / "whole"
    _run(t, ds, whole, _cfg(t, ds, max_steps=2))
    part = tmp_path / "part"
    _run(t, ds, part, _cfg(t, ds, max_steps=1))
    state = _run(t, ds, part, _cfg(t, ds, max_steps=2))
    assert state.step == 2 and len(dt.losses(part)) == 2
    a, b = _snap(whole, 2), _snap(part, 2)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert dt.losses(whole) == dt.losses(part)


def test_seed_fixes_the_run(setup, tmp_path):
    t, ds = setup
    for name, seed in (("a", 1234), ("b", 1234), ("c", 7)):
        _run(t, ds, tmp_path / name, _cfg(t, ds, max_steps=1, seed=seed))
    a, b, c = (_snap(tmp_path / n, 1) for n in "abc")
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert any(not np.array_equal(a[k], c[k]) for k in a)


def test_training_lowers_the_loss_and_snapshots_the_layout(setup, tmp_path):
    t, ds = setup
    run = tmp_path / "run"
    _run(t, ds, run, _cfg(t, ds, max_steps=12, lr=3e-3))
    losses = [x for _, x in dt.losses(run)]
    assert np.mean(losses[-3:]) < np.mean(losses[:3])
    h0 = read_header(run / dspark.INIT, metadata=True)
    h1 = read_header(dt.snapshot(run, 12), metadata=True)
    assert {k: v["shape"] for k, v in h0.items() if k != "__metadata__"} == \
        {k: v["shape"] for k, v in h1.items() if k != "__metadata__"}
    meta = h1["__metadata__"]
    assert (meta["trained"], meta["step"], meta["dspark_window"]) == ("true", "12", str(WINDOW))


def test_check_run_refuses_a_changed_resume(setup, tmp_path):
    t, ds = setup
    run = tmp_path / "r"
    run.mkdir()
    cfg = _cfg(t, ds, max_steps=1)
    dspark.check_run(run, cfg, resume=False)
    dt.State(step=1).write(run)
    with pytest.raises(SystemExit, match="give --resume"):
        dspark.check_run(run, cfg, resume=False)
    with pytest.raises(SystemExit, match="different config"):
        dspark.check_run(run, dataclasses.replace(cfg, window=8), resume=True)
    dspark.check_run(run, cfg, resume=True)


def test_a_constant_lr_run_resumes_longer(setup, tmp_path):
    t, ds = setup
    run = tmp_path / "run"
    cfg = _cfg(t, ds, max_steps=1)
    run.mkdir()
    dspark.check_run(run, cfg, resume=False)
    _run(t, ds, run, cfg)
    longer = dataclasses.replace(cfg, max_steps=2)
    with pytest.raises(SystemExit, match="max_steps"):     # a decaying lr: its curve is fixed
        dspark.check_run(run, dataclasses.replace(longer, lr_schedule="cosine"), resume=True)
    dspark.check_run(run, longer, resume=True)
    assert json.loads((run / dspark.RUN_JSON).read_text())["max_steps"] == 2
    assert _run(t, ds, run, longer).step == 2


def test_eval_scores_any_drafter_on_the_held_out_rows(setup, tmp_path):
    t, ds = setup
    run = tmp_path / "run"
    _run(t, ds, run, _cfg(t, ds, max_steps=1))
    d = data.Dataset(ds)
    ev = dspark.EvalSet(d, d.split(data.VALID), 64, 3, 1)
    rep = dspark.score(dd.from_sidecar(t.trunk, dt.snapshot(run, 1)), t.trunk, ev)
    n = sum(r.length - r.completion[0] - 1 for r in ev.rows)
    assert rep["all"]["anchors"] == n
    assert len(rep["all"]["per_depth"]) == BLOCK
    assert set(rep) - {"all"} <= {"thinking", "tool_args", "text", "prompt", "plan",
                                  "tool_result"}
    assert 0 <= rep["all"]["mean_run"] <= rep["all"]["ceiling_run"] <= BLOCK


def test_eval_targets_put_every_drafter_on_one_table(setup, tmp_path):
    t, ds = setup
    run = tmp_path / "run"
    _run(t, ds, run, _cfg(t, ds, max_steps=2))
    a = dspark.parser().parse_args(["eval", "--model", "m", "--data", "d", "--json-out", "j",
                                    "--run", str(run), "--sidecar", str(t.init),
                                    "--qwen3-dspark", str(tmp_path / "pub"),
                                    "--mtp-head", str(tmp_path / "mtp.safetensors")])
    got = dspark.eval_targets(a)
    assert [(lbl, k) for lbl, _, k in got] == [("run@1", "sidecar"), ("run@2", "sidecar"),
                                              (t.init.name, "sidecar"),
                                              ("pub", "qwen3"), ("mtp.safetensors", "mtp")]
    a.sidecar = [str(t.init), str(tmp_path / "other" / t.init.name)]
    with pytest.raises(SystemExit, match="share the label"):
        dspark.eval_targets(a)


def test_accum_rows_take_one_step_on_the_mean_anchor_gradient(setup, tmp_path):
    t, ds = setup
    cfg = _cfg(t, ds, max_steps=1, accum_rows=2)
    run = tmp_path / "run"
    _run(t, ds, run, cfg)
    # by hand: the two rows' groups, gradients summed, / every anchor, one Adam step
    drafter, info = dspark.new_drafter(t.trunk, run, cfg)
    d = data.Dataset(ds)
    rows = d.split(data.TRAIN)
    vg = nn.value_and_grad(
        drafter, lambda b: dd.loss_sum(drafter, t.trunk, b, cfg.conf_weight))
    total, n, acc = 0.0, 0, None
    for i in dt.batch_rows(len(rows), 2, cfg.seed, 0):
        for b in dspark.row_batches(t.trunk, drafter, d, rows[int(i)], cfg):
            loss, g = vg(b)
            g = dict(tree_flatten(g))
            acc = g if acc is None else {k: acc[k] + g[k] for k in acc}
            total, n = total + float(loss.item()), n + int(b.anchors.shape[0])
    opt = dt.make_adam(cfg.lr, dict(tree_flatten(drafter.parameters())))
    params = dt.adam_step(dict(tree_flatten(drafter.parameters())),
                          {k: v / n for k, v in acc.items()}, opt)
    drafter.update(tree_unflatten(list(params.items())))
    want = tmp_path / "want.safetensors"
    dd.save_sidecar(want, params, info["dtypes"], dd.trained_metadata(info["meta"], 1, None))
    got = _snap(run, 1)
    ref = {k: np.array(v.astype(mx.float32)) for k, v in dd.read_sidecar(want)[0].items()}
    assert all(np.allclose(got[k], ref[k], atol=1e-6) for k in ref)
    # loss.jsonl: one record per optimizer step, its rows and anchors
    recs = [json.loads(ln) for ln in (run / dt.LOSS_LOG).read_text().splitlines()]
    assert len(recs) == 1 and set(recs[0]) == {"step", "loss", "rows", "anchors"}
    assert (recs[0]["step"], recs[0]["rows"], recs[0]["anchors"]) == (1, 2, n)
    assert recs[0]["loss"] == pytest.approx(total / n, rel=1e-6)


def test_accum_rows_count_optimizer_steps():
    cfg = dspark.TrainConfig(model="m", data="d", epochs=3, accum_rows=4)
    assert cfg.steps(10) == 8                      # ceil(3 x 10 / 4)
    assert dataclasses.replace(cfg, max_steps=5).steps(10) == 5


def test_resume_with_accum_rows_gives_the_same_next_step(setup, tmp_path):
    t, ds = setup
    whole = tmp_path / "whole"
    _run(t, ds, whole, _cfg(t, ds, max_steps=2, accum_rows=2))
    part = tmp_path / "part"
    part.mkdir()
    dspark.check_run(part, _cfg(t, ds, max_steps=1, accum_rows=2), resume=False)
    _run(t, ds, part, _cfg(t, ds, max_steps=1, accum_rows=2))
    with pytest.raises(SystemExit, match=r"different config.*accum_rows"):
        dspark.check_run(part, _cfg(t, ds, max_steps=1, accum_rows=3), resume=True)
    state = _run(t, ds, part, _cfg(t, ds, max_steps=2, accum_rows=2))
    assert state.step == 2 and len(dt.losses(part)) == 2
    a, b = _snap(whole, 2), _snap(part, 2)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert dt.losses(whole) == dt.losses(part)


def test_a_run_from_before_the_settings_resumes_and_refuses_a_change(setup, tmp_path):
    t, ds = setup
    run = tmp_path / "old"
    run.mkdir()
    cfg = _cfg(t, ds, max_steps=1)
    rec = {"schema": dspark.RUN_SCHEMA, **json.loads(json.dumps(dataclasses.asdict(cfg)))}
    del rec["stages"], rec["target_norm"]                 # run.json as e74ec1e1 wrote it
    (run / dspark.RUN_JSON).write_text(json.dumps(rec))
    dt.State(step=1).write(run)
    dspark.check_run(run, cfg, resume=True)
    for changed in ({"stages": 3}, {"target_norm": True}):
        with pytest.raises(SystemExit, match=f"different config.*{next(iter(changed))}"):
            dspark.check_run(run, dataclasses.replace(cfg, **changed), resume=True)


def test_train_with_three_stages_and_target_norm(setup, tmp_path):
    t, ds = setup
    run = tmp_path / "run"
    _run(t, ds, run, _cfg(t, ds, max_steps=3, stages=3, target_norm=True, lr=3e-3))
    snap = _snap(run, 3)
    meta = read_header(dt.snapshot(run, 3), metadata=True)["__metadata__"]
    assert (meta["dspark_num_stages"], meta["dspark_target_norm"]) == ("3", "true")
    assert any(not np.all(snap[f"mtp.0.target_norms.{i}.weight"] == 1.0)
               for i in range(len(TARGETS)))
    assert "mtp.2.confidence_head.proj.weight" in snap
    with pytest.raises(SystemExit, match="stages"):
        dspark.new_drafter(t.trunk, run, _cfg(t, ds, max_steps=3, target_norm=True))
