"""fit/distill_seen.py: --skip-seen-from replays earlier runs' draws with the
trainer's own order and trains on the rest."""
import numpy as np
import pytest

from vqlab.fit import distill_seen as S
from vqlab.fit import distill_train as T
from vqlab.fit import targets, vq_train
from vqlab.fit.vq_train import DistillError
from vqlab.selftest import synthetic_model as sm
from vqlab.util.fs import write_json
from vqlab.util.hashing import sha256_file

pytestmark = pytest.mark.usefixtures("cpu")

SIZES, ROWS, BATCH = (8, 16), (12, 5), 2


def test_the_f217_runs_leave_365_unseen_rows():
    """run-main (seed 1234, 128 steps) and run-ext (seed 1235, 32 steps)
    over the F217 buckets, replayed by the trainer's own schedule. This pins
    the permutation implementation: a change to batch_rows or
    BucketSchedule.order changes every replay of a recorded run."""
    sched = T.BucketSchedule.plan((4096, 8192), (595, 47), 2)
    counts = [np.zeros(n, int) for n in sched.n_rows]
    for seed, steps in ((1234, 128), (1235, 32)):
        for s in range(steps):
            b, ids = sched.at(seed, s)
            np.add.at(counts[b], ids, 1)
    assert [int(np.count_nonzero(c)) for c in counts] == [258, 19]
    assert int(np.count_nonzero(counts[0] > 1)) == 24
    assert [int(np.count_nonzero(c == 0)) for c in counts] == [337, 28]


def _bucketed(tmp_path, sizes=SIZES, rows=ROWS, name="targets"):
    rng = np.random.default_rng(5)
    teacher = sm.tiny_lm()
    root = tmp_path / name
    for s, n in zip(sizes, rows, strict=True):
        sm.tiny_targets(teacher, rng.integers(0, sm.DISTILL_VOCAB, (n, s)).astype(np.int32),
                        root / targets.bucket_dir(s))
    targets.write_manifest(root, {"teacher": "t"}, sizes, dict(zip(sizes, rows, strict=True)),
                           0, 0, {})
    return root


def _fake_run(run, root, tg, seed, steps, seen=None, batch=BATCH):
    """A run's records as train writes them (no params: replay reads none)."""
    subset = seen.subset if seen else None
    sched = T.schedule(tg, batch, subset)
    run.mkdir(parents=True)
    rec = {"targets_meta_sha256": sha256_file(targets.meta_file(root)),
           "config": {"seed": seed, "batch_size": batch}}
    if sched is not None:
        rec["data"] = sched.as_json()
    if seen is not None:
        rec["skip_seen"] = seen.record
    write_json(run / T.RUN_JSON, rec)
    T.State(step=steps).write(run)
    return run


def _drawn(tg, seen, seed, steps, batch=BATCH):
    sched = T.schedule(tg, batch, seen.subset)
    if sched is None:
        return [np.concatenate([T.batch_rows(len(seen.subset[0]), batch, seed, s,
                                             seen.subset[0]) for s in range(steps)])]
    out = [[] for _ in sched.sizes]
    for s in range(steps):
        b, ids = sched.at(seed, s)
        out[b] += ids.tolist()
    return out


def _consumed(seen):
    return [set().union(*(src["consumed"][b] for src in seen.record["from"]))
            for b in range(len(seen.subset))]


def test_a_third_run_never_draws_a_consumed_row(tmp_path):
    root = _bucketed(tmp_path)
    tg = targets.open_targets(root)
    a = _fake_run(tmp_path / "a", root, tg, 1234, 4)
    b = _fake_run(tmp_path / "b", root, tg, 1235, 3)
    logs = []
    seen = S.skip_seen(f"{a},{b}:2", root, tg, logs.append)
    assert [src["steps"] for src in seen.record["from"]] == [4, 2]
    assert len(logs) == 2 and "unseen" in logs[0]
    used = _consumed(seen)
    assert seen.record["unseen"] == [n - len(u) for n, u in zip(ROWS, used, strict=True)]
    sched = T.schedule(tg, BATCH, seen.subset)
    epoch = sum(sched.steps)
    drawn = _drawn(tg, seen, 7, epoch)
    for b in range(2):
        assert not set(drawn[b]) & used[b]
        assert sorted(drawn[b]) == sorted(set(range(ROWS[b])) - used[b])   # once each
    assert sched.at(7, 0)[0] == 1                                          # longest first
    assert sched.as_json()["index_sha256"] == seen.record["index_sha256"]


def test_the_trainer_draws_only_the_subset(tmp_path, monkeypatch):
    root = _bucketed(tmp_path)
    tg = targets.open_targets(root)
    a = _fake_run(tmp_path / "a", root, tg, 1234, 5)
    seen = S.skip_seen(str(a), root, tg, lambda _m: None)
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    got = []
    real = targets.Targets.batch
    monkeypatch.setattr(targets.Targets, "batch",
                        lambda self, rows: got.append((self.seq_len, list(rows)))
                        or real(self, rows))
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=6, lr=1e-3, batch_size=BATCH,
                        ckpt_every=6, eval_every=0, canary_stop=False)
    (run := tmp_path / "c").mkdir()
    T.train(student, tg, run, cfg, [], lambda *_a: None, subset=seen.subset)
    used = dict(zip(SIZES, _consumed(seen), strict=True))
    assert len(got) == 6 and all(not set(r) & used[s] for s, r in got)


def test_composes_with_a_run_that_skipped_itself(tmp_path):
    root = _bucketed(tmp_path)
    tg = targets.open_targets(root)
    a = _fake_run(tmp_path / "a", root, tg, 1234, 4)
    first = S.skip_seen(str(a), root, tg, lambda _m: None)
    b = _fake_run(tmp_path / "b", root, tg, 99, 3, first)
    both = S.skip_seen(f"{a},{b}", root, tg, lambda _m: None)
    by_b = _drawn(tg, first, 99, 3)
    for k in range(2):
        assert set(both.record["from"][1]["consumed"][k]) == set(by_b[k])
        assert not set(by_b[k]) & set(first.record["from"][0]["consumed"][k])
        assert not set(both.subset[k]) & (set(by_b[k]) | _consumed(first)[k])


def test_an_unbucketed_cache(tmp_path):
    rows = np.random.default_rng(2).integers(0, sm.DISTILL_VOCAB, (9, 8)).astype(np.int32)
    cache = sm.tiny_targets(sm.tiny_lm(), rows, tmp_path / "one")
    tg = targets.open_targets(cache)
    a = _fake_run(tmp_path / "a", cache, tg, 1234, 2)
    seen = S.skip_seen(str(a), cache, tg, lambda _m: None)
    used = {int(r) for s in range(2) for r in T.batch_rows(9, BATCH, 1234, s)}
    assert set(seen.record["from"][0]["consumed"][0]) == used
    assert set(_drawn(tg, seen, 5, 5)[0].tolist()) == set(range(9)) - used
    b = _fake_run(tmp_path / "b", cache, tg, 3, 1, seen)
    again = S.skip_seen(f"{a},{b}", cache, tg, lambda _m: None)
    assert set(again.record["from"][1]["consumed"][0]) <= set(seen.subset[0].tolist())


def test_refusals(tmp_path):
    root = _bucketed(tmp_path)
    tg = targets.open_targets(root)
    other = _bucketed(tmp_path, rows=(11, 5), name="other")
    o = _fake_run(tmp_path / "o", other, targets.open_targets(other), 1, 2)
    with pytest.raises(DistillError, match="other targets"):
        S.skip_seen(str(o), root, tg, lambda _m: None)
    a = _fake_run(tmp_path / "a", root, tg, 1, 2)
    with pytest.raises(DistillError, match="committed 2 steps, not 5"):
        S.skip_seen(f"{a}:5", root, tg, lambda _m: None)
    (a / T.STATE).unlink()
    with pytest.raises(DistillError, match="committed no step"):
        S.skip_seen(str(a), root, tg, lambda _m: None)
    bad = _fake_run(tmp_path / "bad", root, tg, 1, 2, batch=3)
    rec = T.read_json(bad / T.RUN_JSON)
    rec["data"]["rows_per_step"] = [9, 9]                       # no longer replays
    write_json(bad / T.RUN_JSON, rec)
    with pytest.raises(DistillError, match="does not replay"):
        S.skip_seen(str(bad), root, tg, lambda _m: None)
    with pytest.raises(DistillError, match=r"no run\.json"):
        S.skip_seen(str(tmp_path / "missing"), root, tg, lambda _m: None)


def test_a_resume_must_name_the_same_skip(tmp_path):
    rec = {"schema": 1, "artifact": "x", "config": {}, "skip_seen": {"unseen": [1]}}
    (run := tmp_path / "r").mkdir()
    write_json(run / T.RUN_JSON, {**rec, "artifact_fingerprint": ""})
    with pytest.raises(DistillError, match="skip_seen"):
        T.check_run_record(run, {k: v for k, v in rec.items() if k != "skip_seen"})
    with pytest.raises(DistillError, match="skip_seen"):
        T.check_run_record(run, {**rec, "skip_seen": {"unseen": [2]}})


def test_an_emptied_longest_bucket_takes_no_step_and_the_peak_is_still_recorded(tmp_path):
    root = _bucketed(tmp_path)
    tg = targets.open_targets(root)
    subset = [np.arange(ROWS[0]), np.zeros(0, np.int64)]
    sched = T.schedule(tg, BATCH, subset)
    assert sched.longest == 0 and sched.at(3, 0)[0] == 0
    assert T.step_shapes(tg, sched, BATCH) == [(SIZES[0], BATCH)]
    assert {sched.at(3, s)[0] for s in range(2 * sum(sched.steps))} == {0}
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=2, lr=1e-3, batch_size=BATCH,
                        ckpt_every=2, eval_every=0, canary_stop=False, seed=3)
    (run := tmp_path / "r").mkdir()
    state = T.train(student, tg, run, cfg, [], lambda *_a: None, subset=subset)
    assert state.memory["step_shape"] == [SIZES[0], BATCH]
