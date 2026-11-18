"""fit distill eval: a run's steps scored by the trainer's canary on one base."""
import mlx.core as mx
import numpy as np
import pytest

from vqlab.fit import distill_eval as E
from vqlab.fit import distill_train as T
from vqlab.fit import stream_train as S
from vqlab.fit import vq_train
from vqlab.fit.targets import Targets
from vqlab.fit.vq_train import DistillError
from vqlab.selftest import synthetic_model as sm


def _student_and_targets(tmp_path, rows=4, seq=32):
    rng = np.random.default_rng(5)
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    tokens = rng.integers(0, sm.DISTILL_VOCAB, (rows, seq)).astype(np.int32)
    return student, Targets.load(sm.tiny_targets(teacher, tokens, tmp_path / "targets"))


def test_eval_steps_puts_the_base_first_and_defaults_to_the_kept_snapshots(tmp_path):
    run = tmp_path / "run"
    (run / T.SNAPSHOT_DIR).mkdir(parents=True)
    for step in (100, 50):
        T.snapshot(run, step).write_bytes(b"")
    (run / T.SNAPSHOT_DIR / "notes.txt").write_text("")
    assert E.eval_steps(run, None) == [0, 50, 100]
    assert E.eval_steps(run, "100,0,25") == [0, 25, 100]


def test_each_step_is_scored_on_one_base_and_step_0_is_the_canary_of_the_base(tmp_path):
    student, tg = _student_and_targets(tmp_path)
    want = T.canary_kl(student, tg, 2)
    _, dtypes = T.masters(student)
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS)
    strategy, base = E.snapshot_strategy(student, tmp_path, cfg, dtypes, "resident")
    moved = {k: (v * 1.05).astype(v.dtype) for k, v in base.items()}
    canary = T.Canaries((tg,), strategy, 2)
    rows = E.score_steps(strategy, canary, lambda s: moved if s else base, [0, 10, 0])
    assert rows[0].kl[0] == pytest.approx(want, rel=1e-6) and rows[0].delta == [0.0]
    assert rows[1].delta[0] != 0.0
    assert rows[2].kl == rows[0].kl                 # the base is restored, not reloaded
    table = E.format_table(rows, ["valid"])
    assert table.splitlines()[0].split()[:2] == ["step", "valid"]
    names = {k: str(v).rsplit(".", 1)[-1] for k, v in dtypes.items()}   # as run.json stores them
    rec = E.record(rows, {"config": {"groups": ["scales"]}, "dtypes": names,
                          "artifact_fingerprint": "f"}, tmp_path, [tmp_path], {"rows": 4})
    assert [r["step"] for r in rec["steps"]] == [0, 10, 0] and rec["rows"] == 4


def test_a_trained_key_the_model_does_not_hold_is_refused(tmp_path):
    student, _ = _student_and_targets(tmp_path)
    _, dtypes = T.masters(student)
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS)
    with pytest.raises(DistillError, match="does not hold"):
        E.snapshot_strategy(student, tmp_path, cfg, {**dtypes, "nowhere.w": mx.float32},
                            "resident")


def test_snapshot_pages_read_nothing_and_refuse_a_write():
    pages = S.SnapshotPages(disk=None)
    assert pages.read(0, 0) is None and not pages.resident
    with pytest.raises(DistillError, match="read-only"):
        pages.write(0, 1, ({}, {}, {}))


def test_default_caches_refuses_targets_without_a_valid_split(tmp_path):
    with pytest.raises(DistillError, match="valid/"):
        E.default_caches({"targets": str(tmp_path)})
