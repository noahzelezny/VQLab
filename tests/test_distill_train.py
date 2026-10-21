"""fit/distill_train.py: data order, the tempered loss, storage casts, and
the end-to-end train / resume / export round trip on a tiny llama."""
import mlx.core as mx
import numpy as np
import pytest

from vqlab.fit import distill_train as T
from vqlab.selftest import distill_checks


@pytest.fixture(autouse=True)
def _cpu():
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


def test_batch_rows_is_a_pure_function_of_seed_and_step():
    a = [T.batch_rows(10, 3, 1234, s).tolist() for s in range(10)]
    assert a == [T.batch_rows(10, 3, 1234, s).tolist() for s in range(10)]
    epoch0 = [r for b in a[:3] for r in b] + a[3][:1]
    assert sorted(epoch0) == list(range(10))           # each row once per epoch
    assert a != [T.batch_rows(10, 3, 99, s).tolist() for s in range(10)]


def test_storage_cast_clamps_fp16():
    p = {"a": mx.array([1e6, -1e6, 0.5]), "b": mx.array([1.0])}
    out = T.storage_cast(p, {"a": mx.float16, "b": mx.bfloat16})
    assert np.isfinite(np.array(out["a"].astype(mx.float32))).all()
    assert out["b"].dtype == mx.bfloat16


def test_train_resume_export_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    out = distill_checks.check_train_export(tmp_path)
    assert (out / "vqlab_provenance.json").exists()


def test_snapshots_keep_the_params_at_their_steps(tmp_path):
    from vqlab.fit import vq_train
    from vqlab.selftest import synthetic_model as sm
    rng = np.random.default_rng(5)
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    rows = rng.integers(0, sm.DISTILL_VOCAB, (4, 64)).astype(np.int32)
    tg = T.Targets.load(distill_checks.teacher_cache(teacher, rows, tmp_path / "targets"))
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=4, lr=1e-3, batch_size=2,
                        ckpt_every=4, eval_every=4, canary_stop=False, snapshot_every=2)
    run = tmp_path / "run"
    run.mkdir()
    T.train(student, tg, run, cfg, [], lambda *_a: None)
    assert sorted(p.name for p in (run / T.SNAPSHOT_DIR).iterdir()) == \
        ["step_000002.safetensors", "step_000004.safetensors"]
    last, final = mx.load(str(T.snapshot(run, 4))), mx.load(str(run / T.FINAL))
    assert all(mx.array_equal(last[k], final[k]).item() for k in final)
    early = mx.load(str(T.snapshot(run, 2)))
    assert any(not mx.array_equal(early[k], final[k]).item() for k in final)


def test_targets_prefix_keeps_each_rows_first_positions(tmp_path):
    from vqlab.selftest import synthetic_model as sm
    rows = np.arange(2 * 16, dtype=np.int32).reshape(2, 16) % sm.DISTILL_VOCAB
    cache = distill_checks.teacher_cache(sm.tiny_lm(), rows, tmp_path / "t")
    whole, head = T.Targets.load(cache), T.Targets.load(cache, prefix=4)
    assert head.tokens.tolist() == whole.tokens[:, :4].tolist()
    assert mx.array_equal(head.logprobs, whole.logprobs[:, :4]).item()
    assert T.Targets.load(cache, prefix=99).tokens.shape == (2, 16)
