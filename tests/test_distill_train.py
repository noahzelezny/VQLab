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
