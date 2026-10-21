"""fit/stream_train.py: a layer-streamed distill step equals the in-memory
step bit for bit (the check is selftest/stream_check.py), its pages are the
checkpoint, and paging really reads the layer files."""
import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from vqlab.fit import stream_train as S
from vqlab.fit.vq_train import DistillError, decoder_stack
from vqlab.selftest import stream_check
from vqlab.selftest.synthetic_model import tiny_distill_batch


@pytest.fixture(autouse=True)
def _cpu():
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


def test_streamed_step_equals_whole_step(tmp_path):
    model, micro = tiny_distill_batch(rows=4, seq=16, n_micro=2)
    res = stream_check.compare(model, micro, 2.0, 1e-3, tmp_path / "store",
                               log=lambda *_: None)
    assert res.exact, res


def test_pages_commit_and_resume(tmp_path):
    model, micro = tiny_distill_batch(rows=2, seq=8, n_micro=1)
    store = S.LayerStore(tmp_path)
    S.unbundle(model, store)
    n = len(decoder_stack(model).layers)
    S.stream_step(model, store, micro, 2.0, 1e-3, log=lambda *_: None)
    assert store.step() == 1
    assert all(store.page(i, 1).exists() for i in range(n))
    p1 = S.read_params(store, n)
    S.stream_step(model, store, micro, 2.0, 1e-3, log=lambda *_: None)
    assert store.step() == 2 and not any(store.page(i, 1).exists() for i in range(n))
    p2 = S.read_params(store, n)
    assert set(p1) == set(p2)
    assert any(not mx.array_equal(p1[k], p2[k]).item() for k in p1)


def test_release_drops_resident_values_and_materialize_reads_the_file(tmp_path):
    model, _ = tiny_distill_batch(rows=2, seq=8, n_micro=1, layers=2)
    store = S.LayerStore(tmp_path)
    layer = decoder_stack(model).layers[0]
    before = {k: mx.array(v) for k, v in tree_flatten(layer.parameters())}
    S.unbundle(model, store)
    zeros = mx.zeros_like(before["mlp.gate_proj.codebook"])
    layer.update({"mlp": {"gate_proj": {"codebook": zeros}}})
    S.materialize(layer, store.weights(0), cpu_stream=False)
    after = dict(tree_flatten(layer.parameters()))
    assert all(mx.array_equal(before[k], after[k]).item() for k in before)


def test_missing_page_refuses(tmp_path):
    model, micro = tiny_distill_batch(rows=2, seq=8, n_micro=1, layers=2)
    store = S.LayerStore(tmp_path)
    S.unbundle(model, store)
    S.stream_step(model, store, micro, 2.0, 1e-3, log=lambda *_: None)
    store.page(1, 1).unlink()
    with pytest.raises(DistillError, match="missing"):
        S.stream_step(model, store, micro, 2.0, 1e-3, log=lambda *_: None)


def test_one_layer_refused(tmp_path):
    model, micro = tiny_distill_batch(rows=2, seq=8, n_micro=1, layers=1)
    with pytest.raises(DistillError, match="two decoder layers"):
        S.stream_step(model, S.LayerStore(tmp_path), micro, 2.0, 1e-3,
                      log=lambda *_: None)
