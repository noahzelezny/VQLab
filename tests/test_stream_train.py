"""fit/stream_train.py: a layer-streamed distill step equals the in-memory
step bit for bit in both page stores (the check is selftest/stream_check.py),
the disk store pages the artifact's own shards and refuses a transformed
tensor, and the streamed training loop (resident and disk) equals the
in-memory loop, survives a crash between a page write and its commit,
resumes exactly and exports in every mode."""
import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from vqlab.fit import distill, distill_export, vq_train
from vqlab.fit import distill_train as T
from vqlab.fit import stream_train as S
from vqlab.fit.targets import Targets
from vqlab.fit.vq_train import DistillError, decoder_stack
from vqlab.records import provenance
from vqlab.selftest import stream_check
from vqlab.selftest import synthetic_model as sm
from vqlab.util.fs import write_json_atomic


@pytest.fixture(autouse=True)
def _cpu():
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


def test_streamed_step_equals_whole_step_in_both_stores(tmp_path):
    res = stream_check.check_tiny(tmp_path, log=lambda *_: None)
    assert set(res) == {"resident", "disk"} and all(r.exact for r in res.values())


def test_disk_pages_read_the_shards_and_release(tmp_path):
    model, _ = sm.tiny_distill_batch(rows=2, seq=8, n_micro=1, layers=2)
    base = sm.save_tiny_artifact(model, tmp_path / "base")
    layer = decoder_stack(model).layers[0]
    before = {k: mx.array(v) for k, v in tree_flatten(layer.parameters())}
    pages = S.DiskPages(model, base, tmp_path / "pages")
    pages.verify()
    zeros = mx.zeros_like(before["mlp.gate_proj.codebook"])
    layer.update({"mlp": {"gate_proj": {"codebook": zeros}}})
    pages.weights_in(0)
    after = dict(tree_flatten(layer.parameters()))
    assert all(mx.array_equal(before[k], after[k]).item() for k in before)


def test_disk_pages_refuse_a_tensor_the_loader_transformed(tmp_path):
    model, _ = sm.tiny_distill_batch(rows=2, seq=8, n_micro=1, layers=2)
    base = sm.save_tiny_artifact(model, tmp_path / "base")
    layer = decoder_stack(model).layers[1]
    layer.update({"mlp": {"gate_proj": {"codebook": layer.mlp.gate_proj.codebook * 2}}})
    with pytest.raises(DistillError, match=r"layer 1: mlp\.gate_proj\.codebook"):
        S.DiskPages(model, base, tmp_path / "pages").verify()


def test_one_layer_refused():
    model, _ = sm.tiny_distill_batch(rows=2, seq=8, n_micro=1, layers=1)
    init, dtypes = T.masters(model)
    with pytest.raises(DistillError, match="two decoder layers"):
        S.Pager(model, S.HeldPages(), T.TrainConfig(groups=vq_train.DEFAULT_GROUPS),
                init, dtypes)


def test_anchor_refused():
    model, _ = sm.tiny_distill_batch(rows=2, seq=8, n_micro=1)
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, anchor=0.1, stream="resident")
    with pytest.raises(DistillError, match="anchor"):
        S.Streamed(model, cfg, S.HeldPages(), *T.masters(model))


# ------------------------------------------------------------- the loop
def _loop_setup(root):
    """A saved tiny student, its targets cache (with a valid/ split), and a
    fresh-copy factory."""
    teacher = sm.tiny_lm(layers=4)
    student, _ = sm.tiny_vq_student(teacher)
    base = sm.save_tiny_artifact(student, root / "base")
    rng = np.random.default_rng(7)
    rows = rng.integers(0, sm.DISTILL_VOCAB, (6, 32)).astype(np.int32)
    cache = sm.tiny_targets(teacher, rows, root / "targets")
    held = rng.integers(0, sm.DISTILL_VOCAB, (2, 32)).astype(np.int32)
    sm.tiny_targets(teacher, held, cache / "valid")

    def fresh():
        m, _ = sm.tiny_vq_student(teacher)
        m.load_weights(str(base / "model.safetensors"))
        vq_train.unfreeze(m, vq_train.DEFAULT_GROUPS)
        return m
    return fresh, base, Targets.load(cache), Targets.load(cache / "valid")


def _train(fresh, base, tg, canary, run, stream, steps, batch_size=1, snapshot_every=0):
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=steps, lr=1e-3,
                        batch_size=batch_size, ckpt_every=2, eval_every=2,
                        canary_stop=False, stream=stream, snapshot_every=snapshot_every,
                        grad_checkpoint=False)
    run.mkdir(exist_ok=True)
    model = fresh()
    build = S.streamed(model, cfg, run, base) if stream else None
    return T.train(model, tg, run, cfg, [canary], lambda *_: None, build)


def _final(run):
    return dict(mx.load(str(run / T.FINAL)))


def _equal(a, b):
    return set(a) == set(b) and all(mx.array_equal(a[k], b[k]).item() for k in a)


def test_streamed_loops_equal_the_in_memory_loop(tmp_path):
    fresh, base, tg, canary = _loop_setup(tmp_path)
    runs = {m: tmp_path / (m or "memory") for m in ("", "resident", "disk")}
    states = {m: _train(fresh, base, tg, canary, r, m, steps=3)
              for m, r in runs.items()}
    ref = _final(runs[""])
    assert _equal(_final(runs["resident"]), ref)
    assert _equal(_final(runs["disk"]), ref)
    assert T.losses(runs["resident"]) == T.losses(runs[""]) == T.losses(runs["disk"])
    assert states["resident"].canary == states[""].canary
    for a, b in zip(states["disk"].canary, states[""].canary, strict=True):
        assert a[0] == b[0] and a[1] == pytest.approx(b[1], rel=1e-6)


def test_streamed_microbatched_rows_resident_equals_disk(tmp_path):
    fresh, base, tg, canary = _loop_setup(tmp_path)
    _train(fresh, base, tg, canary, tmp_path / "r", "resident", steps=2, batch_size=2)
    _train(fresh, base, tg, canary, tmp_path / "d", "disk", steps=2, batch_size=2)
    assert _equal(_final(tmp_path / "r"), _final(tmp_path / "d"))


@pytest.mark.parametrize("stream", ["resident", "disk"])
def test_streamed_resume_equals_uninterrupted(tmp_path, stream):
    fresh, base, tg, canary = _loop_setup(tmp_path)
    _train(fresh, base, tg, canary, tmp_path / "whole", stream, steps=4)
    _train(fresh, base, tg, canary, tmp_path / "split", stream, steps=2)
    st = _train(fresh, base, tg, canary, tmp_path / "split", stream, steps=4)
    assert st.step == 4 and st.done
    assert _equal(_final(tmp_path / "whole"), _final(tmp_path / "split"))


def test_disk_crash_between_page_write_and_commit_resumes_whole(tmp_path):
    """Pages for step 2 written for some layers, state.json still at 1 (the
    process died before the commit): the resume starts from step 1's pages
    and equals the uninterrupted run."""
    fresh, base, tg, canary = _loop_setup(tmp_path)
    _train(fresh, base, tg, canary, tmp_path / "whole", "disk", steps=3)
    run = tmp_path / "crashed"
    _train(fresh, base, tg, canary, run, "disk", steps=1)
    pages = run / S.PAGE_DIR
    for i in (0, 1):     # a torn step 2: two layers paged out, nothing committed
        S.page_file(pages, i, 2).write_bytes(S.page_file(pages, i, 1).read_bytes())
    T.State(step=1, done=False).write(run)
    st = _train(fresh, base, tg, canary, run, "disk", steps=3)
    assert st.step == 3
    assert _equal(_final(tmp_path / "whole"), _final(run))
    assert not S.pages_at(pages, 2) and len(S.pages_at(pages, 3)) == 4


def test_disk_resume_refuses_a_missing_page(tmp_path):
    fresh, base, tg, canary = _loop_setup(tmp_path)
    run = tmp_path / "run"
    _train(fresh, base, tg, canary, run, "disk", steps=2)
    S.page_file(run / S.PAGE_DIR, 1, 2).unlink()
    with pytest.raises(DistillError, match="page for it is missing"):
        _train(fresh, base, tg, canary, run, "disk", steps=4)


@pytest.mark.parametrize("stream", ["", "resident", "disk"])
def test_snapshots_export_in_every_mode(tmp_path, monkeypatch, stream):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    fresh, base, tg, canary = _loop_setup(tmp_path)
    run = tmp_path / "run"
    st = _train(fresh, base, tg, canary, run, stream, steps=4, snapshot_every=2)
    assert sorted(p.name for p in (run / T.SNAPSHOT_DIR).iterdir()) == \
        ["step_000002.safetensors", "step_000004.safetensors"]
    assert _equal(dict(mx.load(str(T.snapshot(run, 4)))), _final(run))
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, stream=stream)
    rec = T.run_record(base, tmp_path / "targets", [], cfg, T.masters(fresh())[1])
    assert rec["config"].get("stream") == (stream or None)
    write_json_atomic(run / T.RUN_JSON, {**rec, "parity": {"skipped": True}})
    for step in (2, 4, 0):
        out = tmp_path / f"export{step}"
        args = ["--step", str(step)] if step else []
        argv = ["export", "--run", str(run), "--out", str(out), *args]
        assert distill.main(argv) == 0
        assert provenance.load(out)["method"]["exported_step"] == (step or st.step)


def _record(fresh, base, tmp_path, run, stream):
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, stream=stream)
    model = fresh()
    rec = T.run_record(base, tmp_path / "targets", [], cfg, T.masters(model)[1],
                       len(decoder_stack(model).layers))
    write_json_atomic(run / T.RUN_JSON, {**rec, "parity": {"skipped": True}})


def test_export_step_refuses_an_incomplete_page_set(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    fresh, base, tg, canary = _loop_setup(tmp_path)
    run = tmp_path / "run"
    _train(fresh, base, tg, canary, run, "disk", steps=2)
    _record(fresh, base, tmp_path, run, "disk")
    assert len(S.PageCheckpointer(run).params_at(2)) > 0
    S.page_file(run / S.PAGE_DIR, 3, 2).unlink()
    with pytest.raises(DistillError, match="3 page"):
        S.PageCheckpointer(run).params_at(2)
    S.page_file(run / S.PAGE_DIR, 0, 3).write_bytes(b"")     # past the commit
    assert S.PageCheckpointer(run).params_at(3) is None


def test_disk_resume_prunes_pages_of_other_steps(tmp_path):
    fresh, base, tg, canary = _loop_setup(tmp_path)
    run = tmp_path / "run"
    _train(fresh, base, tg, canary, run, "disk", steps=2)
    pages = run / S.PAGE_DIR
    S.page_file(pages, 0, 1).write_bytes(S.page_file(pages, 0, 2).read_bytes())
    S.page_file(pages, 1, 7).write_bytes(b"")
    (pages / "page_0002_s000003.partial.safetensors").write_bytes(b"")
    _train(fresh, base, tg, canary, run, "disk", steps=3)
    assert sorted(p.name for p in pages.iterdir()) == \
        [S.page_file(pages, i, 3).name for i in range(4)]


def test_resident_resume_syncs_the_pager_step(tmp_path):
    fresh, base, tg, canary = _loop_setup(tmp_path)
    run = tmp_path / "run"
    _train(fresh, base, tg, canary, run, "resident", steps=2)
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=4, stream="resident")
    model = fresh()
    strategy, ckpt = S.streamed(model, cfg, run, base)(*T.initial(model, run))
    assert ckpt.resume().step == 2 and strategy.pager.step == 2


def test_layer_index_is_the_decoder_stacks_only():
    assert vq_train.layer_index("model", "model.layers.12.mlp.w") == 12
    assert vq_train.layer_index("model", "vision.layers.1.w") is None
    assert vq_train.layer_index("language_model.model",
                                "language_model.model.layers.0.x") == 0


@pytest.mark.parametrize("stream", ["", "disk"])
def test_export_writes_whole_or_nothing(tmp_path, monkeypatch, stream):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    fresh, base, tg, canary = _loop_setup(tmp_path)
    run = tmp_path / "run"
    _train(fresh, base, tg, canary, run, stream, steps=2)
    _record(fresh, base, tmp_path, run, stream)
    out = tmp_path / "new"

    def boom(*_a, **_k):
        raise _Killed
    monkeypatch.setattr(distill_export.provenance, "write_build_record", boom)
    with pytest.raises(_Killed):
        distill.main(["export", "--run", str(run), "--out", str(out), "--step", "2"])
    assert not out.exists() and not (tmp_path / "new.partial").exists()
    monkeypatch.undo()
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    (tmp_path / "new.partial").mkdir()
    (tmp_path / "new.partial" / "stale").write_text("")
    assert distill.main(["export", "--run", str(run), "--out", str(out), "--step", "2"]) == 0
    assert (out / "vqlab_provenance.json").exists() and not (out / "stale").exists()
    assert not (tmp_path / "new.partial").exists()


class _Killed(Exception):
    pass
