"""fit/stream_train.py: a layer-streamed distill step equals the in-memory
step bit for bit in both page stores (the check is selftest/stream_check.py),
the disk store pages the artifact's own shards and refuses a transformed
tensor, and the streamed training loop (resident and disk) equals the
in-memory loop, survives a crash between a page write and its commit,
resumes exactly and exports in every mode, LoRA runs (merged on export)
included."""
import json
import re

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.fit import distill, distill_export, vq_train
from vqlab.fit import distill_train as T
from vqlab.fit import stream_train as S
from vqlab.fit.targets import Targets
from vqlab.fit.vq_train import DistillError, decoder_stack
from vqlab.records import provenance
from vqlab.selftest import stream_check
from vqlab.selftest import synthetic_model as sm
from vqlab.util.fs import write_json_atomic

pytestmark = pytest.mark.usefixtures("cpu")


def test_streamed_step_equals_whole_step_in_both_stores(tmp_path):
    res = stream_check.check_tiny(tmp_path, log=lambda *_: None)
    assert set(res) == {"resident", "disk", "lora-resident", "lora-disk"}
    assert all(r.exact for r in res.values())


def test_a_chunked_head_equals_the_whole_row_in_every_strategy(tmp_path):
    res = stream_check.check_chunked(tmp_path, log=lambda *_: None)
    assert set(res) == {"in-memory", "resident", "disk", "lora-resident", "lora-disk",
                        "moe-in-memory", "moe-resident"}
    # where no sum over positions is split (LoRA trains no head param) the
    # gradients and the update are the whole row's bit for bit
    for mode in ("lora-resident", "lora-disk", "moe-in-memory", "moe-resident"):
        assert res[mode].grad_err == 0.0 and res[mode].param_diff == 0.0
    assert all(stream_check.chunk_rounding_only(r) for r in res.values())
    assert not stream_check.chunk_rounding_only(stream_check.Parity(1.0, 1.0, 1e-3, 0.0))


def test_chunked_attention_equals_the_whole_row_in_every_strategy(tmp_path):
    res = stream_check.check_attention(tmp_path, log=lambda *_: None)
    assert {"in-memory-5", "resident-5", "disk-5", "lora-resident-5", "moe-in-memory-5",
            "moe-resident-5", "both-in-memory"} <= set(res)
    assert all(stream_check.attention_rounding_only(r) for r in res.values())
    assert not stream_check.attention_rounding_only(stream_check.Parity(1.0, 1.0, 1e-2, 0.0))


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


def _train(fresh, base, tg, canary, run, stream, steps, batch_size=1, snapshot_every=0,
           loss="tempered"):
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=steps, lr=1e-3,
                        batch_size=batch_size, ckpt_every=2, eval_every=2,
                        canary_stop=False, stream=stream, snapshot_every=snapshot_every,
                        grad_checkpoint=False, loss=loss,
                        temperature=1.0 if loss == "rest" else 2.0)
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


def test_loss_weights_and_the_rest_loss_stream_like_the_in_memory_loop(tmp_path):
    """A weighted cache (cross-template targets) under the rest-of-vocab
    loss: the streamed loops equal the in-memory loop, microbatched rows
    weighted by their share of the loss weights."""
    from vqlab.core.source import topk_cache
    fresh, base, tg, canary = _loop_setup(tmp_path)
    w = np.zeros((6, 32), np.float32)
    w[:, 5:20] = 1.0
    w[1] = 0.0                                   # one row contributes nothing
    w[2, 5:30] = 1.0                             # rows carry different weight sums
    cache = tmp_path / "targets"
    topk_cache.write_weights(cache, w)
    tg = Targets.load(cache)
    runs = {m: tmp_path / (m or "memory") for m in ("", "resident", "disk")}
    for m, r in runs.items():
        _train(fresh, base, tg, canary, r, m, steps=2, batch_size=2, loss="rest")
    assert _equal(_final(runs["resident"]), _final(runs["disk"]))
    # microbatching rows changes the gradient's rounding (as --batch-size
    # does), so the in-memory batch agrees to rounding, not bit for bit
    ref, got = _final(runs[""]), _final(runs["resident"])
    assert all(np.allclose(np.array(got[k]), np.array(ref[k]), rtol=1e-3, atol=1e-6)
               for k in ref)
    assert np.allclose([x for _, x in T.losses(runs["resident"])],
                       [x for _, x in T.losses(runs[""])], rtol=1e-4)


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


def test_disk_without_latents_writes_pages_only_at_checkpoints(tmp_path, monkeypatch):
    """A latent-free disk run holds its state (DiskPages.hold) and writes
    every layer's page only at a checkpoint step (ckpt_every 2 of 5: steps
    2, 4 and the last), leaving only the last one's; it equals the
    in-memory loop."""
    fresh, base, tg, canary = _loop_setup(tmp_path)
    written = []
    real = S.save_tensors

    def spy(path, tensors):
        written.append(path.name)
        return real(path, tensors)
    monkeypatch.setattr(S, "save_tensors", spy)
    run = tmp_path / "disk"
    _train(fresh, base, tg, canary, run, "disk", steps=5)
    steps = sorted({int(n.split("_s")[1].split(".")[0]) for n in written})
    assert steps == [2, 4, 5] and len(written) == 3 * 4
    assert sorted(p.name for p in (run / S.PAGE_DIR).iterdir()) == \
        [S.page_file(run / S.PAGE_DIR, i, 5).name for i in range(4)]
    _train(fresh, base, tg, canary, tmp_path / "memory", "", steps=5)
    assert _equal(_final(tmp_path / "memory"), _final(run))


def test_disk_flush_refuses_a_torn_hold(tmp_path):
    fresh, base, _, _ = _loop_setup(tmp_path)
    """A held set is flushed whole and at one step, or not at all."""
    pages = S.DiskPages(fresh(), base, tmp_path / "pages", hold=True)
    for i in range(3):
        pages.write(i, 3, ({}, {}, {}))
    with pytest.raises(DistillError, match="3 of 4 layers held"):
        pages.flush(3)
    pages.write(3, 2, ({}, {}, {}))
    with pytest.raises(DistillError, match="layer 3 holds step 2"):
        pages.flush(3)
    assert not list((tmp_path / "pages").glob("*.safetensors"))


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


# ------------------------------------------- vq-latent on MoE expert stacks
LATENT_GROUPS = vq_train.parse_groups("vq-latent,scales")


def _moe_setup(root, pack_bits=0):
    """A saved tiny MoE VQ student (expert stacks only), its bf16-free fp
    teacher saved as the latent teacher (`<module>.weight` [E, out, in]), the
    targets, and a fresh-copy factory taking the stream mode (disk defers
    the latents) -> (fresh, base, targets, latent_start factory)."""
    teacher = sm.tiny_moe_lm(layers=3)
    student, entries = sm.tiny_vq_moe_student(teacher, pack_bits=pack_bits)
    base = sm.save_tiny_moe_artifact(student, entries, root / "base")
    tdir = sm.save_tiny_moe_artifact(teacher, {}, root / "teacher")
    rows = np.random.default_rng(7).integers(0, sm.DISTILL_VOCAB, (6, 16)).astype(np.int32)
    cache = sm.tiny_targets(teacher, rows, root / "targets")

    def fresh(stream="", dtype=mx.float32):
        m, _ = sm.tiny_vq_moe_student(teacher, pack_bits=pack_bits)
        m.load_weights(str(base / "model.safetensors"))
        vq_train.init_latents(m, vq_train.LatentInit.TEACHER, tdir, defer=stream == "disk",
                              dtype=dtype)
        vq_train.unfreeze(m, LATENT_GROUPS)
        start = vq_train.latent_source(m, vq_train.LatentInit.TEACHER, tdir, dtype)
        return m, (start if stream == "disk" else None)
    return fresh, base, Targets.load(cache)


def _train_latent(fresh, base, tg, run, stream, steps, reassign_every=1, snapshot_every=0,
                  latent_dtype="fp32", latent_opt="adam", watchdog=None):
    cfg = T.TrainConfig(groups=LATENT_GROUPS, steps=steps, lr=1e-3,
                        latent_lr=3e-2 if latent_opt == "adam" else 3e-3,
                        ckpt_every=2, stream=stream, reassign_every=reassign_every,
                        snapshot_every=snapshot_every, grad_checkpoint=False,
                        latent_dtype=latent_dtype, latent_opt=latent_opt)
    run.mkdir(exist_ok=True)
    model, start = fresh(stream, vq_train.LATENT_DTYPES[latent_dtype])
    build = S.streamed(model, cfg, run, base, start) if stream else None
    return T.train(model, tg, run, cfg, [], lambda *_: None, build, watchdog)


def _codes_log(run):
    return [json.loads(ln) for ln in (run / T.CODE_LOG).read_text().splitlines()]


def _final_codes(run, base):
    """A run's final params in their storage dtypes with every latent turned
    into codes, as export does."""
    from vqlab.core.artifacts.artifact import Artifact
    params = _final(run)
    coded = {k: params.pop(k) for k in list(params) if k.endswith(".codes")}
    stored = mx.load(str(base / "model.safetensors"))
    dtypes = {k: stored[k].dtype if k in stored else mx.float32 for k in params}
    return distill_export.latent_codes(Artifact.open(base), T.storage_cast(params, dtypes),
                                       coded)[0]


@pytest.mark.parametrize(("reassign_every", "dtype", "opt"),
                         [(1, "fp32", "adam"), (2, "fp32", "adam"), (1, "bf16", "sign"),
                          (1, "bf16", "adam"), (1, "fp32", "sgd")])
def test_moe_latent_streamed_equals_in_memory(tmp_path, reassign_every, dtype, opt):
    """vq-latent on expert stacks: the in-memory, resident and disk loops take
    the same steps (losses equal, the same codes switched at the same steps)
    and end at the same artifact (scales bit-equal, codes equal), for every
    latent dtype and optimizer (bf16's stochastic rounding keyed by step and
    tensor, so all three round alike); every mode keeps its latents as codes
    in final.safetensors."""
    fresh, base, tg = _moe_setup(tmp_path, pack_bits=4)
    runs = {m: tmp_path / (m or "memory") for m in ("", "resident", "disk")}
    for m, r in runs.items():
        _train_latent(fresh, base, tg, r, m, steps=4, reassign_every=reassign_every,
                      latent_dtype=dtype, latent_opt=opt)
    assert T.losses(runs["resident"]) == T.losses(runs[""]) == T.losses(runs["disk"])
    logs = {m: _codes_log(r) for m, r in runs.items()}
    strip = [{k: v for k, v in rec.items() if k != "reassign_s"} for rec in logs[""]]
    assert logs["resident"] == strip == logs["disk"]
    assert logs[""][-1]["changed_vs_base"] > 0
    assert not any(k.endswith(".vq_latent") for r in runs.values() for k in _final(r))
    ref = _final_codes(runs[""], base)
    assert _equal(_final_codes(runs["resident"], base), ref)
    assert _equal(_final_codes(runs["disk"], base), ref)


def test_moe_latent_zero_step_is_the_base(tmp_path):
    """A latent from the reconstruction runs exactly the base: the first
    re-assignment switches nothing and the step-1 loss equals a frozen-codes
    run's (scales only), on disk too."""
    teacher = sm.tiny_moe_lm(layers=3)
    student, entries = sm.tiny_vq_moe_student(teacher)
    base = sm.save_tiny_moe_artifact(student, entries, tmp_path / "base")
    rows = np.random.default_rng(7).integers(0, sm.DISTILL_VOCAB, (2, 16)).astype(np.int32)
    tg = Targets.load(sm.tiny_targets(teacher, rows, tmp_path / "targets"))

    def fresh(groups, defer):
        m, _ = sm.tiny_vq_moe_student(teacher)
        m.load_weights(str(base / "model.safetensors"))
        if vq_train.Group.VQ_LATENT in groups:
            vq_train.init_latents(m, vq_train.LatentInit.RECON, defer=defer)
        vq_train.unfreeze(m, groups)
        return m
    losses = {}
    for name, groups in (("frozen", vq_train.parse_groups("scales")), ("latent", LATENT_GROUPS)):
        cfg = T.TrainConfig(groups=groups, steps=1, lr=1e-3, stream="disk",
                            grad_checkpoint=False)
        run = tmp_path / name
        run.mkdir()
        m = fresh(groups, True)
        start = vq_train.latent_source(m, vq_train.LatentInit.RECON)
        T.train(m, tg, run, cfg, [], lambda *_: None, S.streamed(m, cfg, run, base, start))
        losses[name] = T.losses(run)
    assert losses["latent"] == losses["frozen"]
    assert _codes_log(tmp_path / "latent")[0]["changed_vs_base"] == 0


def test_moe_latent_disk_resume_from_a_torn_step_equals_uninterrupted(tmp_path):
    """Killed mid-step (some layers' step-3 pages written, codes included,
    state.json at 2): the resume drops the torn pages and ends where the
    uninterrupted run does, codes and all."""
    fresh, base, tg = _moe_setup(tmp_path)
    _train_latent(fresh, base, tg, tmp_path / "whole", "disk", steps=4, reassign_every=2)
    run = tmp_path / "torn"
    _train_latent(fresh, base, tg, run, "disk", steps=2, reassign_every=2)
    pages = run / S.PAGE_DIR
    assert any(k.startswith(T.CODES_PREFIX) for k in mx.load(str(S.page_file(pages, 0, 2))))
    for i in (1, 2):
        S.page_file(pages, i, 3).write_bytes(S.page_file(pages, i, 2).read_bytes())
    (pages / "page_0000_s000003.partial.safetensors").write_bytes(b"torn")
    st = _train_latent(fresh, base, tg, run, "disk", steps=4, reassign_every=2)
    assert st.step == 4
    assert T.losses(run) == T.losses(tmp_path / "whole")
    assert _equal(_final(run), _final(tmp_path / "whole"))


@pytest.mark.parametrize("stream", ["", "resident"])
def test_moe_latent_resume_between_reassignments_equals_uninterrupted(tmp_path, stream):
    """--reassign-every 3, stopped at steps 2 and 4 (checkpoints between
    re-assignments) and resumed: the codes the checkpoint bound are restored,
    so the resumed run re-assigns on the same steps and ends where the
    uninterrupted one does (losses and latent_moved, code log, final codes
    and scales)."""
    fresh, base, tg = _moe_setup(tmp_path)
    whole = tmp_path / "whole"
    _train_latent(fresh, base, tg, whole, stream, steps=6, reassign_every=3)
    run = tmp_path / "resumed"
    for steps in (2, 4, 6):
        st = _train_latent(fresh, base, tg, run, stream, steps=steps, reassign_every=3)
    assert st.step == 6
    logged = [(r / T.LOSS_LOG).read_text().splitlines() for r in (run, whole)]
    assert logged[0] == logged[1] and "latent_moved" in logged[0][0]
    strip = [[{k: v for k, v in rec.items() if k != "reassign_s"} for rec in _codes_log(r)]
             for r in (run, whole)]
    assert strip[0] == strip[1] and [r["step"] for r in strip[0]] == [1, 4]
    assert _equal(_final(run), _final(whole))


def test_resident_resume_from_a_checkpoint_without_codes_logs_each_step_once(tmp_path):
    """A resident checkpoint written before codes were kept (no c: tensors):
    the resume re-chooses step 3's codes and logs them once, the record the
    checkpointed step logged ahead trimmed, and ends where an unbroken run
    does (the codes re-chosen from the same masters)."""
    fresh, base, tg = _moe_setup(tmp_path)
    whole, run = tmp_path / "whole", tmp_path / "legacy"
    _train_latent(fresh, base, tg, whole, "resident", steps=4)
    calls = {"n": 0}

    def kill_before_step_3():
        calls["n"] += 1
        if calls["n"] == 3:
            raise _Killed
    with pytest.raises(_Killed):
        _train_latent(fresh, base, tg, run, "resident", steps=4,
                      watchdog=kill_before_step_3)
    ckpt = run / T.CKPT_DIR / "step_000002.safetensors"
    kept = {k: v for k, v in mx.load(str(ckpt)).items() if not k.startswith(T.CODES_PREFIX)}
    mx.save_safetensors(str(ckpt), kept)
    _train_latent(fresh, base, tg, run, "resident", steps=4)
    steps = [r["step"] for r in _codes_log(run)]
    assert steps == sorted(set(steps)) == [r["step"] for r in _codes_log(whole)]
    assert T.losses(run) == T.losses(whole)


class _Killed(Exception):
    pass


@pytest.mark.parametrize("stream", ["", "resident", "disk"])
def test_moe_latent_killed_after_a_commit_keeps_its_code_log(tmp_path, stream):
    """Killed after step 2 commits (before step 3): the resumed run logs
    each re-assignment step once, as an unkilled run does, record for
    record. Streamed step 2 (disk pages or a resident checkpoint) keeps the
    codes re-chosen for step 3, logged under 3, which the resume must keep
    (it never re-chooses them); in memory step 3 chooses them itself."""
    fresh, base, tg = _moe_setup(tmp_path)
    whole = tmp_path / "whole"
    _train_latent(fresh, base, tg, whole, stream, steps=4, reassign_every=2)
    calls = {"n": 0}

    def kill_before_step_3():
        calls["n"] += 1
        if calls["n"] == 3:
            raise _Killed
    run = tmp_path / "killed"
    with pytest.raises(_Killed):
        _train_latent(fresh, base, tg, run, stream, steps=4, reassign_every=2,
                      watchdog=kill_before_step_3)
    _train_latent(fresh, base, tg, run, stream, steps=4, reassign_every=2)
    got, want = _codes_log(run), _codes_log(whole)
    strip = [[{k: v for k, v in rec.items() if k != "reassign_s"} for rec in log]
             for log in (got, want)]
    assert strip[0] == strip[1] and [r["step"] for r in strip[0]] == [1, 3]
    assert T.losses(run) == T.losses(whole)


@pytest.mark.parametrize("stream", ["", "disk"])
def test_moe_latent_export_round_trips(tmp_path, monkeypatch, capfd, stream):
    """Export of a switch vq-latent run writes per-expert codes packed as the
    base packs them (same shape and dtype), which load back through the
    runtime's VQSwitchLinear; in-memory and disk exports are byte-equal."""
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    from vqlab.core.artifacts.artifact import Artifact
    fresh, base, tg = _moe_setup(tmp_path, pack_bits=4)
    run = tmp_path / f"run{stream}"
    _train_latent(fresh, base, tg, run, stream, steps=2)
    model, _ = fresh(stream)
    cfg = T.TrainConfig(groups=LATENT_GROUPS, stream=stream)
    rec = T.run_record(base, tmp_path / "targets", [], cfg, T.masters(model)[1],
                       len(decoder_stack(model).layers))
    write_json_atomic(run / T.RUN_JSON, {**rec, "parity": {"skipped": True}})
    out = tmp_path / f"export{stream}"
    assert distill.main(["export", "--run", str(run), "--out", str(out)]) == 0
    # the count is taken before write_with_tensors consumes the tensors
    assert re.search(r"EXPORT-DONE: [1-9]\d* tensors", capfd.readouterr().out)
    got, was = Artifact.open(out), Artifact.open(base)
    mod = "model.layers.1.mlp.switch_mlp.up_proj"
    new = mx.load(str(got.dir / got.index[f"{mod}.codes"]))[f"{mod}.codes"]
    old = mx.load(str(was.dir / was.index[f"{mod}.codes"]))[f"{mod}.codes"]
    assert (new.shape, new.dtype) == (old.shape, old.dtype)
    student, _ = sm.tiny_vq_moe_student(sm.tiny_moe_lm(layers=3), pack_bits=4)
    student.load_weights(str(got.dir / "model.safetensors"))
    x = mx.array(np.zeros((1, 4), np.int32))
    assert student(x).shape == (1, 4, sm.DISTILL_VOCAB)
    modules = provenance.load(out)["modules"]
    assert any(v.get("changed_vs_base", 0) > 0 for k, v in modules.items()
               if k.endswith(".codes"))


def test_disk_pages_go_to_the_page_dir_and_export_finds_them(tmp_path, monkeypatch):
    """--page-dir moves a disk run's pages off the run dir; the run record
    keeps it, so resume and export --step read them there."""
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    fresh, base, tg, _ = _loop_setup(tmp_path)
    run, pages = tmp_path / "run", tmp_path / "fast" / "pages"
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=2, lr=1e-3, ckpt_every=2,
                        stream="disk", grad_checkpoint=False, page_dir=str(pages))
    run.mkdir()
    model = fresh()
    T.train(model, tg, run, cfg, [], lambda *_: None, S.streamed(model, cfg, run, base))
    assert len(S.pages_at(pages, 2)) == 4 and not (run / S.PAGE_DIR).exists()
    rec = T.run_record(base, tmp_path / "targets", [], cfg, T.masters(fresh())[1],
                       len(decoder_stack(model).layers))
    write_json_atomic(run / T.RUN_JSON, {**rec, "parity": {"skipped": True}})
    assert len(S.PageCheckpointer(run).params_at(2)) > 0


def test_apply_tuned_loads_what_the_export_would_hold(tmp_path, monkeypatch):
    """Scoring a snapshot without exporting it: its params on the base equal
    the export's tensors, a pin of the base is the base, other bytes are refused."""
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    fresh, base, tg, canary = _loop_setup(tmp_path)
    run = tmp_path / "run"
    _train(fresh, base, tg, canary, run, "", steps=4, snapshot_every=2)
    _record(fresh, base, tmp_path, run, "")
    out = tmp_path / "export2"
    with pytest.raises(SystemExit, match="REFUSED: this would write"):
        distill.main(["export", "--run", str(run), "--out", str(out), "--step", "2",
                      "--max-write-gb", "0"])
    assert not out.exists()
    assert distill.main(["export", "--run", str(run), "--out", str(out), "--step", "2"]) == 0
    exported = dict(mx.load(str(out / "model.safetensors")))
    model = fresh()
    got = distill_export.apply_tuned(model, base, run, 2)
    params = dict(tree_flatten(model.parameters()))
    tuned = T.tuned_params(run, 2)
    assert got["tensors"] == len(tuned)
    rec = json.loads((run / T.RUN_JSON).read_text())
    assert got["groups"] == sorted(rec["config"]["groups"])
    assert got["run_identity"] == distill_export.run_identity(rec)
    assert got["artifact_fingerprint"] == rec["artifact_fingerprint"]
    assert all(mx.array_equal(params[k], exported[k]).item() for k in tuned)
    pin = tmp_path / "pin"            # a `vqlab pin`: links to the same bytes
    pin.mkdir()
    for f in base.iterdir():
        (pin / f.name).symlink_to(f.resolve())
    assert distill_export.apply_tuned(fresh(), pin, run, 2)["tensors"] == len(tuned)
    with pytest.raises(DistillError, match="does not hold the bytes"):
        distill_export.apply_tuned(fresh(), tmp_path / "targets", run, 2)


# ------------------------------------------------------------- LoRA
LORA = frozenset({vq_train.Group.LORA_ATTN, vq_train.Group.LORA_MLP})


def _lora_setup(root):
    """A plain (fp32) tiny llama base, its teacher's targets, a factory of
    fresh LoRA-wrapped copies, and the run config."""
    teacher = sm.tiny_lm(layers=4)
    base = sm.save_tiny_artifact(sm.tiny_lm(seed=1, layers=4), root / "base")
    rows = np.random.default_rng(7).integers(0, sm.DISTILL_VOCAB, (6, 32)).astype(np.int32)
    cache = sm.tiny_targets(teacher, rows, root / "targets")

    def fresh(wrap=True):
        m = sm.tiny_lm(layers=4)
        m.load_weights(str(base / "model.safetensors"))
        if wrap:
            vq_train.add_lora(m, LORA, 4, 8.0, seed=1234)
            vq_train.unfreeze(m, LORA)
        return m
    return fresh, base, Targets.load(cache)


def _train_lora(fresh, base, tg, run, stream, steps):
    cfg = T.TrainConfig(groups=LORA, steps=steps, lr=1e-3, lora_rank=4, lora_alpha=8.0,
                        lora_lr=1e-2, ckpt_every=2, stream=stream, grad_checkpoint=False)
    run.mkdir(exist_ok=True)
    model = fresh()
    build = S.streamed(model, cfg, run, base) if stream else None
    T.train(model, tg, run, cfg, [], lambda *_: None, build)
    return cfg, model


def test_lora_loops_stream_resume_and_export_merged(tmp_path, monkeypatch):
    """LoRA through the one loop: resident and disk (which pages the base
    from the shards under its wrapped name) equal the in-memory loop, a
    resume equals an uninterrupted run, B has moved, and the export merges
    the adapters into plain weights whose logits are the adapted model's;
    scoring in place (apply_tuned) wraps the scorer's model the same way."""
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    fresh, base, tg = _lora_setup(tmp_path)
    runs = {m: tmp_path / (m or "memory") for m in ("", "resident", "disk")}
    for m, r in runs.items():
        cfg, _ = _train_lora(fresh, base, tg, r, m, steps=4)
    ref = _final(runs[""])
    assert {k.rsplit(".", 1)[-1] for k in ref} == {"lora_a", "lora_b"}
    assert any(float(mx.abs(v).sum()) > 0 for k, v in ref.items() if k.endswith("lora_b"))
    assert _equal(_final(runs["resident"]), ref) and _equal(_final(runs["disk"]), ref)
    split = tmp_path / "split"
    _train_lora(fresh, base, tg, split, "", steps=2)
    _train_lora(fresh, base, tg, split, "", steps=4)
    assert _equal(_final(split), ref)

    run = runs[""]
    model = fresh()
    rec = T.run_record(base, tmp_path / "targets", [], cfg, T.masters(model)[1])
    write_json_atomic(run / T.RUN_JSON, {**rec, "parity": {"skipped": True}})
    assert distill_export.export_write_bytes(run) > 0
    out = tmp_path / "merged"
    assert distill.main(["export", "--run", str(run), "--out", str(out)]) == 0
    assert provenance.load(out)["method"]["lora"]["rank"] == 4
    plain = sm.tiny_lm(layers=4)
    plain.load_weights([(k, v) for f in sorted(out.glob("model*.safetensors"))
                        for k, v in mx.load(str(f)).items()])
    adapted = fresh(wrap=False)
    assert distill_export.apply_tuned(adapted, base, run, 0)["tensors"] == len(ref)
    x = mx.array(np.arange(32, dtype=np.int32)[None] % sm.DISTILL_VOCAB)
    assert np.allclose(np.array(plain(x)), np.array(adapted(x)), atol=1e-4)
    assert not np.allclose(np.array(fresh(wrap=False)(x)), np.array(adapted(x)), atol=1e-4)


# ------------------------------------------------------------- --init-from
SCALES = frozenset({vq_train.Group.SCALES})


def _scales_source(fresh, base, tg, run):
    """A finished scales-only in-memory run with snapshots, and its run.json."""
    cfg = T.TrainConfig(groups=SCALES, steps=2, lr=1e-3, snapshot_every=1,
                        grad_checkpoint=False)
    run.mkdir()
    model = fresh()
    vq_train.unfreeze(model, SCALES)
    T.train(model, tg, run, cfg, [], lambda *_: None)
    write_json_atomic(run / T.RUN_JSON, T.run_record(base, run.parent / "targets", [], cfg,
                                                     T.masters(model)[1]))


def test_init_from_starts_every_mode_at_the_source_snapshot(tmp_path):
    """A codebooks+scales run --init-from a scales-only snapshot: step 0 is
    the snapshot's tuned values (scales) and the base's (codebooks, a new
    group), in memory, resident and disk alike; the streamed loops then
    equal the in-memory one, and `apply_tuned` of the new run loads exactly
    what it trained."""
    fresh, base, tg, _ = _loop_setup(tmp_path)
    src = tmp_path / "src"
    _scales_source(fresh, base, tg, src)
    snap = dict(mx.load(str(T.snapshot(src, 1))))
    finals, base_vals = {}, T.masters(fresh())[0]
    for mode in ("", "resident", "disk"):
        model = fresh()
        start, rec = distill_export.start_from(f"{src}:1", base, T.TrainConfig(
            groups=vq_train.DEFAULT_GROUPS), T.flat_trainable(model))
        assert rec["step"] == 1 and rec["groups"] == ["scales"]
        for steps in (0, 2):
            run = tmp_path / f"{mode or 'memory'}-{steps}"
            run.mkdir()
            cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=steps, lr=1e-3,
                                stream=mode, grad_checkpoint=False)
            m = fresh()
            build = S.streamed(m, cfg, run, base) if mode else None
            T.train(m, tg, run, cfg, [], lambda *_: None, build, start=start)
            finals[mode, steps] = _final(run)
        zero = finals[mode, 0]
        assert all(mx.array_equal(zero[k], v).item() for k, v in snap.items())
        assert all(mx.array_equal(zero[k], base_vals[k]).item()
                   for k in zero if k.endswith(".codebook"))
    assert _equal(finals["resident", 2], finals["", 2])
    assert _equal(finals["disk", 2], finals["", 2])
    run = tmp_path / "memory-2"
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=2, lr=1e-3,
                        grad_checkpoint=False)
    write_json_atomic(run / T.RUN_JSON, T.run_record(base, run.parent / "targets", [], cfg,
                                                     T.masters(fresh())[1], init_from=rec))
    scored = fresh()
    distill_export.apply_tuned(scored, base, run, 0)
    got = T.flat_trainable(scored)
    assert all(mx.array_equal(got[k], v.astype(got[k].dtype)).item()
               for k, v in finals["", 2].items())


def test_init_from_a_lora_snapshot_streams_like_memory(tmp_path):
    """A LoRA run --init-from a LoRA snapshot: step 0 is its adapters (A
    included, so the new seed's A is overwritten), in every mode."""
    fresh, base, tg = _lora_setup(tmp_path)
    src = tmp_path / "src"
    cfg, model = _train_lora(fresh, base, tg, src, "", steps=2)
    write_json_atomic(src / T.RUN_JSON, T.run_record(base, tmp_path / "targets", [], cfg,
                                                     T.masters(model)[1]))
    start, _ = distill_export.start_from(str(src), base, cfg, T.flat_trainable(fresh()))
    finals = {}
    for mode in ("", "resident", "disk"):
        run = tmp_path / (mode or "memory")
        run.mkdir()
        c = T.TrainConfig(groups=LORA, steps=0, lora_rank=4, lora_alpha=8.0, seed=9,
                          stream=mode, grad_checkpoint=False)
        m = fresh()
        T.train(m, tg, run, c, [], lambda *_: None,
                S.streamed(m, c, run, base) if mode else None, start=start)
        finals[mode] = _final(run)
    assert _equal(finals[""], _final(src))
    assert _equal(finals["resident"], finals[""]) and _equal(finals["disk"], finals[""])


def test_a_segmented_scan_equals_the_whole_scan_up_to_summation_order(tmp_path):
    res = stream_check.check_scan(tmp_path, log=lambda *_: None)
    assert set(res) == {"moe-in-memory", "moe-lora-resident", "moe-lora-disk",
                        "llama-in-memory"}
    assert all(stream_check.chunk_rounding_only(r) for r in res.values())
    assert res["llama-in-memory"].exact          # no linear attention: nothing changes


def test_a_chunked_mlp_equals_the_whole_row_up_to_summation_order(tmp_path):
    res = stream_check.check_mlp(tmp_path, log=lambda *_: None)
    assert {"in-memory-5", "resident-5", "disk-5", "moe-in-memory-5", "moe-resident-5"} <= set(res)
    assert all(stream_check.rounding_only(r, stream_check.MLP_ROUNDING) for r in res.values())
    assert all(r.loss == r.ref_loss for k, r in res.items() if not k.startswith("moe"))


def test_a_streamed_layer_steps_through_the_scheduled_optimizer_step():
    """One home for the lr schedule: each paged layer's update is distill_train's."""
    assert S.optimizer_step is T.optimizer_step


# ------------------------------------------------- skip-zero (row-table) bases
SZ_GROUPS = {"affine": frozenset({vq_train.Group.AFFINE}),
             "lora": frozenset({vq_train.Group.LORA_ATTN, vq_train.Group.LORA_LINEAR_ATTN,
                                vq_train.Group.LORA_SHARED})}


def _sz_setup(root, kind):
    """A saved tiny qwen3_5_moe skip-zero base (row-table experts, affine
    skeleton), its teacher's targets, and a fresh-copy factory loading the
    shard through the runtime's conversion, the skeleton trainable."""
    teacher = sm.tiny_hybrid_moe_lm(seed=3, layers=3)
    model, entries = sm.tiny_dead_row_moe(layers=3)
    base = sm.save_tiny_skipzero_artifact(model, entries, root / "base")
    rows = np.random.default_rng(7).integers(0, sm.DISTILL_VOCAB, (4, 16)).astype(np.int32)
    cache = sm.tiny_targets(teacher, rows, root / "targets")
    groups = SZ_GROUPS[kind]

    def fresh(wrap=True):
        m = sm.load_tiny_skipzero(base, layers=3)
        if wrap:
            vq_train.add_lora(m, groups, 4, 8.0, seed=1234)
            vq_train.unfreeze(m, groups)
        return m
    return fresh, base, Targets.load(cache), groups


@pytest.mark.parametrize("kind", ["affine", "lora"])
def test_skipzero_skeleton_trains_streams_and_exports_skipzero(tmp_path, monkeypatch, kind):
    """`--train affine` / skeleton LoRA on a skip-zero base: disk mode pages
    the sz_ shards through the runtime's conversion (and passes the
    bit-equality check), resident and disk equal the in-memory loop, the
    experts stay frozen, the export is a skip-zero artifact whose sz_
    tensors are the base's bytes, and a snapshot scores in place."""
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    fresh, base, tg, groups = _sz_setup(tmp_path, kind)
    S.DiskPages(fresh(), base, tmp_path / "verify").verify()
    runs = {m: tmp_path / (m or "memory") for m in ("", "resident", "disk")}
    for m, run in runs.items():
        cfg = T.TrainConfig(groups=groups, steps=2, lr=1e-2, lora_rank=4, lora_alpha=8.0,
                            lora_lr=1e-2, grad_checkpoint=False, stream=m)
        run.mkdir()
        model = fresh()
        T.train(model, tg, run, cfg, [], lambda *_: None,
                S.streamed(model, cfg, run, base) if m else None)
    ref = _final(runs[""])
    assert ref and not any("switch_mlp" in k for k in ref)
    assert _equal(_final(runs["resident"]), ref) and _equal(_final(runs["disk"]), ref)

    run = runs[""]
    cfg = T.TrainConfig(groups=groups, lora_rank=4, lora_alpha=8.0)
    rec = T.run_record(base, tmp_path / "targets", [], cfg, T.masters(fresh())[1])
    write_json_atomic(run / T.RUN_JSON, {**rec, "parity": {"skipped": True}})
    out = tmp_path / "export"
    assert distill.main(["export", "--run", str(run), "--out", str(out)]) == 0
    exported = {k: v for f in sorted(out.glob("model*.safetensors"))
                for k, v in mx.load(str(f)).items()}
    stored = dict(mx.load(str(base / "model.safetensors")))
    sz = [k for k in stored if ".sz_" in k]
    assert sz and all(mx.array_equal(exported[k], stored[k]).item()
                      and exported[k].dtype == stored[k].dtype for k in sz)
    assert json.loads((out / "config.json").read_text())["vq_skipzero"] == \
        json.loads((base / "config.json").read_text())["vq_skipzero"]
    changed = [k for k in exported if k not in stored
               or not mx.array_equal(exported[k], stored[k]).item()]
    assert changed and not any("switch_mlp" in k for k in changed)

    scored = fresh(wrap=False)
    assert distill_export.apply_tuned(scored, base, run, 0)["tensors"] == len(ref)
    x = mx.array(np.arange(16, dtype=np.int32)[None] % sm.DISTILL_VOCAB)
    with vq_train.train_graph(scored):
        assert not mx.array_equal(scored(x), fresh(wrap=False)(x)).item()


# ------------------------------------------------------------- stage-alpha
STAGE = frozenset({vq_train.Group.STAGE_ALPHA})


def test_staged_stage_alpha_streams_bit_for_bit(tmp_path):
    res = stream_check.check_staged(tmp_path, log=lambda *_: None)
    assert set(res) == {f"{m}-{s}" for m in vq_train.STAGE_ALPHA_MODES
                        for s in ("resident", "disk")}
    assert all(r.exact for r in res.values())


def _stage_setup(root, staged):
    teacher = sm.tiny_hybrid_moe_lm(seed=3, layers=2, hidden=sm.STAGED_HIDDEN,
                                    moe_inter=sm.STAGED_MOE_INTER)
    rng = np.random.default_rng(7)
    cache = sm.tiny_targets(teacher, rng.integers(0, sm.DISTILL_VOCAB, (4, 16)).astype(np.int32),
                            root / "targets")
    sm.tiny_targets(teacher, rng.integers(0, sm.DISTILL_VOCAB, (2, 16)).astype(np.int32),
                    cache / "valid")
    return Targets.load(cache), Targets.load(cache / "valid")


def _train_stages(staged, tg, canary, run, stream, mode, steps=4, lr=3e-2):
    cfg = T.TrainConfig(groups=STAGE, steps=steps, lr=lr, ckpt_every=2, eval_every=2,
                        canary_stop=False, stream=stream, grad_checkpoint=False,
                        stage_alpha=mode, stage_dropout=0.5)
    run.mkdir(exist_ok=True)
    model = stream_check.with_stage_alpha(sm.load_bundled(staged), mode)
    build = S.streamed(model, cfg, run, staged) if stream else None
    T.train(model, tg, run, cfg, [canary], lambda *_: None, build)
    rec = T.run_record(staged, run.parent / "targets", [], cfg, T.masters(model)[1],
                       len(decoder_stack(model).layers))
    write_json_atomic(run / T.RUN_JSON, {**rec, "parity": {"skipped": True}})
    return model


def _rewritten_bytes(out):
    """Bytes of the shards an export wrote (its other shards are symlinks)."""
    return sum(f.stat().st_size for f in out.glob("*.safetensors") if not f.is_symlink())


STAGED_BASES = ["staged_artifact", "staged_artifact_sz", "staged_artifact_d8"]


@pytest.mark.parametrize("kind", STAGED_BASES)
@pytest.mark.parametrize("mode", vq_train.STAGE_ALPHA_MODES)
def test_stage_alpha_loops_drop_stages_stream_and_export(request, tmp_path, monkeypatch,
                                                         mode, kind):
    """stage-alpha under stage dropout through the one loop, on a plain, a
    skip-zero and a d8-K256 base: resident and disk equal the in-memory
    loop, the factors moved, the base-only canary is logged at step 0, the
    export rewrites exactly the shards export_write_bytes priced (the units'
    book shards, never their codes), and it (refolded codebooks, or stored
    fp32 row alphas the runtime applies) loads through its own bundle and
    computes what the tuned model computes."""
    staged_artifact = request.getfixturevalue(kind)
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    tg, canary = _stage_setup(tmp_path, staged_artifact)
    runs = {m: tmp_path / (m or "memory") for m in ("", "resident", "disk")}
    for m, r in runs.items():
        model = _train_stages(staged_artifact, tg, canary, r, m, mode)
    ref = _final(runs[""])
    assert {k.rsplit(".", 1)[-1] for k in ref} == {vq_train.STAGE_ALPHA} and len(ref) == 6
    assert all(float(mx.max(mx.abs(v - 1)).item()) > 0 for v in ref.values())
    assert _equal(_final(runs["resident"]), ref) and _equal(_final(runs["disk"]), ref)
    # the base alone, scored once: stage factors alone cannot move it
    lines = [json.loads(x) for x in (runs[""] / T.STAGE_CANARY_LOG).read_text().splitlines()]
    assert [(x["step"], x["stages_on"]) for x in lines] == [(0, 0)]
    assert lines[0]["kl"][0] > 0

    priced = distill_export.export_write_bytes(runs[""])
    out = tmp_path / "export"
    assert distill.main(["export", "--run", str(runs[""]), "--out", str(out)]) == 0
    written = _rewritten_bytes(out)
    books = {f for f in out.glob("*.safetensors") if not f.is_symlink()}
    assert books and all(f.name.startswith("model-refine-books-") for f in books)
    if mode == "scalar":
        assert written == priced
    else:                                 # + each book shard's header growth
        assert 0 <= written - priced < 1024 * len(books)
    vs = json.loads((out / "config.json").read_text())["vq_stages"]["modules"]
    assert all(e.get("row_alpha", False) == (mode == "row") for e in vs.values())
    if mode == "row":
        ra = {k: v for k, v in mx.load(str(next(iter(books)))).items() if "row_alpha" in k}
        assert ra and all(v.dtype == mx.float32 for v in ra.values())
    exported = sm.load_bundled(out)
    model.update(tree_unflatten(list(ref.items())))
    ids = mx.array([[1, 2, 3, 4, 5, 6]])
    with vq_train.train_graph(model, checkpoint_layers=False):
        want = np.array(model(ids).astype(mx.float32))
    with vq_train.train_graph(exported, checkpoint_layers=False):
        got = np.array(exported(ids).astype(mx.float32))
    base = sm.load_bundled(staged_artifact)
    with vq_train.train_graph(base, checkpoint_layers=False):
        was = np.array(base(ids).astype(mx.float32))
    # the stored factors are rounded to the stage codebook's dtype
    assert np.abs(got - want).max() < 0.1 * np.abs(was - want).max()


@pytest.mark.gpu
@pytest.mark.parametrize("kind", STAGED_BASES)
@pytest.mark.parametrize("mode", vq_train.STAGE_ALPHA_MODES)
def test_stage_alpha_export_serves_through_the_runtime_call(request, tmp_path, monkeypatch,
                                                            mode, kind):
    """The export's staged modules served by the runtime (vq_stage's
    __call__ over the Metal kernels, row alphas applied after them) compute
    what the training graph's call computes, module by module on the same
    inputs and routing. Not whole-model logits: the kernels' rounding moves
    a layer's input by ~1e-2 on this tiny model, which flips a near-tie
    top-k route in the next MoE block and moves the logits by O(1) with no
    stage involved."""
    staged = request.getfixturevalue(kind)
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    tg, canary = _stage_setup(tmp_path, staged)
    run = tmp_path / "memory"
    tuned = _train_stages(staged, tg, canary, run, "", mode, steps=2)
    tuned.update(tree_unflatten(list(_final(run).items())))
    out = tmp_path / "export"
    assert distill.main(["export", "--run", str(run), "--out", str(out)]) == 0
    exported = sm.load_bundled(out)
    rng = np.random.default_rng(0)

    def close(got, want, tol):
        got, want = np.array(got.astype(mx.float32)), np.array(want.astype(mx.float32))
        assert np.isfinite(got).all() and np.abs(got - want).max() <= tol * np.abs(want).max()
    pairs = zip(vq_train.staged_modules(tuned), vq_train.staged_modules(exported), strict=True)
    for (_, before), (_, mod) in pairs:
        x = mx.array(rng.standard_normal((6, 1, 1, mod.input_dims)).astype(np.float16))
        idx = mx.array(rng.integers(0, mod.num_experts, (6, 2)).astype(np.uint32))
        close(mod(x, idx), vq_train.staged_graph_call(mod, x, idx), 4e-3)
        # the export serves what the tuned factors computed before export
        # (refolded into a 16-bit codebook, or stored fp32 row alphas)
        close(mod(x, idx), vq_train.staged_graph_call(before, x, idx), 1e-2)
        # >= 64 (token, expert) pairs, sorted and flat: the sorted prefill
        # path, row_scaled over 1-D indices
        flat = mx.array(np.sort(rng.integers(0, mod.num_experts, 96)).astype(np.uint32))
        xs = mx.array(rng.standard_normal((96, 1, mod.input_dims)).astype(np.float16))
        close(mod(xs, flat, sorted_indices=True),
              vq_train.staged_graph_call(mod, xs, flat, sorted_indices=True), 4e-3)
    logits = exported(mx.array([[1, 2, 3, 4, 5, 6]]))
    mx.eval(logits)
    assert np.isfinite(np.array(logits.astype(mx.float32))).all()


def test_stage_dropout_run_resumes_equal_to_uninterrupted(staged_artifact, tmp_path):
    """A stage-dropout run stopped at step 2 and resumed draws the same
    stage states (seeded by step) and ends where the whole run ends."""
    tg, canary = _stage_setup(tmp_path, staged_artifact)
    for stream in ("", "disk"):
        whole, split = tmp_path / f"whole{stream}", tmp_path / f"split{stream}"
        _train_stages(staged_artifact, tg, canary, whole, stream, "scalar", steps=4)
        _train_stages(staged_artifact, tg, canary, split, stream, "scalar", steps=2)
        _train_stages(staged_artifact, tg, canary, split, stream, "scalar", steps=4)
        assert T.State.read(split).step == 4
        assert _equal(_final(whole), _final(split))


def test_stage_alpha_init_from_starts_at_the_source_factors(staged_artifact, tmp_path):
    """`--init-from` a scalar stage-alpha run: the new run's step-0 factors
    are the source's final ones; a row run cannot start from scalar ones."""
    tg, canary = _stage_setup(tmp_path, staged_artifact)
    source = tmp_path / "source"
    _train_stages(staged_artifact, tg, canary, source, "", "scalar", steps=2)
    for mode in vq_train.STAGE_ALPHA_MODES:
        cfg = T.TrainConfig(groups=STAGE, steps=0, stage_alpha=mode)
        model = stream_check.with_stage_alpha(sm.load_bundled(staged_artifact), mode)
        if mode == "row":
            with pytest.raises(DistillError, match="not this run's"):
                distill_export.start_from(str(source), staged_artifact, cfg,
                                          T.flat_trainable(model))
            continue
        start, rec = distill_export.start_from(str(source), staged_artifact, cfg,
                                               T.flat_trainable(model))
        assert _equal(start, _final(source)) and rec["groups"] == ["stage-alpha"]
        run = tmp_path / "continued"
        run.mkdir()
        T.train(model, tg, run, cfg, [], lambda *_: None, start=start)
        assert _equal(T.initial_params(run), _final(source))


def test_disk_page_out_releases_the_stage_modules(staged_artifact, tmp_path):
    """A paged-out layer's staged modules hold no per-stage module (and so no
    evaluated stage array): weights_out clears the cache a forward built."""
    model = stream_check.with_stage_alpha(sm.load_bundled(staged_artifact), "scalar")
    ids = mx.array([[1, 2, 3]])
    with vq_train.train_graph(model, checkpoint_layers=False):
        mx.eval(model(ids))
    staged = vq_train.staged_modules(model)
    assert staged and all(m._stage_cache is not None for _, m in staged)
    pages = S.DiskPages(model, staged_artifact, tmp_path / "pages", False)
    for i in range(len(pages.layers)):
        pages.weights_out(i)
    assert all(m._stage_cache is None for _, m in staged)
    with vq_train.train_graph(model, checkpoint_layers=False):
        mx.eval(model(ids))                     # paged back in by the forward's reads


def test_a_stage_alpha_run_that_rounds_away_is_refused(staged_artifact, tmp_path, monkeypatch):
    """Factors that moved by less than the fp16 codebook's resolution store
    the base's bytes: the export refuses (judged on the stored tensors, not
    the fp32 masters, which did move)."""
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    tg, canary = _stage_setup(tmp_path, staged_artifact)
    run = tmp_path / "tiny"
    _train_stages(staged_artifact, tg, canary, run, "", "scalar", steps=2, lr=1e-7)
    assert any(float(mx.max(mx.abs(v - 1)).item()) > 0 for v in _final(run).values())
    with pytest.raises(SystemExit, match="no tuned tensor differs"):
        distill.main(["export", "--run", str(run), "--out", str(tmp_path / "export")])


# ------------------------------------------ qwen4_exp (Flash-Next) experts
def _qwen4_vq_setup(root):
    """A tiny qwen4_exp VQ student in Flash-Next's layout (routed experts
    VQSwitchLinear, every other linear that groups by 32 an 8-bit affine
    QuantizedLinear), saved as an artifact, its float teacher's targets and
    a fresh-copy factory with codebooks+scales unfrozen."""
    from mlx import nn
    from tiny_models import QWEN4, tiny_qwen4_factory
    _, build, _ = tiny_qwen4_factory()

    def student():
        m = build()
        entries = sm.vq_switch_stacks(m, group=4)
        nn.quantize(m, group_size=32, bits=8, class_predicate=lambda _p, mod: isinstance(
            mod, nn.Linear) and mod.weight.shape[-1] % 32 == 0)
        return m, entries
    m, entries = student()
    base = sm.save_tiny_moe_artifact(m, entries, root / "base",
                                     {"model_type": "qwen4_exp", "text_config": QWEN4})
    rows = np.random.default_rng(7).integers(0, sm.DISTILL_VOCAB, (6, 16)).astype(np.int32)
    cache = sm.tiny_targets(build(), rows, root / "targets")

    def fresh():
        s, _ = student()
        s.load_weights(str(base / "model.safetensors"))
        vq_train.unfreeze(s, vq_train.DEFAULT_GROUPS)
        return s
    return fresh, base, Targets.load(cache)


def test_qwen4_exp_trains_its_routed_codebooks_and_scales_only(tmp_path, monkeypatch):
    """`--train codebooks,scales --stream disk` on a qwen4_exp VQ artifact
    (Flash-Next: VQ routed experts, frozen 8-bit skeleton) trains exactly
    the switch_mlp stacks' codebook and vq_scales, as the in-memory loop
    does; the export changes those tensors and no other, and a scorer's
    --tuned (apply_tuned) loads the same tensors the export holds."""
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    fresh, base, tg = _qwen4_vq_setup(tmp_path)
    runs = {m: tmp_path / (m or "memory") for m in ("", "disk")}
    for m, r in runs.items():
        _train(fresh, base, tg, tg, r, m, steps=2)
    got, ref = _final(runs["disk"]), _final(runs[""])
    stacks = {f"{vq_train.decoder_path(fresh())}.layers.{i}.mlp.switch_mlp.{p}.{k}"
              for i in range(4) for p in sm.PROJS for k in ("codebook", "vq_scales")}
    assert set(got) == set(ref) == stacks
    for k in got:
        assert np.allclose(np.array(got[k]), np.array(ref[k]), rtol=1e-5, atol=1e-7), k
    _record(fresh, base, tmp_path, runs["disk"], "disk")
    out = tmp_path / "export"
    assert distill.main(["export", "--run", str(runs["disk"]), "--out", str(out)]) == 0
    was = dict(mx.load(str(base / "model.safetensors")))
    now = dict(mx.load(str(out / "model.safetensors")))
    changed = {k for k in was if not mx.array_equal(was[k], now[k]).item()}
    assert set(now) == set(was) and changed and changed <= stacks
    model = fresh()
    distill_export.apply_tuned(model, base, runs["disk"], 0)
    params = dict(tree_flatten(model.parameters()))
    assert all(mx.array_equal(params[k], now[k]).item() for k in now)
