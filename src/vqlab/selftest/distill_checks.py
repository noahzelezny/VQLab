"""fit distill's self-check: CPU only, tiny synthetic models, no download.

    vqlab fit distill selftest [--dir D]
    python -m vqlab.selftest.distill_checks [--dir D]

Checks, each a property training depends on:
  1. the decode graph's codebook and scale gradients equal their closed
     form (dL/dW scattered back through the codes and scales);
  2. a VQSwitchLinear in train mode matches the runtime VQSwitchLinear's own
     forward on the synthetic MoE fixture, gives an unrouted expert exactly
     zero scale gradient, and still feeds the shared codebook;
  3. inside train_graph every fused kernel entry of both runtime modules
     raises, and everything is restored on exit;
  4. end to end on a 2-layer llama: graph/runtime parity is exact, training
     lowers the canary KL, a resumed run equals an uninterrupted one bit for
     bit, and export writes a NEW dir whose tensors are the tuned params in
     their storage dtype and whose runtime forward equals the training
     graph's, with a build record and the base untouched;
  5. a layer-streamed step (fit/stream_train.py: every layer paged from its
     own file, one at a time) of a 4-layer llama equals the same step in
     memory bit for bit: loss, every gradient, every post-Adam param
     (selftest/stream_check.py, also `vqlab fit stream-check --selftest`).
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from vqlab import config
from vqlab.fit import distill, distill_train, targets, vq_train
from vqlab.records import provenance
from vqlab.runtime import vq_dense, vq_switch
from vqlab.runtime.vq_dense import VQLinear
from vqlab.selftest import stream_check
from vqlab.selftest import synthetic_model as sm
from vqlab.util.fs import write_json_atomic
from vqlab.util.hashing import sha256_file


def check_decode_gradient() -> None:
    """Graph gradients of a VQLinear vs the closed form."""
    rng = np.random.default_rng(0)
    out_d, in_d, k, dim, g = 8, 64, 16, 4, 32
    codes, cb, sc = sm.random_vq(rng, out_d, in_d, k, dim, g)
    m = VQLinear(mx.array(codes), mx.array(cb), mx.array(sc), group_size=g)
    x = mx.array(rng.standard_normal((5, in_d)).astype(np.float32))
    r = mx.array(rng.standard_normal((5, out_d)).astype(np.float32))

    def loss(cbk, scl):
        m.codebook, m.vq_scales = cbk, scl
        return mx.sum(vq_train.dense_graph_call(m, x) * r)

    g_cb, g_sc = mx.grad(loss, argnums=(0, 1))(mx.array(cb), mx.array(sc))
    dW = (np.array(r).T @ np.array(x)).reshape(out_d, in_d // g, g)         # dL/dW
    wn = cb.astype(np.float32)[codes.astype(np.int64)].reshape(out_d, in_d // g, g)
    want_sc = (dW * wn).sum(-1)
    dWn = (dW * sc.astype(np.float32)[..., None]).reshape(out_d, in_d // dim, dim)
    want_cb = np.zeros((k, dim), np.float32)
    np.add.at(want_cb, codes.astype(np.int64), dWn)
    for name, got, want in (("codebook", g_cb, want_cb), ("scales", g_sc, want_sc)):
        err = np.abs(np.array(got.astype(mx.float32)) - want).max() / np.abs(want).max()
        assert err < 2e-2, f"{name} gradient off its closed form by {err:.3g}"


def check_switch_routing() -> None:
    """VQSwitchLinear graph call vs the runtime module's own forward on the
    synthetic MoE fixture (the serving path, fp16 compute); zero grad
    off-route; the shared codebook reached."""
    m, _, cb, sc = sm.tiny_vq_switch()
    rng = np.random.default_rng(1)
    x = mx.array(rng.standard_normal((6, 1, 1, m.input_dims)).astype(np.float32))
    idx = mx.array(np.array([[0, 2]] * 3 + [[2, 3]] * 3, dtype=np.uint32))  # 1 idle
    ref = m(x, idx).astype(mx.float32)
    y = vq_train.switch_graph_call(m, x, idx).astype(mx.float32)
    err = float(mx.max(mx.abs(y - ref)).item()) / float(mx.max(mx.abs(ref)).item())
    assert err < 1e-2, f"switch graph off the runtime forward by {err:.3g}"

    def loss(cbk, scl):
        m.codebook, m.vq_scales = cbk, scl
        return mx.sum(vq_train.switch_graph_call(m, x, idx) ** 2)

    g_cb, g_sc = mx.grad(loss, argnums=(0, 1))(mx.array(cb), mx.array(sc))
    g_sc = np.array(g_sc.astype(mx.float32))
    assert not g_sc[1].any(), "an unrouted expert's scales received gradient"
    assert all(g_sc[e].any() for e in (0, 2, 3)), "a routed expert received no gradient"
    assert np.array(g_cb.astype(mx.float32)).any(), "the shared codebook got no gradient"


def check_fused_guard() -> None:
    """Every FUSED_ENTRIES name either runtime module defines raises inside
    train_graph and is itself again after."""
    model = sm.tiny_lm()
    model.model.layers[0].mlp.gate_proj = VQLinear(*map(mx.array, sm.random_vq(
        np.random.default_rng(2), 128, 64, 16, 2, 32)), group_size=32)
    model.model.layers[0].mlp.up_proj = sm.tiny_vq_switch()[0]
    entries = [(mod, name, getattr(mod, name)) for mod in (vq_dense, vq_switch)
               for name in vq_train.FUSED_ENTRIES if hasattr(mod, name)]
    assert len(entries) >= len(vq_train.FUSED_ENTRIES), "a fused entry matches no runtime"
    with vq_train.train_graph(model):
        for mod, name, _ in entries:
            try:
                getattr(mod, name)()
            except vq_train.FusedKernelCalled:
                continue
            raise AssertionError(f"{mod.__name__}.{name} ran inside train_graph")
    for mod, name, before in entries:
        assert getattr(mod, name) is before, f"train_graph did not restore {name}"
    assert VQLinear.__call__ is not vq_train.dense_graph_call, "graph call stayed bound"


def check_train_export(root: Path) -> Path:
    """End to end on the tiny llama; returns the exported dir."""
    rng = np.random.default_rng(3)
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    base = sm.save_tiny_artifact(student, root / "base")
    rows = rng.integers(0, sm.DISTILL_VOCAB, (8, 128)).astype(np.int32)
    cache = sm.tiny_targets(teacher, rows, root / "targets")
    held = rng.integers(0, sm.DISTILL_VOCAB, (2, 128)).astype(np.int32)
    sm.tiny_targets(teacher, held, cache / targets.VALID)
    par = vq_train.parity(student, rows[:1])
    assert par["max_abs_diff"] == 0.0, f"graph/runtime parity {par}"

    cfg = distill_train.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=6, lr=1e-3,
                                    batch_size=2, temperature=1.0, ckpt_every=3,
                                    eval_every=3, canary_stop=False)
    tg = targets.Targets.load(cache)
    # random-token rows do not generalize; the canary here is the training
    # rows themselves, so "training lowers the canary" tests the optimizer
    canary = [tg]

    def fresh():
        m, _ = sm.tiny_vq_student(teacher)
        m.load_weights(str(base / "model.safetensors"))
        vq_train.unfreeze(m, cfg.groups)
        return m

    def quiet(*_a):
        return None

    run_a, run_b = root / "run-a", root / "run-b"
    for r in (run_a, run_b):
        r.mkdir()
    st = distill_train.train(fresh(), tg, run_a, cfg, canary, quiet)
    first, last = sum(st.canary[0][1]), sum(st.canary[-1][1])
    assert last < first, f"training did not lower the canary ({first} -> {last})"
    half = dataclasses.replace(cfg, steps=3)
    distill_train.train(fresh(), tg, run_b, half, canary, quiet)
    distill_train.train(fresh(), tg, run_b, cfg, canary, quiet)
    fa = mx.load(str(run_a / distill_train.FINAL))
    fb = mx.load(str(run_b / distill_train.FINAL))
    assert all(mx.array_equal(fa[k], fb[k]).item() for k in fa), "resume != whole run"

    student = fresh()
    dtypes = distill_train.masters(student)[1]
    write_json_atomic(run_a / distill_train.RUN_JSON, {
        **distill_train.run_record(base, cache, [], cfg, dtypes), "parity": par})
    out = root / "distilled"
    base_sha = sha256_file(base / "model.safetensors")
    assert distill.main(["export", "--run", str(run_a), "--out", str(out)]) == 0
    assert sha256_file(base / "model.safetensors") == base_sha, "export edited the base"
    got = mx.load(str(out / "model.safetensors"))
    want = distill_train.storage_cast(dict(fa), dtypes)
    assert all(mx.array_equal(got[k], want[k]).item() for k in want), "export != tuned"
    assert (out / "tokenizer.json").exists(), "export dropped a non-weight file"
    rec = provenance.load(out)
    assert rec["tool"]["name"] == "distill"
    assert rec["method"]["trainable_groups"] == ["codebooks", "scales"]
    tuned = fresh()
    tuned.load_weights(str(out / "model.safetensors"))
    x = mx.array(rows[:1])
    ref = tuned(x)
    with vq_train.train_graph(tuned, checkpoint_layers=False):
        assert mx.array_equal(tuned(x), ref).item(), "exported runtime forward != graph"
    return out


def run(root: Path | None = None) -> Path:
    mx.set_default_device(mx.cpu)
    root = Path(root or tempfile.mkdtemp(dir=config.scratch(),
                                         prefix="distill_selftest_"))
    t0 = time.time()
    check_decode_gradient()
    check_switch_routing()
    check_fused_guard()
    out = check_train_export(root)
    stream_check.check_tiny(root, log=lambda *_a: None)
    stream_check.check_chunked(root, log=lambda *_a: None)
    stream_check.check_attention(root, log=lambda *_a: None)
    print(f"SELFTEST OK ({time.time() - t0:.1f}s): decode gradients match their closed "
          f"form; the MoE graph matches the runtime and leaves unrouted experts "
          f"untouched; fused kernels are refused in train mode; parity, canary, resume "
          f"and export round-trip hold; a layer-streamed step equals the step in memory "
          f"and a chunked head and chunked attention the whole row "
          f"-> {out}")
    return out


def check_distill(ctx) -> None:
    """The selftest runner's stage (vqlab selftest)."""
    import contextlib
    import io
    import shutil

    from vqlab.selftest import check
    print("[6a40/7] fit distill (CPU, tiny llama)")
    scratch = config.scratch()
    if not scratch.is_dir():
        print(f"  SKIP  distill fixture -- scratch {scratch} does not exist "
              f"(vqlab.config)")
        return
    root = scratch / "selftest" / f"{ctx.tmp.name}-distill"
    root.mkdir(parents=True)
    dev = mx.default_device()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out = run(root)
        check("fit distill: closed-form gradients, MoE routing, fused guard, resume, "
              "export round-trip, streamed step bit-exact",
              (out / provenance.RECORD).exists())
    finally:
        mx.set_default_device(dev)
        shutil.rmtree(root, ignore_errors=True)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["selftest"]:          # routed from `vqlab fit distill selftest`
        argv = argv[1:]
    ap = argparse.ArgumentParser(prog="vqlab fit distill selftest",
                                 description="CPU synthetic check (no model, no GPU)")
    ap.add_argument("--dir", default=None,
                    help="workspace (default: a new dir in scratch)")
    run(ap.parse_args(argv).dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
