"""fit distill's self-check: CPU only, tiny synthetic models, no download.

    vqlab fit distill selftest [--dir D]
    vqlab fit stream-check --selftest      (check 5 alone)
    python -m vqlab.selftest.distill_checks [--dir D]

Checks, each a property training depends on:
  1. the decode graph's codebook and scale gradients equal their closed
     form (dL/dW scattered back through the codes and scales);
  2. a VQSwitchLinear in train mode matches a dense per-expert reference,
     gives an unrouted expert exactly zero scale gradient, and still feeds
     the shared codebook;
  3. inside train_graph every fused kernel entry raises, and everything is
     restored on exit;
  4. end to end on a 2-layer llama: graph/runtime parity is exact, training
     lowers the canary KL, a resumed run equals an uninterrupted one bit for
     bit, and export writes a NEW dir whose tensors are the tuned params in
     their storage dtype and whose runtime forward equals the training
     graph's, with a build record and the base untouched;
  5. a layer-streamed step (fit/stream_train.py: every layer paged from its
     own file, one at a time) of a 4-layer llama equals the same step in
     memory bit for bit: loss, every gradient, every post-Adam param.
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
from mlx import nn

from vqlab import config
from vqlab.core.source import topk_cache
from vqlab.fit import distill, distill_train, stream_train, vq_train
from vqlab.records import provenance
from vqlab.runtime import vq_switch
from vqlab.runtime.vq_dense import VQLinear
from vqlab.selftest import synthetic_model as sm
from vqlab.util.fs import write_json_atomic
from vqlab.util.hashing import sha256_file


def _vq(rng, rows, in_d, k, dim, group):
    codes = rng.integers(0, k, (rows, in_d // dim)).astype(np.uint8)
    cb = (rng.standard_normal((k, dim)) * 0.5).astype(np.float16)
    sc = (rng.uniform(0.5, 1.5, (rows, in_d // group))).astype(np.float16)
    return codes, cb, sc


def check_decode_gradient() -> None:
    """Graph gradients of a VQLinear vs the closed form."""
    rng = np.random.default_rng(0)
    out_d, in_d, k, dim, g = 8, 64, 16, 4, 32
    codes, cb, sc = _vq(rng, out_d, in_d, k, dim, g)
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
    """VQSwitchLinear graph call: dense reference, zero grad off-route."""
    rng = np.random.default_rng(1)
    n_exp, out_d, in_d, k, dim, g = 4, 8, 64, 16, 2, 32
    codes, cb, sc = _vq(rng, n_exp * out_d, in_d, k, dim, g)
    codes = codes.reshape(n_exp, out_d, -1)
    sc = sc.reshape(n_exp, out_d, -1)
    m = vq_switch.VQSwitchLinear(mx.array(codes), mx.array(cb), mx.array(sc), group_size=g)
    x = mx.array(rng.standard_normal((6, 1, 1, in_d)).astype(np.float32))
    idx = mx.array(np.array([[0, 2]] * 3 + [[2, 3]] * 3, dtype=np.uint32))   # expert 1 idle
    y = np.array(vq_train.switch_graph_call(m, x, idx))
    w = (cb.astype(np.float32)[codes.astype(np.int64)].reshape(n_exp, out_d, in_d // g, g)
         * sc.astype(np.float32)[..., None]).reshape(n_exp, out_d, in_d)
    ref = np.einsum("ti,tjoi->tjo", np.array(x)[:, 0, 0], w[np.array(idx)])
    err = np.abs(y[..., 0, :] - ref).max() / np.abs(ref).max()
    assert err < 1e-2, f"switch graph off the dense reference by {err:.3g}"

    def loss(cbk, scl):
        m.codebook, m.vq_scales = cbk, scl
        return mx.sum(vq_train.switch_graph_call(m, x, idx) ** 2)

    g_cb, g_sc = mx.grad(loss, argnums=(0, 1))(mx.array(cb), mx.array(sc))
    g_sc = np.array(g_sc.astype(mx.float32))
    assert not g_sc[1].any(), "an unrouted expert's scales received gradient"
    assert all(g_sc[e].any() for e in (0, 2, 3)), "a routed expert received no gradient"
    assert np.array(g_cb.astype(mx.float32)).any(), "the shared codebook received no gradient"


def check_fused_guard() -> None:
    model = sm.tiny_lm()
    model.model.layers[0].mlp.gate_proj = VQLinear(*map(mx.array, _vq(
        np.random.default_rng(2), 128, 64, 16, 2, 32)), group_size=32)
    from vqlab.runtime import vq_dense
    before = vq_dense._resolve_kernel
    with vq_train.train_graph(model):
        try:
            vq_dense._resolve_kernel("wdec_fits")
        except vq_train.FusedKernelCalled:
            pass
        else:
            raise AssertionError("a fused entry ran inside train_graph")
    assert vq_dense._resolve_kernel is before and VQLinear.__call__ is not \
        vq_train.dense_graph_call, "train_graph did not restore the runtime"


def teacher_cache(model, rows, d: Path) -> Path:
    """A full-vocab top-k cache of `model` over `rows` at `d` (the tiny round trips)."""
    # the full vocab: at T=1 the objective is then exactly the canary's KL
    top = topk_cache.teacher_topk(model, rows, top_k=sm.DISTILL_VOCAB, batch_size=4)
    topk_cache.write(d, rows, top, {"teacher": "tiny-teacher", "source": "teacher_selfgen",
                                    "seeds": ["synthetic"], "temp": 1.0, "gen_seed": 0})
    return d


def check_train_export(root: Path) -> Path:
    """End to end on the tiny llama; returns the exported dir."""
    rng = np.random.default_rng(3)
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    base = sm.save_tiny_artifact(student, root / "base")
    rows = rng.integers(0, sm.DISTILL_VOCAB, (8, 128)).astype(np.int32)
    targets = teacher_cache(teacher, rows, root / "targets")
    teacher_cache(teacher, rng.integers(0, sm.DISTILL_VOCAB, (2, 128)).astype(np.int32),
           targets / distill.VALID)
    par = vq_train.parity(student, rows[:1])
    assert par["max_abs_diff"] == 0.0, f"graph/runtime parity {par}"

    cfg = distill_train.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=6, lr=1e-3,
                                    batch_size=2, temperature=1.0, ckpt_every=3,
                                    eval_every=3, canary_stop=False)
    tg = distill_train.Targets.load(targets)
    # random-token rows do not generalize; the canary here is the training
    # rows themselves, so "training lowers the canary" tests the optimizer
    canary = [tg]

    def fresh():
        m, _ = sm.tiny_vq_student(teacher)
        m.load_weights(str(base / "model.safetensors"))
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
    assert all(mx.array_equal(fa[k], fb[k]).item() for k in fa), "resume != uninterrupted"

    student = fresh()
    write_json_atomic(run_a / distill.RUN_JSON, {
        **distill.run_record(base, targets, [], cfg, student), "parity": par})
    out = root / "distilled"
    base_sha = sha256_file(base / "model.safetensors")
    assert distill.main(["export", "--run", str(run_a), "--out", str(out)]) == 0
    assert sha256_file(base / "model.safetensors") == base_sha, "export edited the base"
    got = mx.load(str(out / "model.safetensors"))
    dtypes = {k: v.dtype for k, v in distill_train.flat_trainable(student).items()}
    want = distill_train.storage_cast(dict(fa), dtypes)
    assert all(mx.array_equal(got[k], want[k]).item() for k in want), "export != tuned params"
    assert (out / "tokenizer.json").exists(), "export dropped a non-weight file"
    rec = provenance.load(out)
    assert rec["tool"]["name"] == "distill"
    assert rec["method"]["trainable_groups"] == ["codebooks", "scales"]
    tuned = fresh()
    tuned.load_weights(str(out / "model.safetensors"))
    x = mx.array(rows[:1])
    ref = tuned(x)
    with vq_train.train_graph(tuned, checkpoint_layers=False):
        assert mx.array_equal(tuned(x), ref).item(), "exported runtime forward != training graph"
    return out


def tiny_distill_batch(rows: int, seq: int, n_micro: int, layers: int = 4
                       ) -> tuple[nn.Module, list[tuple[mx.array, mx.array, mx.array]]]:
    """A tiny VQ llama (unfrozen; 4 layers so a stage that is neither first
    nor last is exercised) and microbatches of top-k targets from its fp
    teacher: (tokens, teacher indices, teacher logprobs) per microbatch."""
    teacher = sm.tiny_lm(layers=layers)
    student, _ = sm.tiny_vq_student(teacher)
    rng = np.random.default_rng(5)
    tokens = mx.array(rng.integers(0, sm.DISTILL_VOCAB, (rows, seq)).astype(np.int32))
    lp = teacher(tokens).astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    t_idx = mx.argsort(-lp, axis=-1)[..., :32]
    t_lp = mx.take_along_axis(lp, t_idx, axis=-1)
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    step = rows // n_micro
    return student, [(tokens[s:s + step], t_idx[s:s + step], t_lp[s:s + step])
                     for s in range(0, rows, step)]


def check_stream_step(root: Path) -> stream_train.Parity:
    """Check 5: the streamed step equals the in-memory step bit for bit
    (the same ops in the same order, cut at layer boundaries; Adam is
    elementwise), or SystemExit."""
    model, micro = tiny_distill_batch(rows=4, seq=32, n_micro=2)
    res = stream_train.compare(model, micro, 2.0, 1e-3, root / "stream")
    if not res.exact:
        raise SystemExit(f"FAIL: the streamed step differs from the whole step: {res}")
    return res


def run(root: Path | None = None) -> Path:
    mx.set_default_device(mx.cpu)
    root = Path(root or tempfile.mkdtemp(dir=config.scratch(), prefix="distill_selftest_"))
    t0 = time.time()
    check_decode_gradient()
    check_switch_routing()
    check_fused_guard()
    out = check_train_export(root)
    check_stream_step(root)
    print(f"SELFTEST OK ({time.time() - t0:.1f}s): decode gradients match their closed form; "
          f"the MoE graph leaves unrouted experts untouched; fused kernels are refused in "
          f"train mode; parity, canary, resume and export round-trip hold; a layer-streamed "
          f"step equals the step in memory -> {out}")
    return out


def check_distill(ctx) -> None:
    """The selftest runner's stage (vqlab selftest)."""
    import contextlib
    import io
    import shutil

    from vqlab.selftest import check
    print("[6a36b/7] fit distill (CPU, tiny llama)")
    scratch = config.scratch()
    if not scratch.is_dir():
        print(f"  SKIP  distill fixture -- scratch {scratch} does not exist (vqlab.config)")
        return
    root = scratch / "selftest" / f"{ctx.tmp.name}-distill"
    root.mkdir(parents=True)
    dev = mx.default_device()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out = run(root)
        check("fit distill: closed-form gradients, MoE routing, fused guard, resume, "
              "export round-trip, streamed step bit-exact", (out / provenance.RECORD).exists())
    finally:
        mx.set_default_device(dev)
        shutil.rmtree(root, ignore_errors=True)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["selftest"]:          # routed from `vqlab fit distill selftest`
        argv = argv[1:]
    if "--selftest" in argv:              # routed from `vqlab fit stream-check --selftest`
        mx.set_default_device(mx.cpu)
        with tempfile.TemporaryDirectory(prefix="stream_selftest_") as d:
            check_stream_step(Path(d))
        print("PASS: the layer-streamed step equals the step in memory bit for bit")
        return 0
    ap = argparse.ArgumentParser(prog="vqlab fit distill selftest",
                                 description="CPU synthetic check (no model, no GPU)")
    ap.add_argument("--dir", default=None, help="workspace (default: a new dir in scratch)")
    run(ap.parse_args(argv).dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
