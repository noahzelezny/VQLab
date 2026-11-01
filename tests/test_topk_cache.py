"""The teacher top-k cache (core/source/topk_cache.py): write/read round
trip in the dwq_cache_teacher format, and the truncated KL's definition."""
import json

import mlx.core as mx
import numpy as np
import pytest

from vqlab.core.source import topk_cache
from vqlab.selftest import synthetic_model as sm

pytestmark = pytest.mark.usefixtures("cpu")


def test_round_trip_and_format(tmp_path):
    model = sm.tiny_lm()
    rows = np.random.default_rng(0).integers(0, sm.DISTILL_VOCAB, (3, 16)).astype(np.int32)
    top = topk_cache.teacher_topk(model, rows, top_k=8, batch_size=2)
    meta = topk_cache.write(tmp_path / "c", rows, top, {"teacher": "t"})
    assert meta["format"] == topk_cache.FORMAT and meta["shape"] == [3, 16, 8]
    assert 0 < meta["captured_mass"] <= 1
    toks, idx, lp, meta2 = topk_cache.read(tmp_path / "c")
    assert np.array_equal(toks, rows)
    assert meta2 == json.loads((tmp_path / "c/meta.json").read_text())
    assert idx.dtype == mx.int32 and lp.dtype == mx.float16


def test_topk_kl_is_zero_for_the_teacher_and_positive_otherwise():
    model = sm.tiny_lm()
    rows = np.random.default_rng(1).integers(0, sm.DISTILL_VOCAB, (2, 8)).astype(np.int32)
    top = topk_cache.teacher_topk(model, rows, top_k=sm.DISTILL_VOCAB, batch_size=2)
    own = topk_cache.forward_logprobs(model, rows)
    assert float(mx.abs(topk_cache.topk_kl(own, top.indices, top.logprobs)).max()) < 1e-2
    other = topk_cache.forward_logprobs(sm.tiny_lm(seed=5), rows)
    assert float(topk_cache.topk_kl(other, top.indices, top.logprobs).min()) > 0


def test_tempered_objective_ignores_the_tail_and_the_scale():
    t_lp = mx.log(mx.array([[[0.5, 0.25, 0.125]]]))           # top-3 of a wider vocab
    idx = mx.array([[[0, 1, 2]]])
    same = mx.array([[[mx.log(0.5).item(), mx.log(0.25).item(), mx.log(0.125).item(), 9.0]]])
    for temp in (1.0, 2.0):
        kl = topk_cache.topk_kl_tempered(same + 3.0, idx, t_lp, temp)  # shift: no effect
        assert abs(float(kl.item())) < 1e-6                  # the tail entry is not billed
    off = mx.array([[[0.0, 0.0, 0.0, 0.0]]])
    assert float(topk_cache.topk_kl_tempered(off, idx, t_lp, 2.0).item()) > 0


def _lumped_kl(t_lp_full, s_logits, idx):
    """Reference: KL of the two distributions lumped to top-k + one rest bucket."""
    p = np.exp(t_lp_full)
    q = np.exp(s_logits - np.log(np.exp(s_logits).sum(-1, keepdims=True)))
    out = np.zeros(p.shape[:-1])
    for pos in np.ndindex(*p.shape[:-1]):
        m = np.zeros(p.shape[-1], bool)
        m[idx[pos]] = True
        a = np.append(p[pos][m], p[pos][~m].sum())
        b = np.append(q[pos][m], q[pos][~m].sum())
        out[pos] = (a * np.log(a / b)).sum()
    return out


def test_topk_kl_rest_is_the_kl_of_the_lumped_distributions():
    rng = np.random.default_rng(3)
    t = rng.normal(size=(2, 3, 40)) * 2
    t_lp = t - np.log(np.exp(t).sum(-1, keepdims=True))
    s = rng.normal(size=(2, 3, 40)) * 2
    idx = np.argsort(-t_lp, -1)[..., :6].astype(np.int32)
    top = np.take_along_axis(t_lp, idx, -1)
    got = topk_cache.topk_kl_rest(mx.array(s, mx.float32), mx.array(idx), mx.array(top))
    assert np.allclose(np.array(got), _lumped_kl(t_lp, s, idx), atol=1e-4)
    same = topk_cache.topk_kl_rest(mx.array(t, mx.float32), mx.array(idx), mx.array(top))
    assert float(mx.max(mx.abs(same))) < 1e-5          # a student equal to its teacher: 0


def test_topk_kl_rest_bills_a_zero_mass_id_in_the_rest_bucket():
    """A top-k id the teacher gives p_t = 0 is in its rest, so the student's
    mass on it goes in the rest bucket (not masked out of both)."""
    rng = np.random.default_rng(5)
    t = rng.normal(size=(1, 2, 30)) * 2
    t[..., 7] = -np.inf                                    # p_t = 0 at id 7
    t_lp = t - np.log(np.exp(t).sum(-1, keepdims=True))
    s = rng.normal(size=(1, 2, 30)) * 2
    s[..., 7] = 4.0                                        # the student puts mass there
    idx = np.argsort(-t_lp, -1)[..., :5].astype(np.int32)
    idx[..., -1] = 7
    top = np.take_along_axis(t_lp, idx, -1)
    got = topk_cache.topk_kl_rest(mx.array(s, mx.float32), mx.array(idx),
                                  mx.array(top, mx.float32))
    keep = idx[..., :-1]                                   # id 7 lumps into the rest
    assert np.all(np.isfinite(np.array(got)))
    assert np.allclose(np.array(got), _lumped_kl(t_lp, s, keep), atol=1e-4)


def test_masked_mean_ignores_weight_zero_positions_and_is_the_mean_without_weights():
    x = mx.array([[1.0, 2.0, 30.0]])
    assert float(topk_cache.masked_mean(x, mx.array([[1.0, 1.0, 0.0]]))) == 1.5
    assert mx.array_equal(topk_cache.masked_mean(x, None), mx.mean(x)).item()


def test_weights_round_trip_and_a_cache_without_them(tmp_path):
    assert topk_cache.read_weights(tmp_path) is None
    w = np.array([[0, 1, 1]], np.float32)
    topk_cache.write_weights(tmp_path, w)
    assert np.array_equal(topk_cache.read_weights(tmp_path), w)


def test_write_sharded_transform_rewrites_each_batch_and_totals_its_sums(tmp_path):
    model = sm.tiny_lm()
    rows = np.random.default_rng(4).integers(0, sm.DISTILL_VOCAB, (3, 8)).astype(np.int32)

    def zero_first(start, idx, lp):
        return mx.zeros_like(idx), lp, {"rows": float(idx.shape[0]), "start": float(start)}
    meta = topk_cache.write_sharded(model, rows, 4, 2, tmp_path / "c", {}, transform=zero_first)
    _, idx, _, _ = topk_cache.read(tmp_path / "c")
    assert float(mx.max(idx)) == 0 and meta["batch_sums"] == {"rows": 3.0, "start": 2.0}


def test_sliced_scores_equal_the_whole_array_logprobs(monkeypatch):
    """topk_scores (a position slice of fp32 logprobs at a time) equals
    topk_kl over the whole [B, S, V] logprobs, and the argmax match."""
    monkeypatch.setattr(topk_cache, "POSITION_SLICE", 3)
    mx.random.seed(1)
    logits = mx.random.normal((2, 10, 16)).astype(mx.bfloat16)
    t_idx = mx.random.randint(0, 16, (2, 10, 4)).astype(mx.int32)
    t_lp = mx.log(mx.softmax(mx.random.normal((2, 10, 4)), axis=-1)).astype(mx.float16)
    kl, agree = topk_cache.topk_scores(logits, t_idx, t_lp)
    z = logits.astype(mx.float32)
    full = z - mx.logsumexp(z, axis=-1, keepdims=True)
    assert mx.array_equal(kl, topk_cache.topk_kl(full, t_idx, t_lp)).item()
    t_top = mx.take_along_axis(t_idx, mx.argmax(t_lp, axis=-1)[..., None], axis=-1)[..., 0]
    assert mx.array_equal(agree, mx.argmax(full, axis=-1) == t_top).item()


def test_the_canary_kl_is_unchanged_by_slicing(monkeypatch, tmp_path):
    from vqlab.fit import distill_train
    from vqlab.fit.targets import Targets
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    rows = np.random.default_rng(3).integers(0, sm.DISTILL_VOCAB, (3, 12)).astype(np.int32)
    t = Targets.load(sm.tiny_targets(teacher, rows, tmp_path / "c"))
    whole = distill_train.mean_kl(
        (topk_cache.topk_kl(topk_cache.forward_logprobs(student, x), i, lp), w)
        for x, i, lp, w in [t.batch(range(2)), t.batch(range(2, 3))])
    monkeypatch.setattr(topk_cache, "POSITION_SLICE", 5)
    assert distill_train.canary_kl(student, t, 2) == whole


def test_the_tempered_loss_gathers_before_its_fp32_cast_bit_for_bit():
    """Gathering the top-k from the bf16 logits, then casting, is the old
    cast-everything-then-gather, value and gradient, bit for bit."""
    mx.random.seed(6)
    logits = mx.random.normal((2, 7, 40)).astype(mx.bfloat16)
    # distinct ids per position, as a top-k's are
    t_idx = mx.argsort(mx.random.uniform(shape=(2, 7, 40)), axis=-1)[..., :5].astype(mx.int32)
    t_lp = mx.log(mx.softmax(mx.random.normal((2, 7, 5)), axis=-1)).astype(mx.float16)

    def old(z):
        s = mx.take_along_axis(z.astype(mx.float32), t_idx, axis=-1) / 2.0
        t = t_lp.astype(mx.float32) / 2.0
        s = s - mx.logsumexp(s, axis=-1, keepdims=True)
        t = t - mx.logsumexp(t, axis=-1, keepdims=True)
        return mx.sum(mx.exp(t) * (t - s), axis=-1)
    new = mx.value_and_grad(lambda z: mx.sum(topk_cache.topk_kl_tempered(z, t_idx, t_lp, 2.0)))
    ref = mx.value_and_grad(lambda z: mx.sum(old(z)))
    (a, ga), (b, gb) = new(logits), ref(logits)
    assert mx.array_equal(a, b).item() and mx.array_equal(ga, gb).item()
    assert ga.dtype == mx.bfloat16


@pytest.mark.parametrize("make", [sm.tiny_lm, sm.tiny_hybrid_moe_lm], ids=["dense", "hybrid"])
@pytest.mark.parametrize("chunk", [5, 16])
def test_a_chunked_prefill_scores_the_one_pass_top_k(make, chunk):
    """--score-chunk: the row in pieces through the model's own cache (KV,
    and a hybrid's ArraysCache) gives the one-pass top-k, two rows a batch."""
    model = make()
    rows = np.random.default_rng(2).integers(0, sm.DISTILL_VOCAB, (2, 37)).astype(np.int32)
    one = topk_cache.teacher_topk(model, rows, top_k=8, batch_size=2)
    got = topk_cache.teacher_topk(model, rows, top_k=8, batch_size=2, chunk=chunk)
    a, b = np.array(one.indices), np.array(got.indices)
    assert np.array_equal(np.sort(a, -1), np.sort(b, -1))
    la = np.take_along_axis(np.array(one.logprobs, np.float32), np.argsort(a, -1), -1)
    lb = np.take_along_axis(np.array(got.logprobs, np.float32), np.argsort(b, -1), -1)
    assert np.abs(la - lb).max() < 2e-3
    assert abs(one.captured_mass - got.captured_mass) < 1e-4
