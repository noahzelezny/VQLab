"""fit/dspark_drafter: the attention mask (window + whole block, never a
future window position, never another anchor's block), the loss (zero when
the draft is the trunk; 0.8^k depth weights), the Markov term's teacher
forcing, the warm start, the sidecar round trip, and the parity skeleton
against knurlogic's Qwen head."""
from __future__ import annotations

import importlib
import importlib.util
import json

import mlx.core as mx
import numpy as np
import pytest
from dspark_fixtures import BLOCK, NOISE, RANK, TARGETS, VOCAB, drafter, tiny
from mlx import nn
from mlx.utils import tree_flatten

from vqlab.core.artifacts.artifact import read_header
from vqlab.core.source.topk_cache import slice_topk
from vqlab.fit import dspark_drafter as dd
from vqlab.mtp import dspark_sidecar


@pytest.fixture
def t(tmp_path, cpu):
    return tiny(tmp_path)


def _batch(d: dd.Drafter, rng, length=12, anchors=(5, 6, 9), start=0) -> dd.Batch:
    D = d.mtp[0].main_norm.weight.shape[0]
    G = len(anchors)
    return dd.Batch(mx.array(rng.standard_normal((length, len(TARGETS) * D)), dtype=mx.float32),
                    start, mx.array(anchors, dtype=mx.int32),
                    mx.array(rng.integers(0, NOISE, G)),
                    mx.array(rng.integers(0, NOISE, (G, BLOCK))),
                    mx.zeros((G, BLOCK, 4), dtype=mx.int32), mx.zeros((G, BLOCK, 4)),
                    mx.ones((G, BLOCK)))


def test_context_mask_window_and_block():
    m = np.array(dd.context_mask(mx.array([3, 6]), 1, 6, 3, 2))   # positions 1..6, W 3, K 2
    assert m.shape == (4, 6 + 4)
    # anchor 3 sees 1..3 (p-W+1 = 1), never 4..6; anchor 6 sees 4..6
    assert m[0, :6].tolist() == [1, 1, 1, 0, 0, 0]
    assert m[2, :6].tolist() == [0, 0, 0, 1, 1, 1]
    # each query sees its own block whole (no causal mask), never the other's
    assert m[0, 6:].tolist() == m[1, 6:].tolist() == [1, 1, 0, 0]
    assert m[3, 6:].tolist() == [0, 0, 1, 1]


def test_context_mask_per_query_shrinks_with_depth():
    m = np.array(dd.context_mask(mx.array([5]), 0, 6, 4, 2, per_query=True))
    # the query at position p+1+k sees j > p+1+k-W (hf_dflash's swa mask)
    assert m[0, :6].tolist() == [0, 0, 0, 1, 1, 1]      # j > 5 + 1 - 4
    assert m[1, :6].tolist() == [0, 0, 0, 0, 1, 1]      # j > 5 + 2 - 4


def test_block_never_sees_future_or_outside_window(t):
    d = drafter(t)
    rng = np.random.default_rng(0)
    b = _batch(d, rng, anchors=(6,))
    base = np.array(d.block(t.trunk, b))

    def moved(pos: int) -> bool:
        h = np.array(b.main_h)
        h[pos] += 10.0
        return not np.allclose(np.array(d.block(t.trunk, b._replace(main_h=mx.array(h)))), base)
    assert not moved(7)                 # after p
    assert not moved(6 - d.window)      # just before the window
    assert moved(6) and moved(6 - d.window + 1)


def test_anchors_in_one_group_are_independent(t):
    d = drafter(t)
    rng = np.random.default_rng(1)
    b = _batch(d, rng, anchors=(5, 9))
    one = _batch(d, np.random.default_rng(1), anchors=(5, 9))
    alone = dd.Batch(one.main_h, 0, one.anchors[1:], one.first[1:], one.prev[1:],
                     one.t_idx[1:], one.t_lp[1:], one.valid[1:])
    first = b.first.tolist()
    b2 = b._replace(first=mx.array([(first[0] + 1) % NOISE, first[1]]))
    a, c = np.array(d.block(t.trunk, b)), np.array(d.block(t.trunk, b2))
    assert np.allclose(a[1], c[1]) and not np.allclose(a[0], c[0])
    assert np.allclose(a[1], np.array(d.block(t.trunk, alone))[0], atol=1e-5)


def _targets(logits: mx.array):
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    i, v = slice_topk(lp, 8)
    return i, v


def test_loss_zero_when_draft_is_trunk():
    logits = mx.array(np.random.default_rng(0).standard_normal((3, BLOCK, VOCAB)), mx.float32)
    i, v = _targets(logits)
    assert float(dd.depth_kl(logits, i, v, mx.ones((3, BLOCK)))) == pytest.approx(0, abs=1e-5)


def test_depth_weights_are_decay_powers():
    rng = np.random.default_rng(0)
    trunk = mx.array(rng.standard_normal((1, BLOCK, VOCAB)), mx.float32)
    draft = mx.array(rng.standard_normal((1, BLOCK, VOCAB)), mx.float32)
    i, v = _targets(trunk)
    per = []
    for k in range(BLOCK):
        only = mx.array(np.eye(BLOCK, dtype=np.float32)[k][None])
        per.append(float(dd.depth_kl(draft, i, v, only)))
    lp = draft - mx.logsumexp(draft, axis=-1, keepdims=True)
    from vqlab.core.source.topk_cache import topk_kl
    raw = np.array(topk_kl(lp, i, v))[0]
    assert np.allclose(per, raw * dd.DEPTH_DECAY ** np.arange(BLOCK), rtol=1e-5)


def test_markov_term_is_teacher_forced(t):
    d = drafter(t)
    x = mx.array(np.random.default_rng(0).standard_normal((2, BLOCK, 32)), mx.float32)
    prev = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    last = d.mtp[-1]
    a, _ = d.logits(t.trunk, x, prev)
    assert np.allclose(np.array(a), np.array(t.trunk.head(last.norm(x))))   # w2 zero at start
    last.markov_head.markov_w2.weight = mx.ones_like(last.markov_head.markov_w2.weight)
    b, e = d.logits(t.trunk, x, prev)
    want = np.array(t.trunk.head(last.norm(x))) + np.array(e).sum(-1, keepdims=True)
    assert np.allclose(np.array(b), want, atol=1e-4)
    assert np.allclose(np.array(e), np.array(last.markov_head.markov_w1(prev)))


def test_warm_start(t, tmp_path):
    d = dd.from_sidecar(t.trunk, t.init)
    attn = dict(tree_flatten(d.mtp[0].self_attn.parameters()))
    head = {f"block.self_attn.{k}": mx.full(v.shape, 0.5) for k, v in attn.items()}
    f = tmp_path / "mtp.safetensors"
    mx.save_safetensors(str(f), head, metadata={"vqlab_mtp": json.dumps({})})
    dd.warm_start(d, dd.mtp_attention(f))
    for st in d.mtp:
        assert all(np.all(np.array(v) == 0.5) for _, v in tree_flatten(st.self_attn.parameters()))
    D = d.mtp[0].main_norm.weight.shape[0]
    want = np.concatenate([np.eye(D) / len(TARGETS)] * len(TARGETS), axis=1)
    assert np.allclose(np.array(d.mtp[0].main_proj.weight), want)
    assert not np.any(np.array(d.mtp[-1].markov_head.markov_w2.weight))
    assert not np.any(np.array(d.mtp[-1].confidence_head.proj.weight))


def test_target_layer_count_is_a_setting(tmp_path, cpu):
    one = tiny(tmp_path, targets=(1,))
    d = drafter(one)
    D = d.mtp[0].main_norm.weight.shape[0]
    assert d.mtp[0].main_proj.weight.shape == (D, D)
    assert one.trunk.capture_paths((0, 1)) == ["layers.1", "norm"]


def test_sidecar_round_trip(t, tmp_path):
    d = drafter(t)
    tensors, meta = dd.read_sidecar(t.init)
    out = tmp_path / "snap.safetensors"
    params = dict(tree_flatten(d.parameters()))
    dd.save_sidecar(out, params, {k: v.dtype for k, v in tensors.items()},
                    dd.trained_metadata(meta, 7, None))
    h0, h1 = read_header(t.init, metadata=True), read_header(out, metadata=True)
    assert {k: (v["dtype"], v["shape"]) for k, v in h0.items() if k != "__metadata__"} == \
        {k: (v["dtype"], v["shape"]) for k, v in h1.items() if k != "__metadata__"}
    m = h1["__metadata__"]
    assert m["trained"] == "true" and m["step"] == "7"
    assert m["dspark_window"] == str(dd.Spec.of(meta).window)
    back = dict(tree_flatten(dd.from_sidecar(t.trunk, out).parameters()))
    for k, v in params.items():
        stored = np.array(v.astype(tensors[k].dtype).astype(mx.float32))
        assert np.allclose(np.array(back[k]), stored, atol=1e-2), k


def test_spec_reads_init_metadata(t):
    s = dd.Spec.of(dd.read_sidecar(t.init)[1])
    assert (s.block_size, s.target_layers, s.rank, s.noise_id, s.window) == \
        (BLOCK, TARGETS, RANK, NOISE, 4)
    assert s.n_stages == dspark_sidecar.DEFAULT_STAGES and not s.target_norm


# written by the code before --stages / --target-norm existed (e74ec1e1), on
# this fixture: the sha256 of its init sidecar's tensors (name, dtype, shape,
# values; the header also carries `vqlab_mtp` since 2026-11-24) and the
# warm-started drafts of _batch(default_rng(0)) on the CPU
OLD_INIT_TENSORS_SHA256 = "c73c7bd7156f3551b15109f577ff0c615b7ffac51bf4deca5567897749032168"
OLD_DRAFTS = [[11, 21, 21, 21], [39, 21, 21, 21], [20, 21, 21, 21]]


def test_a_sidecar_from_before_the_settings_loads_and_drafts_unchanged(t):
    import hashlib
    tensors, meta = dd.read_sidecar(t.init)
    h = hashlib.sha256()
    for k in sorted(tensors):
        a = np.array(tensors[k].astype(mx.float32))
        for part in (k, str(tensors[k].dtype), str(a.shape)):
            h.update(part.encode())
        h.update(a.tobytes())
    assert h.hexdigest() == OLD_INIT_TENSORS_SHA256
    assert "dspark_target_norm" not in meta and meta["dspark_num_stages"] == "2"
    assert json.loads(meta["vqlab_mtp"]) == {"family": "qwen3_5_moe", "kind": "dspark"}
    d = drafter(t)
    assert np.array(d.draft(t.trunk, _batch(d, np.random.default_rng(0)))).tolist() == OLD_DRAFTS


def test_stage_count_is_a_setting(tmp_path, cpu):
    three = tiny(tmp_path, stages=3)
    keys = set(read_header(three.init))
    assert {k.split(".")[1] for k in keys} == {"0", "1", "2"}
    middle = {k.removeprefix("mtp.1.") for k in keys if k.startswith("mtp.1.")}
    assert middle == {k.removeprefix("mtp.0.") for k in keys if k.startswith("mtp.0.")} - {
        "main_proj.weight", "main_norm.weight"}
    assert "mtp.2.markov_head.markov_w1.weight" in keys and "mtp.1.norm.weight" not in keys
    d = drafter(three)
    assert len(d.mtp) == 3 and d.spec.n_stages == 3
    assert set(dict(tree_flatten(d.parameters()))) == keys
    b = _batch(d, np.random.default_rng(0))
    assert d.block(three.trunk, b).shape == (3, BLOCK, 32)
    assert d.draft(three.trunk, b).shape == (3, BLOCK)
    assert np.isfinite(float(dd.loss_sum(d, three.trunk, b, 1.0)))


def test_target_norm_off_is_the_old_layout(t, tmp_path, cpu):
    on = tiny(tmp_path, target_norm=True)
    h0, h1 = read_header(t.init, metadata=True), read_header(on.init, metadata=True)
    m0, m1 = h0.pop("__metadata__"), h1.pop("__metadata__")
    gains = {f"mtp.0.target_norms.{i}.weight" for i in range(len(TARGETS))}
    assert set(h1) - set(h0) == gains and set(h0) <= set(h1)
    assert all(h1[k]["dtype"] == "F32" and h1[k]["shape"] == [32] for k in gains)
    assert m1 == m0 | {"dspark_target_norm": "true"}
    a, b = dd.read_sidecar(t.init)[0], dd.read_sidecar(on.init)[0]
    assert all(mx.array_equal(a[k], b[k]).item() for k in a)          # same seeded bytes
    assert all(np.all(np.array(b[k]) == 1.0) for k in gains)


def test_target_norm_normalizes_each_target_and_trains(tmp_path, cpu):
    on = tiny(tmp_path, target_norm=True)
    d = drafter(on)
    assert d.spec.target_norm and len(d.mtp[0].target_norms) == len(TARGETS)
    b = _batch(d, np.random.default_rng(0))
    # scaling one target's slice leaves main_x unchanged: each is normalized on its own
    h = np.array(b.main_h)
    h[:, 32:] *= 50.0
    assert np.allclose(np.array(d.main_x(mx.array(h))), np.array(d.main_x(b.main_h)), atol=1e-4)
    _, g = nn.value_and_grad(d, lambda x: dd.loss_sum(d, on.trunk, x, 1.0))(b)
    grads = dict(tree_flatten(g))
    assert all(np.any(np.array(grads[f"mtp.0.target_norms.{i}.weight"]))
               for i in range(len(TARGETS)))


_QWEN_HEAD = "knurlogic.engine.families.qwen3_5.heads.qwen3_5_dspark"


def _has_qwen_head() -> bool:
    try:
        return importlib.util.find_spec(_QWEN_HEAD) is not None
    except ModuleNotFoundError:
        return False


@pytest.mark.skipif(not _has_qwen_head(),
                    reason="knurlogic has no Qwen DSpark head yet (docs/design/qwen-dspark.md 2)")
def test_parity_with_knurlogic(t):
    """Serve and train must not drift: the same sidecar, trunk and committed
    hidden states through knurlogic's head and through ours give the same
    greedy drafts and logits. Fill in the head's entry points when it lands
    (mirroring DeepseekV4DSparkHead: advance(main_h, cache), draft(t, cache))."""
    head_mod = importlib.import_module(_QWEN_HEAD)
    d = drafter(t)
    rng = np.random.default_rng(0)
    b = _batch(d, rng, anchors=(11,))
    ours = np.array(d.draft(t.trunk, b))
    theirs = head_mod.parity_draft(t.trunk.text, t.init, np.array(b.main_h), int(b.first[0]))
    assert np.array_equal(ours[0], np.asarray(theirs))

