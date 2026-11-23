"""fit/dspark_qwen3: the published Qwen3DSparkModel head loads from its
checkpoint layout, drafts a block per anchor, keeps its per-query sliding
window, and anchors in one group never see each other."""
from __future__ import annotations

import json

import mlx.core as mx
import numpy as np
import pytest
from dspark_fixtures import BLOCK, NOISE, tiny
from mlx.utils import tree_flatten

from vqlab.fit import dspark_drafter as dd
from vqlab.fit.dspark_qwen3 import WEIGHTS, Qwen3DSpark

WINDOW = 6


def _config() -> dict:
    return {"architectures": ["Qwen3DSparkModel"], "block_size": BLOCK, "hidden_size": 32,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "intermediate_size": 16, "rms_norm_eps": 1e-6, "vocab_size": 96,
            "rope_theta": 10000000,
            "dflash_config": {"mask_token_id": NOISE, "target_layer_ids": [0, 1],
                              "use_swa": True, "swa_window_size": WINDOW, "causal": False,
                              "markov_rank": 4, "markov_head_type": "vanilla"}}


@pytest.fixture
def head(tmp_path, cpu):
    d = tmp_path / "head"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(_config()))
    rng = np.random.default_rng(0)
    shapes = {k: v.shape for k, v in tree_flatten(Qwen3DSpark(_config()).parameters())}
    mx.save_safetensors(str(d / WEIGHTS), {k: mx.array(rng.standard_normal(s) * 0.1, mx.bfloat16)
                                           for k, s in shapes.items()})
    return Qwen3DSpark.load(d)


def _batch(anchors, length=14, seed=0) -> dd.Batch:
    rng = np.random.default_rng(seed)
    G = len(anchors)
    return dd.Batch(mx.array(rng.standard_normal((length, 64)), mx.float32), 0,
                    mx.array(anchors, dtype=mx.int32), mx.array(rng.integers(0, NOISE, G)),
                    mx.zeros((G, BLOCK), dtype=mx.int32), mx.zeros((G, BLOCK, 1), dtype=mx.int32),
                    mx.zeros((G, BLOCK, 1)), mx.ones((G, BLOCK)))


def test_checkpoint_keys_and_shape(head):
    keys = {k for k, _ in tree_flatten(head.parameters())}
    assert {"fc.weight", "hidden_norm.weight", "norm.weight", "markov_head.markov_w1.weight",
            "confidence_head.proj.bias", "layers.1.self_attn.k_norm.weight"} <= keys
    assert (head.block_size, head.target_layers, head.window) == (BLOCK, (0, 1), WINDOW)


def test_drafts_one_block_per_anchor(tmp_path, head):
    t = tiny(tmp_path)
    out = head.draft(t.trunk, _batch((5, 9)))
    assert out.shape == (2, BLOCK) and out.dtype == mx.int32


def test_per_query_window_and_no_cross_anchor(tmp_path, head):
    t = tiny(tmp_path)
    b = _batch((9,))
    base = np.array(head.hidden(t.trunk, b))

    def moved(pos: int) -> np.ndarray:
        h = np.array(b.main_h)
        h[pos] += 10.0
        return ~np.isclose(np.array(head.hidden(t.trunk, b._replace(main_h=mx.array(h)))),
                           base).all(axis=-1)[0]
    assert not moved(10).any()                     # after p
    # position p+2-W is in depth 0's window only (j > p+1+k-W)
    assert moved(9 + 2 - WINDOW).any()
    assert not moved(9 + 1 - WINDOW).any()
    pair = np.array(head.hidden(t.trunk, _batch((5, 9))))[1]
    alone = np.array(head.hidden(t.trunk, _batch((5, 9))._replace(
        anchors=mx.array([9], dtype=mx.int32), first=_batch((5, 9)).first[1:])))[0]
    assert np.allclose(pair, alone, atol=1e-3)
