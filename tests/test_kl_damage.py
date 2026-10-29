"""score/kl_damage.py: loading, scoring (one cache or a length-bucketed split), CPU only."""

from pathlib import Path


def test_load_direct_cpu_stream_evaluates_weights_on_the_cpu_stream(monkeypatch):
    import mlx.core as mx
    from mlx import nn

    from vqlab.score import kl_damage

    seen = {}

    def fake_load(path, **kw):
        seen["device"] = mx.default_stream(mx.default_device())
        return nn.Linear(2, 2), "tok"

    monkeypatch.setattr("vqlab.family.model_loader.load_artifact", fake_load)
    model, tok = kl_damage.load_direct("x", cpu_stream=True)
    assert tok == "tok" and isinstance(model, nn.Linear)
    assert seen["device"] == mx.default_stream(mx.cpu)


def _write_meta(d, meta):
    """The meta.json cmd_score reads before the (mocked) cache arrays."""
    import json
    (d / "meta.json").write_text(json.dumps(meta))


def test_score_per_position_keeps_every_positions_kl_and_match(monkeypatch, tmp_path):
    import argparse

    import mlx.core as mx
    from mlx import nn

    from vqlab.score import kl_damage

    vocab, n, seq, k = 8, 3, 5, 4
    toks = mx.random.randint(0, vocab, (n, seq))
    idx = mx.broadcast_to(mx.arange(k), (n, seq, k)).astype(mx.int32)
    lp = mx.log(mx.full((n, seq, k), 1.0 / k)).astype(mx.float16)
    meta = {"teacher": "t", "num_samples": n, "seq_len": seq, "top_k": k,
            "batch_size": 2}
    _write_meta(tmp_path, meta)
    monkeypatch.setattr(kl_damage.topk_cache, "read", lambda d: (toks, idx, lp, meta))
    monkeypatch.setattr(kl_damage, "load_direct", lambda *a: (nn.Embedding(vocab, vocab), None))
    monkeypatch.setattr(kl_damage, "_build", lambda *a: {})
    monkeypatch.setattr(kl_damage, "memory_need", lambda *a: 2**20)
    monkeypatch.setattr("vqlab.family.version_stamp.check_cache", lambda *a, **k: None)
    monkeypatch.setattr("vqlab.records.provenance.measured", lambda *a: {})
    out = tmp_path / "pp.safetensors"
    kl_damage.cmd_score(argparse.Namespace(
        cache_dir=str(tmp_path), batch_size=None, out=None, allow_unmatched=False,
        allow_build_mismatch=False, cpu_stream_load=False, model="m", tuned=None,
        per_position=str(out), force_memory=True))
    arrs = mx.load(str(out))
    assert arrs["kl_millinats"].shape == (n, seq) == arrs["top1_agree"].shape
    assert float(mx.min(arrs["kl_millinats"])) >= -1e-3


def test_score_on_a_weighted_cache_counts_only_weighted_positions(monkeypatch, tmp_path):
    import argparse

    import mlx.core as mx
    import numpy as np
    from mlx import nn

    from vqlab.score import kl_damage

    vocab, n, seq, k = 8, 3, 5, 4
    toks = mx.random.randint(0, vocab, (n, seq))
    idx = mx.broadcast_to(mx.arange(k), (n, seq, k)).astype(mx.int32)
    lp = mx.log(mx.full((n, seq, k), 1.0 / k)).astype(mx.float16)
    meta = {"teacher": "t", "num_samples": n, "seq_len": seq, "top_k": k, "batch_size": 2}
    w = np.zeros((n, seq), np.float32)
    w[0, 1:3] = w[2, 4] = 1.0
    _write_meta(tmp_path, meta)
    monkeypatch.setattr(kl_damage.topk_cache, "read", lambda d: (toks, idx, lp, meta))
    monkeypatch.setattr(kl_damage.topk_cache, "read_weights", lambda d: w)
    model = nn.Embedding(vocab, vocab)
    monkeypatch.setattr(kl_damage, "load_direct", lambda *a: (model, None))
    monkeypatch.setattr(kl_damage, "_build", lambda *a: {})
    monkeypatch.setattr(kl_damage, "memory_need", lambda *a: 2**20)
    monkeypatch.setattr("vqlab.family.version_stamp.check_cache", lambda *a, **k: None)
    monkeypatch.setattr("vqlab.records.provenance.measured", lambda *a: {})
    out, res = tmp_path / "pp.safetensors", tmp_path / "r.json"
    kl_damage.cmd_score(argparse.Namespace(
        cache_dir=str(tmp_path), batch_size=None, out=str(res), allow_unmatched=False,
        allow_build_mismatch=False, cpu_stream_load=False, model="m", tuned=None,
        per_position=str(out), force_memory=True))
    kl = mx.load(str(out))["kl_millinats"]
    full = kl_damage.topk_cache.topk_kl(kl_damage.topk_cache.forward_logprobs(model, toks), idx,
                                        lp.astype(mx.float32))
    want = np.array(full)[w > 0] * 1000.0
    assert np.allclose(np.array(kl), want, rtol=1e-5)
    import json
    rec = json.loads(res.read_text())
    assert rec["tokens_scored"] == 3 and rec["loss_weighted"] is True


def test_score_memory_need_is_the_targets_pass_price(tmp_path):
    import json

    from vqlab.core.source import mem_estimate
    from vqlab.score import kl_damage

    cfg = {"vocab_size": 10, "hidden_size": 8, "intermediate_size": 16}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "model.safetensors").write_bytes(b"\0" * 100)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model.safetensors"}}))
    want = mem_estimate.topk_forward_bytes(100, 2, 64, 10, cfg)
    assert kl_damage.memory_need(tmp_path, 2, 64) == want


def test_score_pauses_before_loading_when_memory_is_busy(monkeypatch, tmp_path):
    import argparse

    import pytest

    from vqlab.core.box import memory
    from vqlab.score import kl_damage

    meta = {"teacher": "t", "num_samples": 1, "seq_len": 8, "top_k": 4, "batch_size": 1}
    _write_meta(tmp_path, meta)
    monkeypatch.setattr(kl_damage.topk_cache, "read", lambda d: ([], None, None, meta))
    monkeypatch.setattr(kl_damage.topk_cache, "read_weights", lambda d: None)
    asked = {}
    monkeypatch.setattr(kl_damage, "memory_need",
                        lambda m, b, s: asked.update(b=b, s=s) or 50 * 2**30)
    monkeypatch.setattr(memory, "ram_bytes", lambda: 96 * 2**30)
    monkeypatch.setattr(memory, "available_bytes", lambda: 10 * 2**30)
    monkeypatch.setattr(memory, "top_holders", lambda n=5: [])
    monkeypatch.setattr(kl_damage, "load_direct", lambda *a: pytest.fail("loaded"))
    with pytest.raises(memory.MemoryPressure):
        kl_damage.cmd_score(argparse.Namespace(
            cache_dir=str(tmp_path), batch_size=None, out=None, allow_unmatched=False,
            allow_build_mismatch=False, cpu_stream_load=False, model="m", tuned=None,
            per_position=None, force_memory=False))
    assert asked == {"b": 1, "s": 8}


def test_score_main_exits_paused_or_refused(monkeypatch, capsys):
    import sys

    import pytest

    from vqlab.core.box import memory
    from vqlab.score import kl_damage

    monkeypatch.setattr(sys, "argv", ["kl_damage", "score", "--model", "m", "--cache-dir", "c"])

    def busy(args):
        raise memory.MemoryPressure("busy", holders=[])
    monkeypatch.setattr(kl_damage, "cmd_score", busy)
    with pytest.raises(SystemExit) as e:
        kl_damage.main()
    assert e.value.code == memory.PAUSED_EXIT
    assert capsys.readouterr().err.startswith("PAUSED-MEMORY: busy")

    def huge(args):
        raise memory.TooLargeForMachine("needs a larger machine")
    monkeypatch.setattr(kl_damage, "cmd_score", huge)
    with pytest.raises(SystemExit, match="REFUSED: needs a larger machine"):
        kl_damage.main()


def test_a_bucketed_split_scores_as_one_pool_weighted_by_scored_positions(monkeypatch,
                                                                          tmp_path):
    """`score kl --cache-dir <bucketed valid/>`: each bucket scored, the
    mean the pool's (each bucket weighted by its scored positions, not a
    mean of means), the per-position arrays in bucket order, the buckets
    listed."""
    import argparse
    import json

    import mlx.core as mx
    import numpy as np
    from mlx import nn

    from vqlab.fit import targets
    from vqlab.score import kl_damage

    vocab, k = 8, 4
    mx.random.seed(3)
    shapes = {8: 3, 16: 1}
    data = {}
    for size, n in shapes.items():
        d = tmp_path / targets.bucket_dir(size)
        d.mkdir()
        toks = mx.random.randint(0, vocab, (n, size))
        idx = mx.broadcast_to(mx.arange(k), (n, size, k)).astype(mx.int32)
        lp = mx.log(mx.softmax(mx.random.normal((n, size, k)), axis=-1)).astype(mx.float16)
        meta = {"teacher": "t", "num_samples": n, "seq_len": size, "top_k": k,
                "batch_size": 2}
        _write_meta(d, meta)
        data[d.name] = (toks, idx, lp, meta)
    targets.write_manifest(tmp_path, {"teacher": "t"}, list(shapes), shapes, 0, 0, {})
    monkeypatch.setattr(kl_damage.topk_cache, "read", lambda d: data[Path(d).name])
    model = nn.Embedding(vocab, vocab)
    monkeypatch.setattr(kl_damage, "load_direct", lambda *a: (model, None))
    monkeypatch.setattr(kl_damage, "_build", lambda *a: {})
    monkeypatch.setattr(kl_damage, "memory_need", lambda *a: 2**20)
    monkeypatch.setattr("vqlab.family.version_stamp.check_cache", lambda *a, **k: None)
    monkeypatch.setattr("vqlab.records.provenance.measured", lambda *a: {})
    out, res = tmp_path / "pp.safetensors", tmp_path / "r.json"
    kl_damage.cmd_score(argparse.Namespace(
        cache_dir=str(tmp_path), batch_size=None, out=str(res), allow_unmatched=False,
        allow_build_mismatch=False, cpu_stream_load=False, model="m", tuned=None,
        per_position=str(out), force_memory=True))
    per = [np.array(kl_damage.topk_cache.topk_kl(kl_damage.topk_cache.forward_logprobs(model, t), i,
                                                 lp.astype(mx.float32))).reshape(-1)
           for t, i, lp, _ in data.values()]
    rec = json.loads(res.read_text())
    assert rec["tokens_scored"] == 3 * 8 + 16
    pooled = np.concatenate(per).mean()
    assert rec["mean_kl_nats"] == round(float(pooled), 6)
    assert pooled != np.mean([p.mean() for p in per])     # not a mean of means
    assert [b["seq_len"] for b in rec["buckets"]] == [8, 16]
    assert [b["tokens_scored"] for b in rec["buckets"]] == [24, 16]
    assert [b["batch_size"] for b in rec["buckets"]] == [2, 2]     # each its own meta's
    assert np.allclose(np.array(mx.load(str(out))["kl_millinats"]).reshape(-1),
                       np.concatenate(per) * 1000.0, rtol=1e-5)
