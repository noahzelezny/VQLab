"""score/kl_damage.py: loading, CPU only."""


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
    monkeypatch.setattr(kl_damage.topk_cache, "read", lambda d: (toks, idx, lp, meta))
    monkeypatch.setattr(kl_damage, "load_direct", lambda *a: (nn.Embedding(vocab, vocab), None))
    monkeypatch.setattr(kl_damage, "_build", lambda *a: {})
    monkeypatch.setattr("vqlab.family.version_stamp.check_cache", lambda *a, **k: None)
    monkeypatch.setattr("vqlab.records.provenance.measured", lambda *a: {})
    out = tmp_path / "pp.safetensors"
    kl_damage.cmd_score(argparse.Namespace(
        cache_dir=str(tmp_path), batch_size=None, out=None, allow_unmatched=False,
        allow_build_mismatch=False, cpu_stream_load=False, model="m", tuned=None,
        per_position=str(out)))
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
    monkeypatch.setattr(kl_damage.topk_cache, "read", lambda d: (toks, idx, lp, meta))
    monkeypatch.setattr(kl_damage.topk_cache, "read_weights", lambda d: w)
    model = nn.Embedding(vocab, vocab)
    monkeypatch.setattr(kl_damage, "load_direct", lambda *a: (model, None))
    monkeypatch.setattr(kl_damage, "_build", lambda *a: {})
    monkeypatch.setattr("vqlab.family.version_stamp.check_cache", lambda *a, **k: None)
    monkeypatch.setattr("vqlab.records.provenance.measured", lambda *a: {})
    out, res = tmp_path / "pp.safetensors", tmp_path / "r.json"
    kl_damage.cmd_score(argparse.Namespace(
        cache_dir=str(tmp_path), batch_size=None, out=str(res), allow_unmatched=False,
        allow_build_mismatch=False, cpu_stream_load=False, model="m", tuned=None,
        per_position=str(out)))
    kl = mx.load(str(out))["kl_millinats"]
    full = kl_damage.topk_cache.topk_kl(kl_damage.forward_logprobs(model, toks), idx,
                                        lp.astype(mx.float32))
    want = np.array(full)[w > 0] * 1000.0
    assert np.allclose(np.array(kl), want, rtol=1e-5)
    import json
    rec = json.loads(res.read_text())
    assert rec["tokens_scored"] == 3 and rec["loss_weighted"] is True
