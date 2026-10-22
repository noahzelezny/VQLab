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
