"""mtp-accept: pooled acceptance, and the prefill chunk it threads to the loop."""
import json
import types

import pytest

from vqlab.bench.mtp_accept import main, pooled_acceptance
from vqlab.mtp.loop import DEFAULT_PREFILL_CHUNK


def test_pooled_acceptance_pools_and_survives_zero_steps():
    rows = [{"head": "h", "align": "a", "accepted": 3, "steps": 4},
            {"head": "h", "align": "a", "accepted": 1, "steps": 4},
            {"head": "z", "align": "a", "accepted": 0, "steps": 0}]
    assert pooled_acceptance(rows, ["h", "z"], ["a"]) == {"h/a": 0.5, "z/a": 0.0}


@pytest.fixture
def fake_run(monkeypatch):
    """main() with the trunk, head and generator mocked (no model is loaded):
    returns the prefill_step_size it passed to mtp_stream_generate."""
    response = types.SimpleNamespace(
        text="t", token=1, from_draft=False, finish_reason=None, steps=1,
        accepted=1, acceptance=1.0, generation_tokens=1, peak_memory=0.0,
        logprobs=None)
    captured = {}

    def fake_gen(*args, **kwargs):
        captured["prefill"] = kwargs["prefill_step_size"]
        return iter([response])

    monkeypatch.delenv("VQLAB_PREFILL_CHUNK", raising=False)
    monkeypatch.setattr("vqlab.mtp.runtime.load_trunk",
                        lambda model: (object(), object()))
    monkeypatch.setattr("vqlab.mtp.runtime.encode_chat", lambda tok, text: [1])
    monkeypatch.setattr("vqlab.mtp.load_mtp_head",
                        lambda *a, **k: (object(), {}))
    monkeypatch.setattr("vqlab.mtp.mtp_stream_generate", fake_gen)

    def run(*extra: str) -> int:
        monkeypatch.setattr("sys.argv", ["mtp-accept", "--model", "fake",
                                         "--head", "q6=sidecar", "--tokens", "1",
                                         *extra])
        assert main() == 0
        return captured["prefill"]
    return run


def test_prefill_chunk_flag_is_passed_to_the_loop(fake_run, tmp_path):
    out = tmp_path / "out.json"
    assert fake_run("--prefill-chunk", "256", "--out", str(out)) == 256
    assert json.loads(out.read_text())


def test_prefill_chunk_defaults_to_the_flat_width(fake_run):
    assert fake_run() == DEFAULT_PREFILL_CHUNK


def test_prefill_chunk_env_is_read_when_no_flag(fake_run, monkeypatch):
    monkeypatch.setenv("VQLAB_PREFILL_CHUNK", "128")
    assert fake_run() == 128
