"""score/stream_score.py: the per-cell memory preflight (priced from the
artifact's headers, refused before any load), the per-layer watchdog in
the streamed walk, and route-probe passing --force-memory through. CPU,
tiny fake artifacts; nothing is scored."""
import json
import sys

import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import save_file

from vqlab.core.box import memory
from vqlab.core.source import mem_budget
from vqlab.score import route_probe, stream_score
from vqlab.util.fs import GIB


def _artifact(d, vocab=10):
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe",
                                               "vocab_size": vocab}))
    save_file({"model.embed_tokens.weight": np.zeros(25, np.float32),
               "model.layers.0.w": np.zeros(4, np.float32),
               "model.layers.1.w": np.zeros(8, np.float32)},
              str(d / "model.safetensors"))
    return d


def test_memory_need_is_top_level_plus_one_layer_plus_the_logits(tmp_path):
    d = _artifact(tmp_path / "m")
    logits = stream_score.STREAM_LOGIT_COPIES * 6 * 10 * 4
    assert stream_score.memory_need(d, 6, 8.0) == 100 + 32 + logits
    assert stream_score.memory_need(d, 6, 8.0, save_full=True) == 132 + logits + 6 * 10 * 4
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / stream_score.FULL_CACHE).write_bytes(b"\0" * 7)
    assert stream_score.memory_need(d, 6, 8.0, cache) == 132 + logits + 7
    # a block larger than the eager budget is held only to the budget (F115)
    assert stream_score.memory_need(d, 6, 16 / GIB) == 100 + 16 + logits


def test_a_busy_machine_pauses_the_cell_before_it_loads(tmp_path, monkeypatch, capsys):
    d = _artifact(tmp_path / "m")
    monkeypatch.setattr(stream_score, "memory_need", lambda *a: 50 * GIB)
    monkeypatch.setattr(memory, "ram_bytes", lambda: 96 * GIB)
    monkeypatch.setattr(memory, "available_bytes", lambda: 10 * GIB)
    monkeypatch.setattr(memory, "top_holders", lambda n=5: [memory.Holder(3, GIB, "hog")])
    monkeypatch.setattr(stream_score.runtime_load, "load_for_family",
                        lambda *a, **k: pytest.fail("loaded"))
    monkeypatch.setattr(sys, "argv", ["stream_score", "--model", str(d), "--corpus", "x"])
    with pytest.raises(SystemExit) as e:
        stream_score.main()
    assert e.value.code == memory.PAUSED_EXIT
    assert "hog (pid 3)" in capsys.readouterr().err


def test_too_large_for_the_machine_is_refused(tmp_path, monkeypatch):
    d = _artifact(tmp_path / "m")
    monkeypatch.setattr(stream_score, "memory_need", lambda *a: 500 * GIB)
    monkeypatch.setattr(memory, "ram_bytes", lambda: 96 * GIB)
    monkeypatch.setattr(sys, "argv", ["stream_score", "--model", str(d), "--corpus", "x"])
    with pytest.raises(SystemExit, match=r"REFUSED: .*larger machine"):
        stream_score.main()


class _Core:
    def __init__(self, n):
        self.layers = [None] * n


def test_stream_layers_checks_memory_after_every_layer(monkeypatch):
    monkeypatch.setattr(mem_budget, "eval_params_budgeted", lambda blk, b: (0, 0))
    checks = []
    h = mem_budget.stream_layers(_Core(3), [None] * 3, mx.zeros((1, 2)), 8.0,
                                 lambda blk, c, h: [h + 1], lambda: checks.append(1))
    assert checks == [1, 1, 1] and float(h[0, 0]) == 3.0


def test_route_probe_passes_force_memory_to_every_arm(tmp_path, monkeypatch):
    seen = []
    (tmp_path / "per-pos").mkdir()
    monkeypatch.setattr(route_probe.kl_ladder, "score_one",
                        lambda *a, extra=(), **k: seen.append(extra) or {})
    a = type("A", (), {"out": str(tmp_path), "python": "py", "teacher": "t",
                       "student": "s", "lazy_over_gb": 8.0, "force_memory": True})()
    route_probe.score_arm(a, route_probe.ARMS[0], "prose",
                          {"dir": "c", "corpus": "x", "tokens": 4, "chunk": 4})
    assert seen[0][-1] == "--force-memory"
