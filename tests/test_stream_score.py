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

CFG = {"model_type": "qwen3_5_moe", "num_hidden_layers": 2, "num_attention_heads": 2,
       "num_key_value_heads": 1, "hidden_size": 8}
KV_PER_TOKEN = 2 * 2 * 1 * 4 * 2          # K and V x 2 layers x 1 head x dim 4, bf16


def _artifact(d, vocab=10):
    d.mkdir()
    (d / "config.json").write_text(json.dumps({**CFG, "vocab_size": vocab}))
    save_file({"model.embed_tokens.weight": np.zeros(25, np.float32),
               "model.layers.0.w": np.zeros(4, np.float32),
               "model.layers.1.w": np.zeros(8, np.float32)},
              str(d / "model.safetensors"))
    return d


def test_memory_need_is_top_level_plus_the_largest_layer_the_kv_and_the_logits(tmp_path):
    d = _artifact(tmp_path / "m")
    logits = stream_score.STREAM_LOGIT_COPIES * 6 * 10 * 4
    held = 100 + 32 + 6 * KV_PER_TOKEN + logits   # the layer whole: lazy is not free
    assert stream_score.memory_need(d, 6) == held
    assert stream_score.memory_need(d, 6, save_full=True) == held + 6 * 10 * 4
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / stream_score.FULL_CACHE).write_bytes(b"\0" * 7)
    assert stream_score.memory_need(d, 6, cache) == held + 7


def test_memory_need_prices_a_tuned_snapshot(tmp_path):
    d = _artifact(tmp_path / "m")
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"dtypes": {"model.layers.1.w": "float32",
                                                         "not.in.base": "bfloat16"}}))
    base = stream_score.memory_need(d, 6)
    assert stream_score.memory_need(d, 6, tuned=f"{run}:4") == base + 32 + 32
    # a param the artifact does not hold is priced from the run's init shape:
    # 4 elements as a bf16 cast and an fp32 master
    save_file({"not.in.base": np.zeros(4, np.float32)}, str(run / "init.safetensors"))
    assert stream_score.memory_need(d, 6, tuned=f"{run}:4") == base + 64 + 4 * 2 + 4 * 4


def _header_only(d, cfg, tensors):
    """A fake artifact whose safetensors header declares `tensors`
    ({name: bytes}) without writing their data: memory_need prices from
    headers alone, so 100 GiB layers cost nothing to fake."""
    d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    head, off = {}, 0
    for k, n in tensors.items():
        head[k] = {"dtype": "BF16", "shape": [n // 2], "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(head).encode()
    (d / "model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw)
    return d


def test_streamed_ple_tables_leave_the_layer_term(tmp_path):
    shards = {f"model.layers.1.ngram_embedding.shard_{s}.weight": 25 * GIB // 32
              for s in range(128)}                       # ~100 GiB layer 1 (F115)
    d = _header_only(tmp_path / "flash", {**CFG, "vocab_size": 10},
                     {"model.embed_tokens.weight": 2 * GIB, "model.layers.0.w": 3 * GIB,
                      "model.layers.1.w": GIB, **shards})
    eager = stream_score.memory_need(d, 6)
    streamed = stream_score.memory_need(d, 6, stream_ple=True)
    assert eager - streamed == 101 * GIB - 3 * GIB    # layer 1 whole -> layer 0
    assert streamed < 96 * GIB < eager


def test_stream_ple_leaves_a_teacher_without_ple_tables_unchanged(tmp_path):
    # the 35B/27B/397B teachers (24-40 GiB layers) keep their price
    d = _header_only(tmp_path / "moe", {**CFG, "vocab_size": 10},
                     {"model.embed_tokens.weight": 2 * GIB,
                      "model.layers.0.mlp.experts.w": 40 * GIB,
                      "model.layers.1.mlp.experts.w": 24 * GIB})
    need = stream_score.memory_need(d, 6)
    assert need == stream_score.memory_need(d, 6, stream_ple=True)
    assert 42 * GIB <= need < 43 * GIB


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
