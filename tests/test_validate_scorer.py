"""score validate-scorer on tiny random models: PASS on a correct scorer and
on one that only rounds differently, FAIL on a wrong one, REFUSED over the
memory budget or on a corpus too short for a length."""
import json

import mlx.core as mx
import numpy as np
import pytest
from tiny_models import Tok, tiny_artifact, tiny_factory

from vqlab.core.box import memory
from vqlab.score import stream_score, validate_scorer
from vqlab.util.fs import GIB

ROW = list(range(10, 40))           # 29 positions: several 4-token chunks


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """A tiny qwen3_5_moe artifact dir whose loader hands out fresh copies,
    a house corpus that tokenizes to ROW and records under tmp_path."""
    mx.set_default_device(mx.cpu)
    cfg, build, weights = tiny_factory(moe=True)
    d = tiny_artifact(tmp_path / "m", cfg, weights)
    import mlx_lm.utils
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda _p: Tok())
    monkeypatch.setattr(stream_score.runtime_load, "load_for_family",
                        lambda *a, **k: (build(), {}))
    monkeypatch.setattr(validate_scorer.clamps, "corpus_ids",
                        lambda _tok, _name, n: ROW[: n + 1])
    monkeypatch.setattr(validate_scorer.config, "records", lambda: tmp_path / "records")
    monkeypatch.setattr(validate_scorer.config, "scratch", lambda: tmp_path / "scratch")
    monkeypatch.delenv("VQLAB_SKIP_DISK_CHECK", raising=False)
    return d


def _run(d, tokens="8,29"):
    return validate_scorer.main(["--model", str(d), "--tokens", tokens, "--chunk", "4"])


def _record(tmp_path):
    (f,) = (tmp_path / "records" / validate_scorer.RECORDS_SUBDIR).glob("qwen3_5_moe-*.json")
    return json.loads(f.read_text())


def test_a_correct_scorer_passes_and_is_recorded(tiny, tmp_path, capsys):
    assert _run(tiny) == 0
    rec = _record(tmp_path)
    assert rec["verdict"] == "PASS"
    assert [r["tokens"] for r in rec["lengths"]] == [8, 29]
    assert all(r["exact"] and r["mean_kl"] == 0.0 for r in rec["lengths"])
    assert rec["lengths"][0]["ids_sha256"] == validate_scorer.ids_sha256(ROW[:9])
    assert rec["scorer"].endswith("score_qwen3_5_moe")
    assert rec["argv"][-2:] == ["--chunk", "4"] and rec["chunk"] == 4
    assert {"corpus_sha256", "lazy_over_gb", "cpu_stream_load"} <= rec.keys()
    assert {"measured", "numerics", "code"} <= rec.keys()
    assert rec["rule5"] is False                       # not 2048 + 12288 at chunk 512
    assert "rule5=false" in capsys.readouterr().out


def _bugged(monkeypatch, bug):
    """The family's scorer with `bug` applied to each row's logits."""
    real = stream_score.SCORERS["qwen3_5_moe"]["fn"]

    def fn(model, rows, args):
        for lg in real(model, rows, args):
            yield bug(lg)
    monkeypatch.setitem(stream_score.SCORERS["qwen3_5_moe"], "fn", fn)


def _ulp_up(lg):
    """Every logit one ulp up: a path that only rounds differently."""
    return mx.array(np.nextafter(np.array(lg), np.float32(np.inf)))


def test_a_scorer_that_only_rounds_differently_passes(tiny, tmp_path, monkeypatch):
    _bugged(monkeypatch, _ulp_up)
    assert _run(tiny) == 0
    rec = _record(tmp_path)
    assert rec["verdict"] == "PASS"
    assert all(not r["exact"] and 0 < r["max_abs_logit_diff"] < 1e-5 for r in rec["lengths"])


@pytest.mark.parametrize("bug", [
    lambda lg: mx.concatenate([lg[1:], lg[-1:]], axis=0),                # off by one position
    lambda lg: lg + mx.arange(lg.shape[-1], dtype=mx.float32) * 1e-3,    # a drifting bias
], ids=["offset", "bias"])
def test_a_wrong_scorer_fails(tiny, tmp_path, monkeypatch, bug):
    _bugged(monkeypatch, bug)
    assert _run(tiny) == 1
    rec = _record(tmp_path)
    assert rec["verdict"] == "FAIL"
    assert not any(r["passed"] or r["exact"] for r in rec["lengths"])


def test_over_the_memory_budget_is_refused_before_any_pass(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(validate_scorer, "validation_need", lambda *_a: 500 * GIB)
    monkeypatch.setattr(memory, "ram_bytes", lambda: 96 * GIB)
    monkeypatch.setattr(stream_score, "row_logits_of", lambda *a: pytest.fail("scored"))
    with pytest.raises(SystemExit,
                       match=r"REFUSED: this scorer validation needs ~500\.0 GiB.*96 GiB of RAM"):
        _run(tiny)
    assert not (tmp_path / "records").exists()


def test_a_corpus_shorter_than_a_length_is_refused(tiny, tmp_path):
    with pytest.raises(SystemExit, match=r"fewer than the requested \[40\]"):
        _run(tiny, "8,40")
    assert not (tmp_path / "records").exists()


def test_the_price_is_the_larger_phase_with_everything_the_class_loads(tiny):
    _, build, _ = tiny_factory(moe=True)
    loaded = validate_scorer.param_bytes(build())
    need = validate_scorer.validation_need(tiny, loaded, 29, 4)
    assert need >= stream_score.memory_need(tiny, 29)
    assert need > loaded + 4 * 96 * 4                  # weights + one read-back chunk
    assert validate_scorer.validation_need(tiny, loaded + GIB, 29, 4) == need + GIB


def test_chunk_comparison_equals_a_whole_row_comparison():
    """compare_chunks over a reference fed chunk by chunk equals one fed
    whole: the running float64 sums are exact over the split."""
    rng = np.random.default_rng(0)
    row = [int(t) for t in rng.integers(0, 50, 21)]
    ref, got = (mx.array(rng.standard_normal((20, 50)).astype(np.float32)) for _ in "ab")
    whole = validate_scorer.compare_chunks(row, iter([ref]), got)
    parts = validate_scorer.compare_chunks(row, iter([ref[:7], ref[7:14], ref[14:]]), got)
    assert whole.mean_kl == pytest.approx(parts.mean_kl, rel=1e-12)
    assert whole.mean_nll_streamed == pytest.approx(parts.mean_nll_streamed, rel=1e-12)
    assert whole.max_kl == parts.max_kl and whole.top1_agreement == parts.top1_agreement


def test_rule5_is_true_only_for_the_rule5_lengths_at_the_house_chunk(tiny, tmp_path,
                                                                     monkeypatch, capsys):
    """The tiny model stands in for the real lengths: RULE5_LENGTHS and
    HOUSE_CHUNK patched to 8,29 at chunk 4."""
    monkeypatch.setattr(validate_scorer, "RULE5_LENGTHS", (8, 29))
    monkeypatch.setattr(validate_scorer, "HOUSE_CHUNK", 4)
    assert _run(tiny) == 0
    assert _record(tmp_path)["rule5"] is True
    assert "rule5=true" in capsys.readouterr().out


def test_the_verdict_line_flags_a_dirty_tree(tmp_path):
    rec = {"verdict": "PASS", "rule5": True,
           "code": {"dirty": True, "dirty_files": ["src/x.py", "src/y.py"]}}
    line = validate_scorer.verdict_line(rec, tmp_path / "r.json")
    assert "PASS DIRTY TREE (2 files) rule5=true" in line
    clean = validate_scorer.verdict_line({**rec, "code": {"dirty": False}}, tmp_path / "r.json")
    assert "DIRTY" not in clean


def test_both_minus_inf_contributes_nothing_one_side_fails():
    lg = mx.array([[0.0, -1.0, float("-inf")]])
    same = validate_scorer.compare_chunks([0, 1], iter([lg]), lg)
    assert same.passed and same.mean_kl == 0.0
    off = mx.array([[0.0, float("-inf"), -1.0]])
    assert not validate_scorer.compare_chunks([0, 1], iter([lg]), off).passed


def test_a_target_minus_inf_in_both_passes_is_refused_not_compared():
    lg = mx.array([[0.0, -1.0, float("-inf")]])
    with pytest.raises(SystemExit, match="BOTH passes"):
        validate_scorer.compare_chunks([0, 2], iter([lg]), lg)


def _spill_dir(tmp_path):
    return tmp_path / "scratch" / validate_scorer.SPILL_SUBDIR


def test_spilled_logits_compare_identically_and_are_removed(tiny, tmp_path, capsys):
    """The spilled map gives the same numbers as the in-RAM logits, the
    record says so, and no spill file outlives the run."""
    rng = np.random.default_rng(1)
    row = [int(t) for t in rng.integers(0, 50, 21)]
    ref, got = (mx.array(rng.standard_normal((20, 50)).astype(np.float32)) for _ in "ab")
    in_ram = validate_scorer.compare_chunks(row, iter([ref[:8], ref[8:]]), got)
    path = tmp_path / "s" / "x.npy"
    with validate_scorer.spill_logits(got, path, 3) as m:
        assert path.exists() and not m.flags.writeable
        spilled = validate_scorer.compare_chunks(row, iter([ref[:8], ref[8:]]), m)
        del m
    assert spilled == in_ram and not path.exists()
    assert _run(tiny) == 0
    assert _record(tmp_path)["streamed_logits"] == "spilled"
    assert "streamed logits spilled to" in capsys.readouterr().out
    assert not any(_spill_dir(tmp_path).iterdir())


def test_the_spill_file_is_removed_when_the_comparison_fails(tiny, tmp_path, monkeypatch):
    def boom(*_a):
        assert any(_spill_dir(tmp_path).iterdir())
        raise RuntimeError("reference died")
    monkeypatch.setattr(validate_scorer, "compare_chunks", boom)
    with pytest.raises(RuntimeError, match="reference died"):
        _run(tiny)
    assert not any(_spill_dir(tmp_path).iterdir())


def test_the_price_drops_by_the_kept_logits(tiny):
    """One more position grows the resident phase by its cache only: the
    streamed [S, V] logits are on scratch, not priced in RAM."""
    est, loaded = validate_scorer.mem_estimate, 1000 * GIB   # resident phase dominates
    cfg = validate_scorer.read_json(tiny / "config.json")
    grow = (validate_scorer.validation_need(tiny, loaded, 29, 4)
            - validate_scorer.validation_need(tiny, loaded, 28, 4))
    assert grow == est.cache_bytes(cfg, 1, 29) - est.cache_bytes(cfg, 1, 28)
    assert grow < est.logits_bytes(1, stream_score.runtime_load.vocab_size(cfg))


def test_too_little_scratch_for_the_spill_is_refused(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(validate_scorer.config, "free_bytes", lambda _p: GIB)
    monkeypatch.setattr(stream_score, "row_logits_of", lambda *a: pytest.fail("scored"))
    with pytest.raises(SystemExit, match=r"REFUSED \(validate-scorer streamed-logits spill\)"):
        _run(tiny)
