"""score/kl_ladder.py: a tuned rung (a distill snapshot loaded onto its
base, no export), the memory pause passed on, and resume per cell; the
scorer subprocess is faked."""
import subprocess

import numpy as np
import pytest
from safetensors.numpy import save_file

from vqlab.core.box import memory
from vqlab.score import kl_ladder as KL


def test_a_memory_pause_in_a_cell_exits_paused(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, memory.PAUSED_EXIT, "", "PAUSED-MEMORY: busy"))
    with pytest.raises(SystemExit) as e:
        KL.score_one("py", "m", "c", "prose", 8, 8, False, 8.0)
    assert e.value.code == memory.PAUSED_EXIT


def test_rung_args():
    assert KL.rung_args(None, False) == []
    assert KL.rung_args("r:4", True) == ["--tuned", "r:4", "--force-memory"]
    assert KL.rung_args(None, False, True) == ["--allow-unvalidated"]


def test_a_saved_cell_resumes_only_for_the_same_tuned_snapshot():
    rec = {"model": "/b", "_cache_dir": "c", "_tuned": "r:2"}
    assert not KL.resume_mismatch(rec, "/b", "c", "r:2", None, False)
    assert KL.resume_mismatch(rec, "/b", "c", "r:4", None, False).startswith("tuned mismatch")
    assert KL.resume_mismatch(rec, "/b", "c", None, None, False)


def test_cells_scored_with_and_without_the_mlx_limit_never_mix():
    old = {"model": "/b", "_cache_dir": "c", "_tuned": None}          # before the guard
    limited = {**old, "memory": {"limit_applied": True, "limit_gib": 80.0}}
    forced = {**old, "memory": {"forced": True, "limit_applied": False}}
    assert KL.resume_mismatch(old, "/b", "c", None, None, True).startswith("limit mismatch")
    assert not KL.resume_mismatch(old, "/b", "c", None, None, False)
    assert not KL.resume_mismatch(limited, "/b", "c", None, None, True)
    assert KL.resume_mismatch(limited, "/b", "c", None, None, False)
    assert not KL.resume_mismatch(forced, "/b", "c", None, None, False)


def _ladder(monkeypatch, unvalidated=()):
    """kl-ladder with its scorer faked; a rung named in `unvalidated` comes
    back stamped as stream_score --allow-unvalidated stamps it."""
    cells, indexed = [], []
    monkeypatch.setattr(KL, "read_caches", lambda c: {
        n: {"dir": d, "corpus": "x", "tokens": 4, "chunk": 4} for n, d in c.items()})
    monkeypatch.setattr(KL, "_preflight_builds", lambda *a: None)
    monkeypatch.setattr("vqlab.core.artifacts.pin_record.check_pin", lambda d: (True, ""))
    monkeypatch.setattr("vqlab.records.provenance.measured", lambda d: {"path": d})
    monkeypatch.setattr(KL, "index_cells", lambda t, b, skip, m: indexed.append(skip))

    def score(python, model, cache, corpus, tokens, chunk, ple, lazy, per_pos=None,
              allow_build_mismatch=False, extra=()):
        cells.append((model, list(extra)))
        save_file({"kl_millinats": np.ones(4, np.float32)}, per_pos)
        rec = {"model": model, "mean_kl_millinats": 1.0, "ppl": 2.0}
        return {**rec, "unvalidated": True} if model in unvalidated else rec
    monkeypatch.setattr(KL, "score_one", score)
    return cells, indexed


def test_a_tuned_rung_scores_its_base_with_the_snapshot_and_is_not_indexed(
        tmp_path, monkeypatch):
    cells, indexed = _ladder(monkeypatch)
    argv = ["--cache", "prose=c", "--rung", "base=/b", "--rung", "s2=/b",
            "--tuned", "s2=/run:2", "--per-pos-dir", str(tmp_path), "--force-memory"]
    KL.main(argv)
    assert cells == [("/b", ["--force-memory"]),
                     ("/b", ["--tuned", "/run:2", "--force-memory"])]
    assert indexed == [["s2"]]
    KL.main(argv)                                              # every cell resumes
    assert len(cells) == 2


def test_tuned_must_name_a_rung(tmp_path, monkeypatch):
    _ladder(monkeypatch)
    with pytest.raises(SystemExit, match="names no --rung: x"):
        KL.main(["--cache", "prose=c", "--rung", "base=/b", "--tuned", "x=/run:2",
                 "--per-pos-dir", str(tmp_path)])


def test_a_preflight_drops_the_later_rungs_tuned_with_them(tmp_path, monkeypatch):
    """--preflight keeps the first cache x first rung; a --tuned naming a later
    rung is no error there (and a misnamed one still is)."""
    cells, _ = _ladder(monkeypatch)
    KL.main(["--cache", "prose=c", "--cache", "code=d", "--rung", "base=/b",
             "--rung", "s2=/b", "--tuned", "s2=/run:2", "--per-pos-dir",
             str(tmp_path), "--force-memory", "--preflight"])
    assert cells == [("/b", ["--force-memory"])]
    with pytest.raises(SystemExit, match="names no --rung: x"):
        KL.main(["--cache", "prose=c", "--rung", "base=/b", "--rung", "s2=/b",
                 "--tuned", "x=/run:2", "--per-pos-dir", str(tmp_path), "--preflight"])


def test_allow_unvalidated_reaches_every_cell_and_heads_the_table(tmp_path, monkeypatch, capsys):
    import json
    cells, _ = _ladder(monkeypatch, unvalidated=("/a", "/b"))
    out = tmp_path / "ladder.json"
    KL.main(["--cache", "prose=c", "--rung", "a=/a", "--rung", "b=/b", "--allow-unvalidated",
             "--per-pos-dir", str(tmp_path), "--out", str(out)])
    assert all(extra == ["--allow-unvalidated"] for _, extra in cells)
    text = capsys.readouterr().out
    assert "UNVALIDATED SCORER" in text and "[U]" in text
    rec = json.loads(out.read_text())
    assert rec["allow_unvalidated"] and rec["unvalidated_cells"] == ["a x prose", "b x prose"]
    assert rec["paired"]["b"]["prose"]["n"] == 4            # [U] with [U] pairs


def test_a_stamped_cell_never_pairs_with_an_unstamped_one(tmp_path, monkeypatch, capsys):
    import json
    _ladder(monkeypatch, unvalidated=("/b",))
    out = tmp_path / "ladder.json"
    KL.main(["--cache", "prose=c", "--rung", "a=/a", "--rung", "b=/b", "--allow-unvalidated",
             "--per-pos-dir", str(tmp_path), "--out", str(out)])
    assert "REFUSED: [U] mix" in capsys.readouterr().out
    assert "UNVALIDATED" in json.loads(out.read_text())["paired"]["b"]["prose"]["refused"]


def test_a_cell_of_another_scorer_variant_is_rescored_not_resumed():
    rec = {"model": "/b", "_cache_dir": "c", "_tuned": None,
           "numerics": {"scorer_variant": "shared-clamp"}}
    why = KL.resume_mismatch(rec, "/b", "c", None, {"scorer_variant": "shared-clamp+f32-head"},
                             False)
    assert why == "build mismatch: scorer_variant"


def test_a_saved_cell_whose_validation_stamp_is_stale_is_rescored():
    base = {"model": "/b", "_cache_dir": "c", "_tuned": None}
    stamped = {**base, "unvalidated": True}
    assert not KL.resume_mismatch(stamped, "/b", "c", None, None, False, True)
    assert KL.resume_mismatch(stamped, "/b", "c", None, None, False, False).startswith(
        "validation mismatch")                                  # validated since
    assert KL.resume_mismatch(base, "/b", "c", None, None, False, True).startswith(
        "validation mismatch")                                  # un-validated since
    assert not KL.resume_mismatch(base, "/b", "c", None, None, False, False)


def test_scorer_unvalidated_reads_the_rungs_family(tmp_path):
    import json
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v4"}))
    assert KL.scorer_unvalidated(str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"model_type": "qwen3_5"}}))
    assert not KL.scorer_unvalidated(str(tmp_path))
    assert not KL.scorer_unvalidated(str(tmp_path / "absent"))


def test_a_resident_kl_cache_is_refused_by_the_gate_before_any_gpu_minute(tmp_path):
    import json
    (tmp_path / "meta.json").write_text(json.dumps({"gate_cache": False, "seq_len": 4}))
    with pytest.raises(SystemExit, match="gate_cache false"):
        KL.read_caches({"prose": str(tmp_path)})
