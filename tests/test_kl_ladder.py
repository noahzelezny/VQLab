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


def _ladder(monkeypatch):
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
        return {"model": model, "mean_kl_millinats": 1.0, "ppl": 2.0}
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
