"""queue/validate.py: a missing Hub owner never costs the night's summary."""
import argparse

from vqlab.queue import validate as V


def test_run_writes_morning_md_with_an_owner_placeholder(tmp_path, monkeypatch):
    entries = [{"name": "Model-VQ-3bpw", "artifact": "/a", "cmds": ["smoke {art}"],
                "status": "pending", "note": ""},
               {"name": "someone--Other-VQ", "artifact": "/b", "cmds": ["smoke {art}"],
                "status": "pending", "note": ""}]
    monkeypatch.setattr(V, "_load", lambda: entries)
    monkeypatch.setattr(V, "_save", lambda _e: None)
    monkeypatch.setattr(V, "_state", lambda: tmp_path)
    monkeypatch.setattr(V, "_run_entry", lambda e, log, t: (True, None))
    monkeypatch.delenv("VQLAB_HUB_OWNER", raising=False)
    monkeypatch.setenv("VQLAB_CONFIG", str(tmp_path / "none.toml"))
    V.config._file_table.cache_clear()
    V.cmd_run(argparse.Namespace(timeout_min=1))
    V.config._file_table.cache_clear()
    text = (tmp_path / "MORNING.md").read_text()
    assert "--repo <owner>/Model-VQ-3bpw" in text and "[hub] owner" in text
    assert "--repo someone/Other-VQ" in text
    assert [e["status"] for e in entries] == ["pass", "pass"]
