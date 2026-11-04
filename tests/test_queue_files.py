"""queue.files: which preflights already have a full run, read from the
queue dirs' state.json `source`."""
import json

import pytest

from vqlab.queue import files as qf


def _q(root, name, text):
    d = root / name
    d.mkdir()
    (d / "state.json").write_text(text)
    return d


def test_full_run_started_follows_the_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_QUEUE_DIR", str(tmp_path))
    pf = _q(tmp_path, "1-a-preflight", json.dumps({"preflight": True}))
    other = _q(tmp_path, "2-b-preflight", json.dumps({"preflight": True}))
    _q(tmp_path, "3-a", json.dumps({"source": str((pf / "queue.json").resolve())}))
    assert qf.sources() == {str((pf / "queue.json").resolve())}
    assert qf.full_run_started(pf) and not qf.full_run_started(other)
    assert not qf.full_run_started(pf, started=set())   # a precomputed set is used as given


def test_a_half_written_state_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_QUEUE_DIR", str(tmp_path))
    _q(tmp_path, "1-broken", "")
    _q(tmp_path, "2-a", json.dumps({"source": "/x/q.json"}))
    assert qf.sources() == {"/x/q.json"}


def test_a_clone_that_is_not_a_checkout_is_a_clone_error(tmp_path, monkeypatch):
    """git failing in an existing dir (not a checkout) is a CloneError, the
    one error check_clones turns into its refusal."""
    def git(*a, cwd=qf.REPO):
        raise RuntimeError(f"git {' '.join(a)}: not a git repository")
    monkeypatch.setattr(qf, "git", git)
    with pytest.raises(qf.CloneError, match=f"{tmp_path}: git rev-parse HEAD: not a git"):
        qf.clone_at_head(tmp_path)


def test_dirty_is_the_tracked_status_and_guards_a_fast_forward(tmp_path, monkeypatch):
    calls = []

    def git(*a, cwd=qf.REPO):
        calls.append((a, cwd))
        return " M src/x.py"
    monkeypatch.setattr(qf, "git", git)
    assert qf.dirty(tmp_path) == " M src/x.py"
    assert calls == [(("status", "--porcelain", "--untracked-files=no"), tmp_path)]
    with pytest.raises(qf.CloneError, match="has local changes; refusing to fast-forward"):
        qf.clone_at_head(tmp_path, fast_forward=True)
