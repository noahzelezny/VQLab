"""util.vcs: a checkout's tracked changes and a clone at this repo's HEAD."""
import subprocess

import pytest

from vqlab.util import vcs


def test_a_clone_that_is_not_a_checkout_is_a_clone_error(tmp_path, monkeypatch):
    """git failing in an existing dir (not a checkout) is a CloneError, the
    one error check_clones turns into its refusal."""
    def git(*a, cwd=vcs.REPO):
        raise RuntimeError(f"git {' '.join(a)}: not a git repository")
    monkeypatch.setattr(vcs, "git", git)
    with pytest.raises(vcs.CloneError, match=f"{tmp_path}: git rev-parse HEAD: not a git"):
        vcs.clone_at_head(tmp_path)


def test_dirty_is_the_tracked_status_and_guards_a_fast_forward(tmp_path, monkeypatch):
    calls = []

    def git(*a, cwd=vcs.REPO):
        calls.append((a, cwd))
        return " M src/x.py"
    monkeypatch.setattr(vcs, "git", git)
    assert vcs.dirty(tmp_path) == " M src/x.py"
    assert calls == [(("status", "--porcelain", "--untracked-files=no"), tmp_path)]
    with pytest.raises(vcs.CloneError, match="has local changes; refusing to fast-forward"):
        vcs.clone_at_head(tmp_path, fast_forward=True)


def test_git_passes_its_timeout_and_keeps_a_porcelain_status_column(tmp_path, monkeypatch):
    seen = {}

    def run(cmd, **kw):
        seen.update(kw)
        return subprocess.CompletedProcess(cmd, 0, stdout=" M src/x.py\n", stderr="")
    monkeypatch.setattr(vcs.subprocess, "run", run)
    assert vcs.git("status", "--porcelain", cwd=tmp_path, timeout_s=2.5) == " M src/x.py"
    assert seen["timeout"] == 2.5 and seen["cwd"] == tmp_path


def test_git_raises_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(vcs.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 128, stdout="", stderr="fatal: nope\n"))
    with pytest.raises(RuntimeError, match="git rev-parse HEAD: fatal: nope"):
        vcs.git("rev-parse", "HEAD", cwd=tmp_path)
