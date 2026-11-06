"""records.provenance: the code state a record reads from git, never failing
the record over it."""
import subprocess

import pytest

from vqlab.records import provenance as p


def test_git_outside_a_checkout_runs_nothing(monkeypatch):
    monkeypatch.setattr(p, "_in_checkout", lambda: False)
    monkeypatch.setattr(p, "git", lambda *a, **kw: pytest.fail("git was asked"))
    assert p._git("rev-parse", "HEAD") == ""


@pytest.mark.parametrize("err", [RuntimeError("git rev-parse HEAD: fatal"), OSError("no git"),
                                 subprocess.TimeoutExpired("git", 10)])
def test_git_failure_or_hang_is_empty(monkeypatch, err):
    def git(*a, **kw):
        raise err
    monkeypatch.setattr(p, "_in_checkout", lambda: True)
    monkeypatch.setattr(p, "git", git)
    assert p._git("rev-parse", "HEAD") == ""


def test_git_in_a_checkout_is_vcs_git_under_the_timeout(monkeypatch):
    calls = []

    def git(*a, **kw):
        calls.append((a, kw))
        return " M src/x.py"
    monkeypatch.setattr(p, "_in_checkout", lambda: True)
    monkeypatch.setattr(p, "git", git)
    assert p.code_state()["dirty_files"] == ["src/x.py"]
    assert calls[0] == (("status", "--porcelain", "--", "src"), {"timeout_s": p.GIT_TIMEOUT_S})
