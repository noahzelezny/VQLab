"""queue/after (CPU): resolving a queue's `after`, and judging its upstreams --
cycles, never-started and dead-runner upstreams, another box's runner."""
import json
import os
import time
import types

import pytest

from vqlab.queue import after


def _q(root, dirname, **state):
    d = root / dirname
    d.mkdir()
    (d / "state.json").write_text(json.dumps({"steps": [], **state}))
    return d


@pytest.fixture
def qroot(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_QUEUE_DIR", str(tmp_path))
    monkeypatch.setattr(after, "POLL_S", 0.0)
    # every pid in these states is this test's: make it read as a live runner
    monkeypatch.setattr(after.report, "pid_cmdline", lambda pid: "vqlab.cli queue run x")
    return tmp_path


def test_resolve_names_the_newest_full_run_and_takes_paths_as_given(qroot):
    _q(qroot, "1-a", name="a")
    new = _q(qroot, "2-a", name="a")
    _q(qroot, "3-a-preflight", name="a", preflight=True)
    me = _q(qroot, "4-b", name="b")
    assert after.resolve(["a", str(new)], exclude=me) == ([("a", new), (str(new), new)], [])
    found, probs = after.resolve(["b", str(me), "nope", str(qroot / "gone")], exclude=me)
    assert found == [] and len(probs) == 4     # never itself; a miss is loud


def test_pin_refuses_a_name_whose_newest_run_already_ended(qroot, capsys):
    old = _q(qroot, "1-a", name="a", status="passed", created="then")
    me = _q(qroot, "2-b", name="b")
    state = {}
    probs = after.pin(me, state, ["a"])
    assert probs and "already ended (passed)" in probs[0]
    assert after.pin(me, state, [str(old)]) == []       # a path names a finished run on purpose
    assert state["after_resolved"] == [{"entry": str(old), "dir": str(old),
                                        "status": "passed", "created": "then"}]
    assert f"after: {old} -> {old} (passed, created then)" in capsys.readouterr().out


def test_a_cycle_fails_at_once(qroot):
    me = qroot / "1-a"
    b = _q(qroot, "2-b", status="running", pid=os.getpid(), waiting_on=[str(qroot / "3-c")])
    _q(qroot, "3-c", status="running", pid=os.getpid(), waiting_on=[str(me)])
    _q(qroot, "1-a", status="running", pid=os.getpid())
    assert after.wait(me, [b], lambda: False) == ["after: cycle 1-a -> 2-b -> 3-c -> 1-a"]


def test_an_upstream_that_never_started_fails_after_the_grace(qroot, monkeypatch):
    up = _q(qroot, "1-a", status="created")
    monkeypatch.setattr(after, "CREATED_GRACE_S", 0.0)
    assert "never started" in after.wait(qroot / "2-b", [up], lambda: False)[0]


def test_a_died_upstream_fails_and_a_passed_one_goes_on(qroot):
    dead = _q(qroot, "1-a", status="running", pid=2**22 + 12345)     # no such pid
    ok = _q(qroot, "2-a", status="passed")
    assert after.wait(qroot / "3-b", [ok, dead], lambda: False) == ["after: 1-a ended died"]
    assert after.wait(qroot / "3-b", [ok], lambda: False) == []
    assert after.wait(qroot / "3-b", [dead], lambda: True) is None     # stopped first


def test_another_boxs_upstream_is_asked_over_ssh(qroot, monkeypatch):
    up = _q(qroot, "1-a", status="running", pid=1, host="elsewhere-box", qdir="/shared/1-a")
    asked = []
    monkeypatch.setattr(after.remote, "status_on",
                        lambda host, qdir: asked.append((host, qdir)) or ("failed", None))
    assert after.wait(qroot / "2-b", [up], lambda: False) == [
        "after: 1-a's runner on elsewhere-box is gone (failed there)"]
    assert asked == [("elsewhere-box", "/shared/1-a")]


def test_an_unreachable_box_is_bounded_by_after_timeout(qroot, monkeypatch):
    up = _q(qroot, "1-a", status="running", pid=1, host="elsewhere-box")
    monkeypatch.setattr(after.remote, "status_on", lambda host, qdir: (None, "cannot reach"))
    assert "after_timeout_s" in after.wait(qroot / "2-b", [up], lambda: False,
                                           timeout_s=1e-9)[0]


def test_an_upstream_whose_state_is_gone_fails(qroot):
    up = _q(qroot, "1-a", status="running", pid=os.getpid())
    (up / "state.json").unlink()
    assert after.wait(qroot / "2-b", [up], lambda: False) == ["after: 1-a's state.json is gone"]


def test_a_refused_pin_keeps_no_resolution(qroot):
    _q(qroot, "1-a", name="a", status="running", pid=os.getpid())
    state = {"after_resolved": [{"dir": "stale"}]}
    assert after.pin(qroot / "2-b", state, ["a", "typo"]) and "after_resolved" not in state


def test_a_path_entry_is_stored_absolute(qroot, monkeypatch):
    up = _q(qroot, "1-a", status="running", pid=os.getpid())
    monkeypatch.chdir(qroot)
    assert after.resolve(["./1-a"]) == ([("./1-a", up.resolve())], [])


def test_a_path_to_a_run_that_already_failed_is_refused(qroot):
    ok = _q(qroot, "1-a", status="passed")
    bad = _q(qroot, "2-a", status="stopped")
    assert after.pin(qroot / "3-b", {}, [str(ok)]) == []
    assert after.pin(qroot / "3-b", {}, [str(bad)]) == [f"after: {bad} already ended stopped; "
                                                         "it can never pass"]


def test_a_stop_ends_the_poll_sleep_at_once(qroot, monkeypatch):
    up = _q(qroot, "1-a", status="running", pid=os.getpid())
    monkeypatch.setattr(after, "POLL_S", 3600.0)
    naps, calls = [], []

    def stop():
        calls.append(1)
        return len(calls) > 1          # true once the first poll has napped one slice
    monkeypatch.setattr(after, "time", types.SimpleNamespace(time=time.time, sleep=naps.append))
    assert after.wait(qroot / "2-b", [up], stop) is None
    assert naps == [after.STOP_SLICE_S]
