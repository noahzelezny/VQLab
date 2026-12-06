"""queue runner (CPU): a resumed queue's state is the new runner's, not the
last attempt's -- for `queue wait` and for `queue status`."""
import argparse
import json
import os
import sys
import time
import types

import pytest

from vqlab import config
from vqlab.queue import report as rq
from vqlab.queue import runner


def _died_queue(tmp):
    d = tmp / "q"
    d.mkdir()
    state = {"status": "running", "pid": 2**22 + 12345,     # no such pid
             "steps": [{"name": "s", "status": "pending"}]}
    (d / "state.json").write_text(json.dumps(state))
    return d


def test_detach_claims_a_resumed_queue(tmp_path, monkeypatch):
    """`run --resume --detach` then `wait` at once: the old runner's dead pid
    must not read as `died` before the new runner writes its state."""
    d = _died_queue(tmp_path)
    monkeypatch.setattr(runner, "cli_launch",
                        lambda: ([sys.executable], dict(os.environ), str(tmp_path)))
    monkeypatch.setattr(runner.subprocess, "Popen",
                        lambda *a, **k: argparse.Namespace(pid=os.getpid()))
    monkeypatch.setattr(rq, "pid_cmdline",
                        lambda pid: f"python -m vqlab.cli queue run --resume {d}")
    a = argparse.Namespace(lease_wait=1, force=False, override_reservation=False,
                           keep_preflight=False, json=False)
    runner._detach(d, a)
    assert json.loads((d / "state.json").read_text())["host"] == config.short_host()
    assert rq.wait([d], timeout=0.05, poll=0.01) == 2      # running, not died


def test_a_rerun_step_drops_the_last_attempts_verdict(tmp_path, monkeypatch):
    rec = {"name": "s", "status": "stopped", "rc": -15, "seconds": 588.3, "attempts": 2,
           "finished": "then", "reasons": ["exit code -15"], "warnings": []}
    state = {"tree": str(tmp_path), "qdir": str(tmp_path), "steps": [rec]}
    seen = {}

    def spawn(*a):
        seen.update(rec)
        return 0
    monkeypatch.setattr(runner, "_spawn", spawn)
    monkeypatch.setattr(runner._steps, "env", lambda st, state, outs=None, pfenv=None: {})
    runner._attempts({}, rec, tmp_path, state, ["true"], {}, 0)
    assert seen["status"] == "running"
    assert not {"rc", "seconds", "attempts", "finished", "reasons", "warnings"} & seen.keys()


def test_a_memory_pause_relaunches_without_spending_a_retry(tmp_path, monkeypatch):
    rec = {"name": "s", "status": "pending"}
    state = {"tree": str(tmp_path), "qdir": str(tmp_path), "steps": [rec]}
    rcs, seen, rang = [75, 75, 0], [], []

    def spawn(*a):
        seen.append(rec["status"])
        return rcs.pop(0)
    monkeypatch.setattr(runner, "_spawn", spawn)
    monkeypatch.setattr(runner._steps, "env", lambda st, state, outs=None, pfenv=None: {})
    monkeypatch.setattr(runner.memory, "wait_for_room", lambda need, s, stopped: True)
    monkeypatch.setattr(runner.alerts, "alert", lambda step, why: rang.append(step))
    v = runner._attempts({"name": "s"}, rec, tmp_path, state, ["true"], {}, 0)
    assert v["ok"] and v["attempt"] == 1 and rec["pauses"] == 2
    assert rang == ["s", "s"] and seen == ["running"] * 3
    assert sorted(p.name for p in tmp_path.glob("stdout*")) == []    # spawn wrote none


def test_pauses_past_the_cap_end_the_step_paused(tmp_path, monkeypatch):
    rec = {"name": "s", "status": "pending"}
    state = {"tree": str(tmp_path), "qdir": str(tmp_path), "steps": [rec]}
    monkeypatch.setattr(runner, "_spawn", lambda *a: 75)
    monkeypatch.setattr(runner.memory, "MAX_PAUSES", 2)
    monkeypatch.setattr(runner._steps, "env", lambda st, state, outs=None, pfenv=None: {})
    monkeypatch.setattr(runner.memory, "wait_for_room", lambda need, s, stopped: True)
    monkeypatch.setattr(runner.alerts, "alert", lambda step, why: None)
    v = runner._attempts({"name": "s"}, rec, tmp_path, state, ["true"], {}, 5)
    assert v["verdict"] == "paused" and rec["pauses"] == 3


def test_a_step_records_its_declared_env_in_the_verdict(tmp_path, monkeypatch):
    """The env a step declares is recorded in the verdict, machine-independent
    (only what the step asked for): a runner can see which env a step ran with
    without a machine-specific resolved map."""
    rec = {"name": "s", "status": "pending"}
    state = {"tree": str(tmp_path), "qdir": str(tmp_path), "steps": [rec]}
    monkeypatch.setattr(runner, "_spawn", lambda *a: 0)
    monkeypatch.setattr(runner._steps, "env", lambda st, state, outs=None, pfenv=None: {})
    v = runner._attempts({"name": "s", "env": {"VQLAB_PREFILL_CHUNK": "512"}},
                         rec, tmp_path, state, ["true"], {}, 0)
    assert v["env"] == {"VQLAB_PREFILL_CHUNK": "512"}
    v = runner._attempts({"name": "s"}, rec, tmp_path, state, ["true"], {}, 0)
    assert v["env"] == {}


FOREGROUND = "python -m vqlab.cli queue run night.json --preflight"   # names no dir


def test_strict_runner_pid_takes_the_recorded_command_line(tmp_path, monkeypatch):
    d = _died_queue(tmp_path)
    s = {**json.loads((d / "state.json").read_text()), "pid": os.getpid()}
    monkeypatch.setattr(rq, "pid_cmdline", lambda pid: FOREGROUND)
    assert rq.runner_pid(d, s, strict=True) is None                  # nothing recorded
    assert rq.runner_pid(d, {**s, "runner_cmd": FOREGROUND}, strict=True) == os.getpid()
    reused = {**s, "runner_cmd": "python -m vqlab.cli queue run other.json"}
    assert rq.runner_pid(d, reused, strict=True) is None
    # exact string equality, as documented: the same file spelled another way
    # (absolute vs relative, extra space) is not the recorded runner
    for other in (FOREGROUND.replace("night.json", "/q/night.json"),
                  FOREGROUND.replace(" --", "  --")):
        assert rq.runner_pid(d, {**s, "runner_cmd": other}, strict=True) is None


def test_queue_stop_ends_a_foreground_preflight(tmp_path, monkeypatch, capsys):
    """A foreground `queue run FILE --preflight` records its own command line,
    so `queue stop DIR` signals it: the running step ends, reads `stopped`,
    and the runner exits as a detached one does (4, resumable), its pid and
    command line cleared."""
    d = tmp_path / "q"
    d.mkdir()
    (d / "queue.json").write_text(json.dumps({"steps": [{"name": "s"}, {"name": "t"}]}))
    (d / "state.json").write_text(json.dumps({
        "name": "q", "commit": "0" * 40, "tree": str(tmp_path), "preflight": True,
        "status": "created", "steps": [{"name": "s", "status": "pending"},
                                       {"name": "t", "status": "pending"}]}))
    monkeypatch.setitem(runner._stop, "flag", False)
    monkeypatch.setitem(runner._stop, "proc", None)
    monkeypatch.setattr(runner, "_check_pin", lambda state: None)
    monkeypatch.setattr(runner, "_tidy", lambda *a: None)
    monkeypatch.setattr(runner._steps, "needs_gpu", lambda st: False)
    monkeypatch.setattr(runner.gpu_lease, "pid_cmdline", lambda pid: FOREGROUND)
    monkeypatch.setattr(rq, "pid_cmdline", lambda pid: FOREGROUND)
    monkeypatch.setattr(runner.signal, "signal", lambda *_: None)   # keep pytest's
    sent, real_kill = [], os.kill

    def kill(pid, sig):                     # the runner's SIGTERM goes to its handler
        if pid == os.getpid() and sig == runner.signal.SIGTERM:
            sent.append(pid)
            runner._term(sig, None)
        else:
            real_kill(pid, sig)
    monkeypatch.setattr(runner.os, "kill", kill)
    ran = []

    def fake_step(_q, st, *_rest):
        ran.append(st["name"])
        sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
        p = runner.subprocess.Popen(sleep)
        runner._stop["proc"] = p
        assert runner.main(["stop", str(d)]) == 0       # from "another terminal"
        rc = p.wait(10)
        return {"verdict": "stopped" if runner._stop["flag"] else "pass", "rc": rc}
    monkeypatch.setattr(runner, "run_step", fake_step)
    assert runner.run(d) == 4                  # a stopped step, as when detached
    assert sent == [os.getpid()] and ran == ["s"]
    state = json.loads((d / "state.json").read_text())
    assert state["status"] == "stopped" and state["steps"][0]["status"] == "stopped"
    assert state["steps"][1]["status"] == "pending"
    assert not {"pid", "runner_cmd"} & state.keys()
    assert "--resume" in capsys.readouterr().out


def test_a_step_timeout_counts_active_time_not_thermal_pauses(monkeypatch):
    import subprocess

    import pytest
    now = [0.0]

    class Proc:
        pid, args = 4242, ["x"]

        def wait(self, timeout=None):
            now[0] += timeout
            raise subprocess.TimeoutExpired(self.args, timeout)
    monkeypatch.setattr(runner.time, "time", lambda: now[0])
    monkeypatch.setattr(runner.thermal, "paused_seconds",
                        lambda pid, since: 100.0 if pid == 4242 else 0.0)
    monkeypatch.setattr(runner.thermal, "held_now", lambda pid: False)
    with pytest.raises(subprocess.TimeoutExpired):
        runner._wait_active(Proc(), 50, 0.0)
    assert now[0] == pytest.approx(150.0)          # 50 s active + the 100 s paused


def test_a_step_held_by_a_pause_in_progress_does_not_time_out(monkeypatch):
    import subprocess
    now, checks = [0.0], []

    class Proc:
        pid, args = 4242, ["x"]

        def wait(self, timeout=None):
            now[0] += timeout
            if now[0] >= 200:
                return 0                    # it finishes once the pause ends
            raise subprocess.TimeoutExpired(self.args, timeout)
    monkeypatch.setattr(runner.time, "time", lambda: now[0])
    monkeypatch.setattr(runner.thermal, "paused_seconds", lambda pid, since: 0.0)
    monkeypatch.setattr(runner.thermal, "held_now", lambda pid: checks.append(pid) or True)
    assert runner._wait_active(Proc(), 50, 0.0) == 0
    assert checks and set(checks) == {4242}


# ---------------------------------------------------------------- after, through run()
@pytest.fixture
def chain(tmp_path, monkeypatch):
    """A queue `2-b` after `1-a` (state given per test), run() with the pin
    check, the drain, the tidy, signals, alerts and the GPU lease stubbed; the
    order things happen in is recorded in `events`."""
    monkeypatch.setenv("VQLAB_QUEUE_DIR", str(tmp_path))
    monkeypatch.setattr(runner.after, "POLL_S", 0.0)
    monkeypatch.setattr(runner.after.report, "pid_cmdline", lambda pid: "vqlab.cli queue run x")
    events = []
    monkeypatch.setattr(runner, "_check_pin", lambda state: None)
    monkeypatch.setattr(runner, "_tidy", lambda *a: None)
    monkeypatch.setattr(runner.signal, "signal", lambda *a: None)
    monkeypatch.setattr(runner.alerts, "alert", lambda name, msg: events.append(("alert", msg)))
    monkeypatch.setattr(runner.resv, "refusal", lambda box, override=False: None)
    monkeypatch.setattr(runner.gpu_lease, "acquire_lease",
                        lambda *a, **k: events.append(("lease",)) or 7)
    monkeypatch.setattr(runner.gpu_lease, "release_lease", lambda fd: None)

    def drain(qdir, q, state, todo, preflight, force):
        events.append(("drain",))
        for i in todo:
            state["steps"][i]["status"] = "pass"
        return False
    monkeypatch.setattr(runner, "_drain", drain)
    monkeypatch.setitem(runner._stop, "flag", False)
    up = tmp_path / "1-a"
    up.mkdir()
    me = tmp_path / "2-b"
    me.mkdir()

    def make(up_state, preflight=False, after_=("a",)):
        (up / "state.json").write_text(json.dumps({"name": "a", "steps": [], **up_state}))
        (me / "queue.json").write_text(json.dumps({"name": "b", "after": list(after_), "steps": [
            {"name": "s", "cmd": "kl-ladder"}]}))
        (me / "state.json").write_text(json.dumps({"name": "b", "status": "created", "commit": "c" * 10,
                                                   "tree": str(tmp_path), "preflight": preflight,
                                                   "steps": [{"name": "s", "status": "pending"}]}))
        return me
    return argparse.Namespace(up=up, me=me, make=make, events=events)


def _sleep_in_after(monkeypatch, fn):
    """Run `fn` where the after-wait sleeps, and nowhere else: patching
    time.sleep itself also fires on any other thread's sleep in the test
    process, which once deleted an upstream's state.json before the queue
    had resolved it (a different alert, only in the full suite)."""
    monkeypatch.setattr(runner.after, "time", types.SimpleNamespace(time=time.time, sleep=fn))


def _state(d):
    return json.loads((d / "state.json").read_text())


def test_preflight_ignores_after(chain):
    me = chain.make({"status": "running", "pid": os.getpid()}, preflight=True, after_=["nope"])
    assert runner.run(me) == 0 and chain.events == [("lease",), ("drain",)]


def test_the_lease_is_taken_only_after_the_wait(chain, monkeypatch):
    me = chain.make({"status": "running", "pid": os.getpid()})

    def upstream_passes(_s):
        chain.events.append(("waited",))
        (chain.up / "state.json").write_text(json.dumps({"name": "a", "status": "passed",
                                                         "steps": []}))
    _sleep_in_after(monkeypatch, upstream_passes)
    assert runner.run(me) == 0
    assert chain.events == [("waited",), ("lease",), ("drain",)]
    assert "waiting_on" not in _state(me)
    assert _state(me)["after_resolved"][0]["dir"] == str(chain.up)


def test_a_stop_while_waiting_resumes_into_the_wait_again(chain, monkeypatch):
    me = chain.make({"status": "running", "pid": os.getpid()})
    monkeypatch.setitem(runner._stop, "flag", True)
    assert runner.run(me) == 1
    s = _state(me)
    assert s["status"] == "stopped" and "waiting_on" not in s and "pid" not in s
    monkeypatch.setitem(runner._stop, "flag", False)
    _sleep_in_after(monkeypatch, lambda _s: (chain.up / "state.json").write_text(
        json.dumps({"name": "a", "status": "passed", "steps": []})))
    assert runner.run(me) == 0            # resolved once, waited again
    assert _state(me)["status"] == "passed" and "note" not in _state(me)


def test_a_deferral_after_the_wait_alerts(chain, monkeypatch):
    me = chain.make({"status": "passed"}, after_=[str(chain.up)])
    monkeypatch.setattr(runner.gpu_lease, "acquire_lease", lambda *a, **k: None)
    assert runner.run(me) == 3
    s = _state(me)
    assert s["status"] == "deferred" and "pid" not in s
    assert chain.events and chain.events[0][0] == "alert" and "GPU lease" in chain.events[0][1]


def test_a_reservation_made_during_the_wait_defers_before_the_lease(chain, monkeypatch):
    me = chain.make({"status": "passed"}, after_=[str(chain.up)])
    monkeypatch.setattr(runner.resv, "refusal", lambda box, override=False: "REFUSED: reserved")
    assert runner.run(me) == 3
    assert _state(me)["note"] == "REFUSED: reserved"
    assert chain.events == [("alert", "REFUSED: reserved")]


def test_a_died_upstream_fails_the_queue_loudly(chain, monkeypatch):
    # alive at launch (one dead already is refused there), its runner dies mid-wait
    me = chain.make({"status": "running", "pid": os.getpid()}, after_=[str(chain.up)])
    _sleep_in_after(monkeypatch, lambda _s: (chain.up / "state.json").write_text(
        json.dumps({"name": "a", "status": "running", "pid": 2**22 + 12345, "steps": []})))
    assert runner.run(me) == 4
    assert _state(me)["note"] == "after: 1-a ended died"
    assert chain.events == [("alert", "after: 1-a ended died")]


def test_a_cycle_fails_the_queue(chain):
    me = chain.make({"status": "running", "pid": os.getpid(),
                     "waiting_on": [str(chain.me)]})
    assert runner.run(me) == 4 and "cycle 2-b -> 1-a -> 2-b" in _state(me)["note"]


def test_a_foreign_upstream_whose_runner_is_gone_fails(chain, monkeypatch):
    me = chain.make({"status": "running", "pid": 1, "host": "elsewhere-box"})
    monkeypatch.setattr(runner.after.remote, "status_on", lambda host, qdir: ("failed", None))
    assert runner.run(me) == 4 and "is gone" in _state(me)["note"]


def test_launch_refuses_a_name_that_already_ended(chain):
    me = chain.make({"status": "passed"})
    with pytest.raises(SystemExit) as e:
        runner._pin_after(me)
    assert "already ended" in str(e.value) and _state(me)["status"] == "failed"


def test_a_refused_queue_refuses_again_on_resume(chain):
    me = chain.make({"status": "running", "pid": os.getpid()}, after_=["a", "typo"])
    with pytest.raises(SystemExit):
        runner._pin_after(me)
    assert runner.run(me) == 4                   # --resume / Jobs Resume: refused again
    assert "typo" in _state(me)["note"] and ("drain",) not in chain.events


def test_an_upstream_removed_mid_wait_fails_with_an_alert(chain, monkeypatch):
    me = chain.make({"status": "running", "pid": os.getpid()}, after_=[str(chain.up)])
    _sleep_in_after(monkeypatch, lambda _s: (chain.up / "state.json").unlink())
    assert runner.run(me) == 4
    assert chain.events == [("alert", "after: 1-a's state.json is gone")]


def test_the_pin_is_checked_again_after_the_wait(chain, monkeypatch):
    me = chain.make({"status": "passed"}, after_=[str(chain.up)])
    seen = []

    def check(state):
        seen.append(1)
        if len(seen) > 1:
            raise SystemExit("installed vqlab changed since the queue was created")
    monkeypatch.setattr(runner, "_check_pin", check)
    assert runner.run(me) == 4 and len(seen) == 2
    assert _state(me)["note"].startswith("installed vqlab changed")
    assert chain.events == [("alert", "installed vqlab changed since the queue was created")]


def test_a_tree_gone_during_the_wait_fails_with_an_alert(chain, monkeypatch):
    me = chain.make({"status": "passed"}, after_=[str(chain.up)])
    seen = []

    def check(state):
        seen.append(1)
        if len(seen) > 1:
            raise RuntimeError("git rev-parse HEAD failed: not a git repository")
    monkeypatch.setattr(runner, "_check_pin", check)
    assert runner.run(me) == 4
    s = _state(me)
    assert s["status"] == "failed" and "pid" not in s and "not a git repository" in s["note"]
    assert chain.events and chain.events[0][0] == "alert"


def test_a_preflight_records_its_own_env_in_cmd_and_verdict(tmp_path, monkeypatch):
    rec = {"name": "s", "status": "pending"}
    state = {"tree": str(tmp_path), "qdir": str(tmp_path), "steps": [rec]}
    st = {"name": "s", "env": {"K": "step"}, "preflight": {"env": {"K": "pre"}}}
    monkeypatch.setattr(runner, "_step_args", lambda *a: (["--n"], None))
    monkeypatch.setattr(runner, "_gate", lambda *a: (None, []))
    monkeypatch.setattr(runner._steps, "argv", lambda *a: ["true"])
    monkeypatch.setattr(runner._steps, "expect", lambda *a: {})
    monkeypatch.setattr(runner._steps, "retries", lambda *a: 0)
    monkeypatch.setattr(runner._steps, "env", lambda st, state, outs=None, pfenv=None: {})
    monkeypatch.setattr(runner, "_spawn", lambda *a: 0)
    v = runner.run_step(tmp_path, st, rec, tmp_path, state, True, False)
    assert v["env"] == {"K": "pre"}
    assert (tmp_path / "cmd").read_text() == "K=pre\ntrue\n"
    v = runner.run_step(tmp_path, st, rec, tmp_path, state, False, False)
    assert v["env"] == {"K": "step"}
    assert (tmp_path / "cmd").read_text() == "K=step\ntrue\n"
