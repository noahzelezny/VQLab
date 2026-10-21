"""ops/supervisor.py: a memory pause (exit 75) relaunches without spending
a retry, alerts, and shows paused while it waits."""
import argparse

from vqlab.ops import supervisor as S


def test_a_pause_is_not_a_retry(tmp_path, monkeypatch):
    rcs, statuses, rang = [75, 0], [], []

    def popen(*a, **k):
        rc = rcs.pop(0)
        return argparse.Namespace(pid=1, wait=lambda: rc)
    monkeypatch.setattr(S.subprocess, "Popen", popen)
    monkeypatch.setattr(S.memory, "wait_for_room",
                        lambda need, s, stopped: statuses.append(meta["status"]) or True)
    monkeypatch.setattr(S.alerts, "alert", lambda step, why: rang.append(why))
    meta = {"cmd": "fit", "retries": 0}
    st = {"rc": 1, "attempts": 0}
    S._attempts(tmp_path, meta, ["true"], st)
    assert st == {"rc": 0, "attempts": 1} and meta["pauses"] == 1
    assert statuses == ["paused"] and rang == ["paused for memory (pause 1)"]
