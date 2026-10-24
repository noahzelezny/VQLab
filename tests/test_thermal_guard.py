"""agents/thermal_guard.py: which processes it pauses, and that every pause
is resumed and recorded (fake sensor, clock and signals: nothing is sent)."""
import json
import signal

import pytest

from vqlab.agents import thermal_guard as G
from vqlab.core.box import thermal

PS = """\
  101 /venv/bin/python -m vqlab.cli fit distill train --run r
  102 /venv/bin/vqlab score kl --model m
  103 /venv/bin/vqlab lab doctor
  104 /venv/bin/vqlab lab thermal-guard
  105 /usr/bin/python3 other.py vqlab
  106 /venv/bin/python -m vqlab.cli kl-ladder --rung a
  107 /venv/bin/python -m pytest tests/test_x.py
"""


def test_gpu_targets_are_pipeline_gpu_commands_and_test_runners():
    assert G.gpu_targets(PS, own_pid=106) == [G.Target(101, "distill"),
                                              G.Target(102, "kl"),
                                              G.Target(107, "pytest")]
    assert G.Target(107, "pytest") not in G.gpu_targets(PS, 106, test_runners=False)


class Box:
    def __init__(self, temps):
        self.temps, self.now, self.sent = list(temps), 0.0, []

    def read(self):
        return self.temps.pop(0) if self.temps else 60.0

    def sleep(self, s):
        self.now += s

    def send(self, targets, sig):
        self.sent.append((sig, [t.pid for t in targets]))
        return targets


def _guard(box, tmp_path, dry_run=False):
    return G.Guard(thermal.Limits(poll_s=10), tmp_path / "p.jsonl",
                   lambda: [G.Target(7, "distill")], box.read, box.send, box.sleep,
                   lambda: box.now, dry_run)


def test_a_hot_check_stops_resumes_and_records(tmp_path):
    box = Box([85, 75, 68])
    rec = _guard(box, tmp_path).check()
    assert box.sent == [(signal.SIGSTOP, [7]), (signal.SIGCONT, [7])]
    assert rec["cooled"] and rec["seconds"] == 20 and rec["end_c"] == 68
    assert rec["processes"] == [{"pid": 7, "command": "distill"}]
    assert json.loads((tmp_path / "p.jsonl").read_text()) == rec


def test_cool_and_dry_run_checks_signal_nothing(tmp_path):
    box = Box([60, 90])
    assert _guard(box, tmp_path).check() is None
    assert _guard(box, tmp_path, dry_run=True).check() is None
    assert box.sent == [] and not (tmp_path / "p.jsonl").exists()


def test_a_guard_stopped_mid_pause_resumes_what_it_paused(tmp_path):
    box = Box([85, 85])

    def interrupted(_s):
        raise KeyboardInterrupt
    box.sleep = interrupted
    with pytest.raises(KeyboardInterrupt):
        _guard(box, tmp_path).check()
    assert box.sent == [(signal.SIGSTOP, [7]), (signal.SIGCONT, [7])]
