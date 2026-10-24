"""core/box/thermal.py: die-sensor selection, the limits from vqlab.config
and the in-process cool-down wait (the sensor and the clock are faked)."""
import json
import os

import pytest

from vqlab import config
from vqlab.core.box import thermal as T


@pytest.fixture(autouse=True)
def _own_pause_log(tmp_path, monkeypatch):
    """Each test reads only the pauses it wrote."""
    monkeypatch.setenv("VQLAB_RECORDS", str(tmp_path / "records"))


class FakeBox:
    """A sensor reading from a list and a clock that only sleep advances."""

    def __init__(self, temps):
        self.temps, self.now, self.slept = list(temps), 0.0, []

    def read(self):
        return self.temps.pop(0) if self.temps else None

    def sleep(self, s):
        self.slept.append(s)
        self.now += s

    def clock(self):
        return self.now


def test_hottest_die_prefers_die_sensors_and_drops_bogus_readings():
    temps = {"PMU tdie1": 61.0, "PMU tdie4": 66.04, "NAND CH0 temp": 90.0,
             "gas gauge": 500.0}
    assert T.hottest_die(temps) == 66.0
    assert T.hottest_die({"NAND": 41.0, "x": -1.0}) == 41.0
    assert T.hottest_die({}) is None


def test_limits_come_from_the_thermal_table(tmp_path, monkeypatch):
    cfg = tmp_path / "c.toml"
    cfg.write_text("[thermal]\nhot_c = 85\ncool_c = 72\n")
    monkeypatch.setenv("VQLAB_CONFIG", str(cfg))
    config._file_table.cache_clear()
    assert T.Limits.from_config() == T.Limits(hot_c=85, cool_c=72)
    monkeypatch.setenv("VQLAB_CONFIG", str(tmp_path / "none.toml"))
    assert T.Limits.from_config() == T.Limits(80, 70, 600, 15)
    with pytest.raises(T.BadLimits, match="cool_c"):
        T.Limits(hot_c=70, cool_c=70)


@pytest.mark.parametrize("table, why", [("hot = 85", "unknown keys"),
                                        ('hot_c = "hot"', "must be numbers"),
                                        ("poll_s = 0", "positive")])
def test_a_bad_thermal_table_is_refused_at_the_preflight(tmp_path, monkeypatch, table,
                                                          why):
    from vqlab.core.box import memory
    cfg = tmp_path / "c.toml"
    cfg.write_text(f"[thermal]\n{table}\n")
    monkeypatch.setenv("VQLAB_CONFIG", str(cfg))
    config._file_table.cache_clear()
    with pytest.raises(SystemExit, match=f"REFUSED: .*{why}"), memory.exit_codes():
        memory.guard(1, "x", True, lambda _m: None)


def test_pauses_go_to_the_pause_log_and_sum_by_pid_since_a_time():
    box = FakeBox([81, 65])
    T.ThermalWatch("x", T.Limits(poll_s=5), None, box.read, box.sleep, box.clock,
                   lambda _m: None)()
    (line,) = T.pauses_path().read_text().splitlines()
    assert json.loads(line)["pids"] == [os.getpid()]
    assert T.paused_seconds(os.getpid(), 0) == 5.0
    assert T.paused_seconds(os.getpid(), 4e9) == 0.0 and T.paused_seconds(1, 0) == 0.0


def test_wait_until_cool_stops_at_cool_or_at_the_max_pause():
    box = FakeBox([78, 69])
    p = T.wait_until_cool(82, T.Limits(poll_s=10), box.read, box.sleep, box.clock)
    assert (p.cooled, p.end_c, p.seconds, box.slept) == (True, 69, 20, [10, 10])
    hot = FakeBox([85] * 100)
    p = T.wait_until_cool(85, T.Limits(max_pause_s=30, poll_s=10), hot.read, hot.sleep,
                          hot.clock)
    assert (p.cooled, p.seconds) == (False, 30)


def test_watch_pauses_when_hot_logs_and_records_and_rate_limits():
    box = FakeBox([81, 65])
    rec, logged = {"estimate_gib": 1.0}, []
    w = T.ThermalWatch("training", T.Limits(poll_s=5), rec, box.read, box.sleep,
                       box.clock, logged.append)
    assert w().cooled
    (pause,) = rec["thermal_pauses"]
    assert pause == {"what": "training", "start": pause["start"], "seconds": 5.0,
                     "start_epoch": pause["start_epoch"],
                     "start_c": 81, "end_c": 65, "cooled": True}
    assert "pausing" in logged[0] and "resumed" in logged[1]
    assert w() is None and box.temps == []        # within poll_s: no read at all


def test_watch_does_nothing_when_cool_or_unsupported():
    for temps in ([60], []):
        box = FakeBox(temps)
        rec = {}
        watch = T.ThermalWatch("x", T.Limits(), rec, box.read, box.sleep, box.clock)
        assert watch() is None
        assert rec == {"thermal_pauses": []} and box.slept == []


def test_the_step_watchdog_runs_the_thermal_pause_even_under_force_memory(monkeypatch):
    from vqlab.core.box import memory
    temps = iter([90, 60])
    monkeypatch.setattr(T, "die_temp", lambda: next(temps))
    monkeypatch.setattr(T.time, "sleep", lambda s: None)
    monkeypatch.setattr(memory, "pressure", lambda: "critical")
    rec, logged = {}, []
    memory.step_watchdog("scoring", True, rec, logged.append)()
    assert [p["end_c"] for p in rec["thermal_pauses"]] == [60]
    assert logged[0].startswith("THERMAL: die 90.0 C")


def test_a_pause_in_progress_is_visible_before_it_is_logged(monkeypatch):
    monkeypatch.setattr(T, "_process_stopped", lambda pid: pid == 99)
    held_during = []

    def read():
        if not held_during:
            held_during.append(None)
            return 81.0                                # hot: the watch pauses
        held_during.append(T.held_now(os.getpid()))    # read inside the pause
        return 65.0
    box = FakeBox([])
    T.ThermalWatch("x", T.Limits(poll_s=5), None, read, box.sleep, box.clock,
                   lambda _m: None)()
    assert held_during[1:] == [True] and not T.held_now(os.getpid())
    T.guard_paused_path().parent.mkdir(parents=True, exist_ok=True)
    T.guard_paused_path().write_text(json.dumps([{"pid": 7, "command": "kl",
                                                  "cmdline": "c"}]))
    assert T.held_now(7) and T.held_now(99) and not T.held_now(8)
