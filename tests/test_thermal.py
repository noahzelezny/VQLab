"""core/box/thermal.py: die-sensor selection, the limits from vqlab.config
and the in-process cool-down wait (the sensor and the clock are faked)."""
import pytest

from vqlab import config
from vqlab.core.box import thermal as T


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
    cfg.write_text("[thermal]\nhot_c = 85\ncool_c = 72\nunknown = 1\n")
    monkeypatch.setenv("VQLAB_CONFIG", str(cfg))
    config._file_table.cache_clear()
    assert T.Limits.from_config() == T.Limits(hot_c=85, cool_c=72)
    monkeypatch.setenv("VQLAB_CONFIG", str(tmp_path / "none.toml"))
    assert T.Limits.from_config() == T.Limits(80, 70, 600, 15)
    with pytest.raises(ValueError, match="cool_c"):
        T.Limits(hot_c=70, cool_c=70)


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
