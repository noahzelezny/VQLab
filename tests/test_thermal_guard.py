"""agents/thermal_guard.py: which processes it pauses, and that everything
it stops is resumed, recorded, and recovered after a crash (fake sensor,
clock, ps rows and signals: nothing is ever sent to a real process)."""
import json
import signal

import pytest

from vqlab.agents import thermal_guard as G
from vqlab.core.box import thermal

ME, OTHER = 501, 502
PS = f"""\
  101 {ME} S /venv/bin/python -m vqlab.cli fit distill train --run r
  102 {ME} S /venv/bin/vqlab score kl --model m
  103 {ME} S /venv/bin/vqlab lab doctor
  104 {ME} S /venv/bin/vqlab lab thermal-guard
  105 {ME} S /usr/bin/python3 other.py /opt/bin/vqlab
  106 {ME} S /venv/bin/python -m vqlab.cli kl-ladder --rung a
  107 {ME} S /venv/bin/python -m pytest tests/test_x.py
  108 {ME} S ssh box vqlab score kl --model m
  109 {OTHER} S /venv/bin/vqlab score kl --model m
  110 {ME} T /venv/bin/vqlab score kl --model m
  111 {ME} S /venv/bin/vqlab bench speed-pair --a x
  112 {ME} S /venv/bin/vqlab ship serve --model m
"""


@pytest.fixture(autouse=True)
def _own_pause_log(tmp_path, monkeypatch):
    """Each test reads only the pauses it wrote."""
    monkeypatch.setenv("VQLAB_RECORDS", str(tmp_path / "records"))


def _pids(targets):
    return [t.pid for t in targets]


def test_candidates_are_this_users_running_pipeline_gpu_commands():
    procs = G.parse_ps(PS)
    assert _pids(G.candidates(procs, 106, ME, None)) == [101, 102, 111, 112]
    asked = []

    def ok(pids):
        asked.append(pids)
        return set(pids)
    assert _pids(G.candidates(procs, 106, ME, ok)) == [101, 102, 111, 112, 107]
    assert asked == [[107]]                       # one lookup for every runner
    assert 107 not in _pids(G.candidates(procs, 106, ME, lambda pids: set()))


def test_lsof_cwds_parse_per_process():
    assert G.parse_lsof_cwds("p10\nfcwd\nn/a/b\np11\nfcwd\nn/c\n") == {
        10: G.Path("/a/b"), 11: G.Path("/c")}


def test_only_the_executable_names_the_command():
    assert G.vqlab_command(["ssh", "box", "vqlab", "score", "kl"]) is None
    assert G.vqlab_command(["cat", "/x/vqlab"]) is None
    assert G.vqlab_command(["/v/bin/vqlab", "score", "kl"]) == "kl"
    assert G.vqlab_command(["python3", "-m", "vqlab.cli", "fit", "distill"]) == "distill"
    assert G.is_test_runner(["python", "-m", "pytest"]) and not G.is_test_runner(
        ["vim", "pytest"])


class Box:
    def __init__(self, temps, targets, tmp_path):
        self.temps, self.now, self.sent = list(temps), 0.0, []
        self.found = targets
        self.paused_path = tmp_path / "paused.json"
        self.on_disk_at_stop = None

    def read(self):
        return self.temps.pop(0) if self.temps else 60.0

    def sleep(self, s):
        self.now += s

    def kill(self, pid, sig):
        if sig == signal.SIGSTOP and self.on_disk_at_stop is None:
            self.on_disk_at_stop = json.loads(self.paused_path.read_text())
        if pid == 666:
            raise PermissionError
        self.sent.append((sig, pid))

    def guard(self, cmdline=lambda pid: "", dry_run=False):
        return G.Guard(thermal.Limits(poll_s=10), self.paused_path, lambda: self.found,
                       self.read, self.kill, cmdline, self.sleep, lambda: self.now,
                       dry_run)


T7 = G.Target(7, "distill", "vqlab fit distill train")


def test_a_hot_check_lists_then_stops_resumes_clears_and_records(tmp_path):
    box = Box([85, 75, 68], [T7, G.Target(666, "kl", "x")], tmp_path)
    rec = box.guard().check()
    assert box.on_disk_at_stop[0]["pid"] == 7         # written BEFORE the SIGSTOP
    assert box.sent == [(signal.SIGSTOP, 7), (signal.SIGCONT, 7)]   # 666: not allowed
    assert not box.paused_path.exists()
    assert rec["cooled"] and rec["seconds"] == 20 and rec["end_c"] == 68
    (line,) = thermal.pauses_path().read_text().splitlines()
    assert json.loads(line)["pids"] == [7]


def test_bench_and_serve_are_never_paused(tmp_path, caplog):
    bench, serve = G.Target(1, "speed-pair", "b"), G.Target(2, "serve", "s")
    box = Box([90], [bench, serve], tmp_path)
    with caplog.at_level("WARNING"):
        assert box.guard().check() is None
    assert box.sent == [] and caplog.text.count("running hot, not paused") == 2


def test_cool_and_dry_run_checks_signal_nothing(tmp_path):
    box = Box([60, 90], [T7], tmp_path)
    assert box.guard().check() is None
    assert box.guard(dry_run=True).check() is None
    assert box.sent == [] and not box.paused_path.exists()


def test_a_guard_stopped_mid_pause_resumes_what_it_paused(tmp_path):
    box = Box([85, 85], [T7], tmp_path)

    def interrupted(_s):
        raise KeyboardInterrupt
    box.sleep = interrupted
    with pytest.raises(KeyboardInterrupt):
        box.guard().check()
    assert box.sent == [(signal.SIGSTOP, 7), (signal.SIGCONT, 7)]


def test_a_stale_paused_file_is_resumed_on_start_when_the_pid_is_unchanged(tmp_path):
    box = Box([], [], tmp_path)
    reused = G.Target(8, "kl", "vqlab score kl")
    box.paused_path.write_text(json.dumps([T7._asdict(), reused._asdict()]))
    cmdlines = {7: T7.cmdline, 8: "some other program"}
    resumed = box.guard(cmdline=cmdlines.get).recover()
    assert resumed == [T7] and box.sent == [(signal.SIGCONT, 7)]
    assert not box.paused_path.exists()


def test_one_guard_per_machine(tmp_path):
    with G.single_guard(tmp_path / "lock"), pytest.raises(SystemExit, match="another"), \
            G.single_guard(tmp_path / "lock"):
        pass


def test_left_stopped_names_listed_stopped_pids_only_when_no_guard_runs(tmp_path):
    paused, lock = tmp_path / "paused.json", tmp_path / "lock"
    reused = G.Target(8, "kl", "vqlab score kl")
    paused.write_text(json.dumps([T7._asdict(), reused._asdict()]))
    cmdlines = {7: T7.cmdline, 8: "another program"}
    assert G.left_stopped(paused, lock, cmdlines.get, lambda pid: True) == [T7]
    assert G.left_stopped(paused, lock, cmdlines.get, lambda pid: False) == []
    with G.single_guard(lock):              # a running guard will resume them
        assert G.left_stopped(paused, lock, cmdlines.get, lambda pid: True) == []
