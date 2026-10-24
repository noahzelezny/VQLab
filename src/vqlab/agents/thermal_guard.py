"""`vqlab lab thermal-guard`: pause this machine's GPU jobs by signal while
the die is hot.

For processes that do not run the step watchdog's in-process pause
(core/box/memory.step_watchdog): every `poll_s` it reads the die
(core/box/thermal.die_temp); at `hot_c` or above it SIGSTOPs every running
`vqlab <cmd>` whose command may touch the GPU (commands.COMMANDS `gpu`),
every pytest run (GPU tests; `--no-test-runners` leaves them) and any
`--pid`, waits until `cool_c` or `max_pause_s`
(thermal.wait_until_cool) and SIGCONTs them. A stopped process keeps its
model loaded and resumes where it was. Limits are the `[thermal]` table of
vqlab.config. Every pause is logged and appended to
<records>/thermal-pauses.jsonl. A guard told to stop (SIGTERM, Ctrl-C)
resumes what it paused before it exits.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from types import FrameType
from typing import NamedTuple

from vqlab import config
from vqlab.commands import COMMANDS, resolve
from vqlab.core.box import thermal

PAUSES_FILE = "thermal-pauses.jsonl"
_log = logging.getLogger("vqlab.thermal-guard")


class Target(NamedTuple):
    """A process the guard pauses, and the vqlab command it runs."""
    pid: int
    command: str


def vqlab_command(argv: list[str]) -> str | None:
    """The flat vqlab command an argv runs (`vqlab fit distill ...`,
    `python -m vqlab.cli score kl ...`), or None."""
    for i, word in enumerate(argv):
        if word == "vqlab.cli" or Path(word).name == "vqlab":
            return resolve(argv[i + 1:])[0]
    return None


def is_test_runner(argv: list[str]) -> bool:
    """Whether an argv runs pytest (`pytest ...`, `python -m pytest ...`)."""
    return any(Path(w).name in ("pytest", "py.test") for w in argv)


def gpu_targets(ps_text: str, own_pid: int, test_runners: bool = True) -> list[Target]:
    """`ps -axo pid=,command=` output -> the vqlab processes whose command
    may take the GPU: a pipeline stage's (`lab` commands, this guard among
    them, are the lab around it), and with `test_runners` every pytest run;
    never this process."""
    out = []
    for line in ps_text.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if not pid.isdigit() or int(pid) == own_pid:
            continue
        try:
            argv = shlex.split(cmd)
        except ValueError:
            argv = cmd.split()
        name = vqlab_command(argv)
        if name and COMMANDS[name].stage != "lab" and COMMANDS[name].gpu:
            out.append(Target(int(pid), name))
        elif test_runners and is_test_runner(argv):
            out.append(Target(int(pid), "pytest"))
    return out


def list_targets(extra: Iterable[int] = (), test_runners: bool = True) -> list[Target]:
    """This machine's running GPU vqlab processes (and pytest runs, with
    `test_runners`), plus the `extra` pids."""
    ps = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True,
                        check=True, timeout=10).stdout
    found = gpu_targets(ps, os.getpid(), test_runners)
    seen = {t.pid for t in found}
    return found + [Target(p, "--pid") for p in extra if p not in seen]


def signal_all(targets: list[Target], sig: signal.Signals) -> list[Target]:
    """Send `sig` to each target -> the ones that received it (a process
    that exited in between is skipped)."""
    sent = []
    for t in targets:
        try:
            os.kill(t.pid, sig)
            sent.append(t)
        except ProcessLookupError:
            pass
    return sent


def append_record(path: Path, rec: dict) -> None:
    """One pause as a JSON line in `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


Sender = Callable[[list[Target], signal.Signals], list[Target]]


class Guard:
    """One machine's guard: `check()` is one poll; `run()` polls forever."""

    def __init__(self, limits: thermal.Limits, record_path: Path,
                 targets: Callable[[], list[Target]],
                 read: Callable[[], float | None] = thermal.die_temp,
                 send: Sender = signal_all,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 dry_run: bool = False) -> None:
        self.limits, self.record_path, self.targets = limits, record_path, targets
        self.read, self.send, self.sleep, self.clock = read, send, sleep, clock
        self.dry_run = dry_run
        self.paused: list[Target] = []

    def check(self) -> dict | None:
        """Read the die once; when hot, pause the targets until cool and
        resume them -> the pause's record, or None."""
        t = self.read()
        if t is None or t < self.limits.hot_c:
            return None
        found = self.targets()
        if not found:
            return None
        if self.dry_run:
            _log.warning("%.1f C >= %g C: would pause %s", t, self.limits.hot_c,
                         ", ".join(f"{x.command} (pid {x.pid})" for x in found))
            return None
        self.paused = self.send(found, signal.SIGSTOP)
        _log.warning("%.1f C >= %g C: paused %s", t, self.limits.hot_c,
                     ", ".join(f"{x.command} (pid {x.pid})" for x in self.paused))
        try:
            p = thermal.wait_until_cool(t, self.limits, self.read, self.sleep,
                                        self.clock, "thermal-guard")
        finally:
            resumed = self.resume()
        _log.warning("%s C after %.0f s: resumed %d process(es)%s",
                     p.end_c if p.end_c is not None else "?", p.seconds, len(resumed),
                     "" if p.cooled else " (max pause reached, still hot)")
        rec = {**p.record(), "host": config.short_host(),
               "processes": [x._asdict() for x in resumed]}
        append_record(self.record_path, rec)
        return rec

    def resume(self) -> list[Target]:
        """SIGCONT whatever this guard has paused."""
        resumed = self.send(self.paused, signal.SIGCONT) if self.paused else []
        self.paused = []
        return resumed

    def run(self) -> None:
        """Poll every `poll_s` until stopped; SIGTERM stops it like Ctrl-C,
        and either resumes what is paused first (check's finally)."""
        def stop(_sig: int, _frame: FrameType | None) -> None:
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        _log.warning("thermal-guard: pause at %g C, resume at %g C or after %g s; "
                     "pauses -> %s", self.limits.hot_c, self.limits.cool_c,
                     self.limits.max_pause_s, config.portable(self.record_path))
        try:
            while True:
                self.check()
                self.sleep(self.limits.poll_s)
        except KeyboardInterrupt:
            self.resume()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vqlab lab thermal-guard",
                                 description=" ".join(__doc__.split("\n\n")[0].split()))
    ap.add_argument("--pid", type=int, action="append", default=[],
                    help="also pause this process (repeatable)")
    ap.add_argument("--no-test-runners", dest="test_runners", action="store_false",
                    help="leave pytest runs alone (by default they are paused too)")
    ap.add_argument("--once", action="store_true",
                    help="one check (pausing if hot), then exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="say what would be paused; signal nothing")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
    t = thermal.die_temp()
    if t is None:
        print("REFUSED: this machine exposes no die temperature sensor",
              file=sys.stderr)
        return 2
    guard = Guard(thermal.Limits.from_config(), config.records() / PAUSES_FILE,
                  lambda: list_targets(a.pid, a.test_runners), dry_run=a.dry_run)
    if a.once:
        print(f"die {t:.1f} C (pause at {guard.limits.hot_c:g} C)")
        guard.check()
        return 0
    guard.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
