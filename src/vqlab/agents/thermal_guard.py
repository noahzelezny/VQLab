"""`vqlab lab thermal-guard`: pause this machine's GPU jobs by signal while
the die is hot.

For processes that do not run the step watchdog's in-process pause
(core/box/memory.step_watchdog): every `poll_s` it reads the die
(core/box/thermal.die_temp); at `hot_c` or above it SIGSTOPs this user's
running `vqlab <cmd>` processes whose command may touch the GPU
(commands.COMMANDS `gpu`), the pytest runs started in this checkout
(`--no-test-runners` leaves them) and any `--pid`, waits until `cool_c` or
`max_pause_s` (thermal.wait_until_cool) and SIGCONTs them. A stopped
process keeps its model loaded and resumes where it was. Limits are the
`[thermal]` table of vqlab.config.

Never paused: `bench` commands (a timing taken across a pause is wrong)
and `ship serve` (clients time out); those are logged as running hot.
A process already stopped by someone else is left alone, and only what
this guard stopped is ever resumed.

Nothing is left stopped. The pids are written to
<records>/thermal-guard.paused.json BEFORE the SIGSTOP and removed after the
SIGCONT; every start (`--once` too) resumes the ones listed there whose
command line is unchanged (a guard killed mid-pause). SIGTERM, SIGHUP and
Ctrl-C resume before exiting. One guard per machine (a lock file beside
it). By hand: `kill -CONT <pid>...`, the pids the pause log line names.
Every pause is logged and appended to <records>/thermal-pauses.jsonl
(thermal.log_pause), which the queue runner reads to leave the pause out of
a step's timeout.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import fcntl
import json
import logging
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from types import FrameType
from typing import NamedTuple

from vqlab import config
from vqlab.commands import COMMANDS, resolve
from vqlab.core.box import gpu_lease, thermal

LOCK_FILE = "thermal-guard.lock"
NEVER_PAUSED_STAGES = frozenset({"bench"})  # a timing across a pause is wrong
NEVER_PAUSED = frozenset({"serve"})         # clients of a server time out
_log = logging.getLogger("vqlab.thermal-guard")


class Target(NamedTuple):
    """A process the guard may pause, the command it runs, its command line."""
    pid: int
    command: str
    cmdline: str


class Proc(NamedTuple):
    """One `ps -axo pid=,uid=,stat=,command=` row."""
    pid: int
    uid: int
    stopped: bool          # stat T: someone already stopped it
    cmdline: str


def parse_ps(text: str) -> list[Proc]:
    """`ps -axo pid=,uid=,stat=,command=` output -> its rows."""
    out = []
    for line in text.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[0].isdigit() and parts[1].isdigit():
            out.append(Proc(int(parts[0]), int(parts[1]), parts[2].startswith("T"),
                            parts[3]))
    return out


def _module_after_m(argv: list[str]) -> str | None:
    """The module a `python ... -m MODULE` argv runs, or None."""
    if not Path(argv[0]).name.startswith("python") or "-m" not in argv[:-1]:
        return None
    return argv[argv.index("-m") + 1]


def vqlab_command(argv: list[str]) -> str | None:
    """The flat vqlab command an argv's EXECUTABLE runs (`vqlab fit distill`,
    `python -m vqlab.cli score kl`), or None: a path or word `vqlab` later
    in the argv (`ssh box vqlab ...`, `cat .../vqlab`) is not one."""
    if not argv:
        return None
    if Path(argv[0]).name == "vqlab":
        return resolve(argv[1:])[0]
    if _module_after_m(argv) == "vqlab.cli":
        return resolve(argv[argv.index("-m") + 2:])[0]
    return None


def is_test_runner(argv: list[str]) -> bool:
    """Whether an argv's executable is pytest (`pytest`, `python -m pytest`)."""
    return bool(argv) and (Path(argv[0]).name in ("pytest", "py.test")
                           or _module_after_m(argv) == "pytest")


def parse_lsof_cwds(text: str) -> dict[int, Path]:
    """`lsof -Fpn` output -> each process's working directory."""
    out, pid = {}, None
    for ln in text.splitlines():
        if ln.startswith("p") and ln[1:].isdigit():
            pid = int(ln[1:])
        elif ln.startswith("n") and pid is not None:
            out[pid] = Path(ln[1:])
    return out


def process_cwds(pids: list[int]) -> dict[int, Path]:
    """The working directories of `pids`, in ONE lsof call ({} if it fails)."""
    if not pids:
        return {}
    try:
        out = subprocess.run(["lsof", "-a", "-p", ",".join(map(str, pids)), "-d", "cwd",
                              "-Fpn"], capture_output=True, text=True, check=False,
                             timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return parse_lsof_cwds(out)


def in_checkout(pids: list[int]) -> set[int]:
    """Those of `pids` running inside this checkout (none for a wheel)."""
    root = config.checkout_dir()
    if root is None:
        return set()
    root = root.resolve()
    return {pid for pid, cwd in process_cwds(pids).items()
            if cwd == root or root in cwd.parents}


def candidates(procs: list[Proc], own_pid: int, uid: int,
               test_runners_ok: Callable[[list[int]], set[int]] | None) -> list[Target]:
    """This user's running vqlab GPU commands of a pipeline stage (`lab`
    commands, this guard among them, are the lab around it), and with
    `test_runners_ok` the pytest runs it accepts (one call for all of
    them); never this process, never one already stopped."""
    out, runners = [], []
    for p in procs:
        if p.pid == own_pid or p.uid != uid or p.stopped:
            continue
        try:
            argv = shlex.split(p.cmdline)
        except ValueError:
            argv = p.cmdline.split()
        name = vqlab_command(argv)
        if name and COMMANDS[name].stage != "lab" and COMMANDS[name].gpu:
            out.append(Target(p.pid, name, p.cmdline))
        elif test_runners_ok and is_test_runner(argv):
            runners.append(Target(p.pid, "pytest", p.cmdline))
    ok = test_runners_ok([t.pid for t in runners]) if runners and test_runners_ok else set()
    return out + [t for t in runners if t.pid in ok]


def never_paused(t: Target) -> bool:
    """A bench timing or a server: running hot is logged, not paused."""
    c = COMMANDS.get(t.command)
    return bool(c) and (c.stage in NEVER_PAUSED_STAGES or c.name in NEVER_PAUSED)


def list_targets(extra: Iterable[int] = (), test_runners: bool = True) -> list[Target]:
    """This machine's candidates (ps), plus the `extra` pids."""
    ps = subprocess.run(["ps", "-axo", "pid=,uid=,stat=,command="], capture_output=True,
                        text=True, check=True, timeout=10).stdout
    procs = parse_ps(ps)
    found = candidates(procs, os.getpid(), os.getuid(),
                       in_checkout if test_runners else None)
    seen, rows = {t.pid for t in found}, {p.pid: p for p in procs}
    return found + [Target(pid, "--pid", rows[pid].cmdline) for pid in extra
                    if pid not in seen and pid in rows and not rows[pid].stopped]


def recovery_hint(pids: Iterable[int]) -> str:
    """The command that resumes `pids` by hand."""
    return "kill -CONT " + " ".join(str(p) for p in pids)


def read_listed(paused_path: Path) -> list[Target]:
    """The processes a guard listed as stopped ([] when none or unreadable)."""
    try:
        return [Target(**t) for t in json.loads(paused_path.read_text())]
    except (OSError, ValueError, TypeError):
        return []


def still_ours(listed: list[Target],
               cmdline: Callable[[int], str | None] = gpu_lease.pid_cmdline
               ) -> list[Target]:
    """Those of `listed` whose pid still runs the same command line (a
    reused pid is not ours to resume)."""
    return [t for t in listed if cmdline(t.pid) == t.cmdline]


def guard_running(lock: Path) -> bool:
    """Whether a thermal-guard holds this machine's lock now."""
    if not lock.exists():
        return False
    fd = os.open(lock, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError as e:
        if e.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
            return True
        raise
    finally:
        os.close(fd)


def left_stopped(paused_path: Path, lock: Path,
                 cmdline: Callable[[int], str | None] = gpu_lease.pid_cmdline,
                 stopped: Callable[[int], bool] = thermal.process_stopped
                 ) -> list[Target]:
    """Processes a guard listed and left stopped with no guard running to
    resume them (lab doctor's warning; the next guard start resumes them)."""
    if guard_running(lock):
        return []
    return [t for t in still_ours(read_listed(paused_path), cmdline) if stopped(t.pid)]


def lock_path() -> Path:
    """This machine's guard lock."""
    return config.records() / LOCK_FILE


@contextlib.contextmanager
def single_guard(lock: Path) -> Iterator[None]:
    """Hold this machine's guard lock, or SystemExit with a REFUSED line."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            if e.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                raise SystemExit("REFUSED: another thermal-guard runs on this "
                                 "machine") from e
            raise
        yield
    finally:
        os.close(fd)


Kill = Callable[[int, signal.Signals], None]


class Guard:
    """One machine's guard: `recover()` at start, `check()` per poll,
    `run()` polls until stopped."""

    def __init__(self, limits: thermal.Limits, paused_path: Path,
                 targets: Callable[[], list[Target]],
                 read: Callable[[], float | None] = thermal.die_temp,
                 kill: Kill = os.kill,
                 cmdline: Callable[[int], str | None] = gpu_lease.pid_cmdline,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 dry_run: bool = False) -> None:
        self.limits, self.paused_path, self.targets = limits, paused_path, targets
        self.read, self.kill, self.cmdline = read, kill, cmdline
        self.sleep, self.clock, self.dry_run = sleep, clock, dry_run
        self.paused: list[Target] = []

    def _send(self, t: Target, sig: signal.Signals) -> bool:
        """`sig` to `t` -> whether it was delivered (gone or not ours: no)."""
        try:
            self.kill(t.pid, sig)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            _log.warning("not allowed to signal %s (pid %d): skipped", t.command, t.pid)
            return False

    def _write_paused(self, targets: list[Target]) -> None:
        self.paused_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.paused_path.with_suffix(".tmp")
        tmp.write_text(json.dumps([t._asdict() for t in targets]))
        tmp.replace(self.paused_path)

    def stop(self, targets: list[Target]) -> None:
        """SIGSTOP `targets`, listing them on disk FIRST, and each in
        self.paused the moment it is sent."""
        self._write_paused([*self.paused, *targets])
        for t in targets:
            if self._send(t, signal.SIGSTOP):
                self.paused.append(t)
        self._write_paused(self.paused)

    def resume(self) -> list[Target]:
        """SIGCONT whatever this guard stopped, then clear the list on disk."""
        resumed = [t for t in self.paused if self._send(t, signal.SIGCONT)]
        self.paused = []
        self.paused_path.unlink(missing_ok=True)
        return resumed

    def recover(self) -> list[Target]:
        """Resume what a guard that died mid-pause left listed, when the
        pid still runs the same command line (a reused pid is not ours)."""
        self.paused = still_ours(read_listed(self.paused_path), self.cmdline)
        if self.paused:
            _log.info("resuming what a stopped guard left paused: %s",
                      ", ".join(f"{t.command} (pid {t.pid})" for t in self.paused))
        return self.resume()

    def check(self) -> dict | None:
        """Read the die once; when hot, pause the targets until cool and
        resume them -> the pause's record, or None."""
        t = self.read()
        if t is None or t < self.limits.hot_c:
            return None
        found = self.targets()
        kept = [x for x in found if never_paused(x)]
        for x in kept:
            _log.warning("%.1f C: %s (pid %d) is running hot, not paused", t, x.command,
                         x.pid)
        found = [x for x in found if not never_paused(x)]
        if not found:
            return None
        _log.warning("die %.1f C >= %g C", t, self.limits.hot_c)
        names = ", ".join(f"{x.command} (pid {x.pid})" for x in found)
        if self.dry_run:
            _log.info("would pause %s", names)
            return None
        self.stop(found)
        _log.info("paused %s; to resume by hand: %s", names,
                  recovery_hint(x.pid for x in self.paused))
        try:
            p = thermal.wait_until_cool(t, self.limits, self.read, self.sleep,
                                        self.clock, "thermal-guard")
        finally:
            held = [x.pid for x in self.paused]
            resumed = self.resume()
        _log.info("%s C after %.0f s: resumed %d process(es)%s",
                  p.end_c if p.end_c is not None else "?", p.seconds, len(resumed),
                  "" if p.cooled else " (max pause reached, still hot)")
        rec = {**p.record(), "processes": [x._asdict() for x in resumed]}
        thermal.log_pause(rec, held)
        return rec

    def run(self) -> None:
        """Poll every `poll_s` until stopped; SIGTERM and SIGHUP stop it like
        Ctrl-C, and each resumes what is paused first (check's finally)."""
        def stop(_sig: int, _frame: FrameType | None) -> None:
            raise KeyboardInterrupt
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, stop)
        _log.info("thermal-guard: pause at %g C, resume at %g C or after %g s; "
                  "pauses -> %s", self.limits.hot_c, self.limits.cool_c,
                  self.limits.max_pause_s, config.portable(thermal.pauses_path()))
        try:
            while True:
                self.check()
                self.sleep(self.limits.poll_s)
        except KeyboardInterrupt:
            self.resume()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="vqlab lab thermal-guard",
        description=" ".join(__doc__.split("\n\n")[0].split()),
        epilog="If a guard is killed with -9 mid-pause, the next start resumes "
               "what it stopped; by hand, `kill -CONT <pid>...` with the pids "
               "its 'paused' log line names.")
    ap.add_argument("--pid", type=int, action="append", default=[],
                    help="also pause this process (repeatable)")
    ap.add_argument("--no-test-runners", dest="test_runners", action="store_false",
                    help="leave this checkout's pytest runs alone (paused by default)")
    ap.add_argument("--once", action="store_true",
                    help="one check (pausing if hot), then exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="say what would be paused; signal nothing")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
    try:
        limits = thermal.Limits.from_config()
    except thermal.BadLimits as e:
        raise SystemExit(f"REFUSED: {e}") from e
    with single_guard(lock_path()):
        guard = Guard(limits, thermal.guard_paused_path(),
                      lambda: list_targets(a.pid, a.test_runners), dry_run=a.dry_run)
        guard.recover()
        t = thermal.die_temp()
        if t is None:
            print("REFUSED: this machine exposes no die temperature sensor",
                  file=sys.stderr)
            return 2
        if a.once:
            print(f"die {t:.1f} C (pause at {limits.hot_c:g} C)")
            guard.check()
            return 0
        guard.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
