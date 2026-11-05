"""This machine's memory: how much is available, who holds it, whether the
system is under pressure, and the MLX allocation limit a job runs under.

WHY. On 2026-10-21 the 96 GB box ran out of memory three times in one
night: a job sized for an idle machine started next to others, swapped,
and took the box down with it. Every long job now (1) refuses to load what
does not fit the memory AVAILABLE now, (2) checks pressure as it runs and
pauses itself with a checkpoint (exit 75, `PAUSED_EXIT`) instead of
swapping, and (3) runs under an MLX limit set from what was available at
its start. A pause names the processes holding the memory.

It sits in core (box) so every stage can call it: fit's trainers (`guard`,
`step_watchdog`), score's KL scorers (score kl, stream_score per cell), plan's
preflight-ram, the queue runner and ops' supervisor. plan/preflight_ram.py
keeps the artifact-size check on top of it.
"""
from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

from vqlab.core.box import thermal
from vqlab.util.fs import GIB

PAUSED_EXIT = os.EX_TEMPFAIL      # 75: "try again later": paused for memory, not failed
# the watchdog's trip point when the OS reports no pressure level: the
# fraction of physical RAM still available (5% of a 96 GB box is ~4.8 GB,
# the margin at which swap took over on 2026-10-21)
CRITICAL_AVAILABLE_FRACTION = 0.05
HEADROOM_BYTES = 4 * GIB          # left free beyond a job's estimate
# MLX keeps freed buffers for reuse, outside the active peak a job measures
# (get_peak_memory counts active bytes only) and, by default, up to the
# memory limit itself; uncapped, a long job's cache grows until macOS pages
# (F217, 2026-10-30: a 35B LoRA run measuring an 83.4 GB peak swapped 19 GB
# out in 48 steps on a 128 GB box). `cap_cache` holds it at this.
CACHE_LIMIT_BYTES = 8 * GIB
MAX_PAUSES = 24                   # memory pauses one job may take before it counts as failed
PAUSE_SLEEP_S = 300               # between memory checks while a job is paused
_PRESSURE = {1: "normal", 2: "warn", 4: "critical"}   # kern.memorystatus_vm_pressure_level


class Holder(NamedTuple):
    """A process and its resident memory."""
    pid: int
    rss_bytes: int
    name: str

    def __str__(self) -> str:
        return f"{self.name} (pid {self.pid}) {self.rss_bytes / GIB:.1f} GiB"


class TooLargeForMachine(ValueError):
    """A job larger than this machine's RAM outright: it can never run here
    (a refusal, unlike MemoryPressure's pause)."""


class MemoryPressure(Exception):
    """The machine cannot hold this job now; it paused (or refused to start)
    and should be rerun later. Carries the processes holding the memory."""

    def __init__(self, message: str, holders: list[Holder] | None = None) -> None:
        self.holders = holders if holders is not None else top_holders()
        super().__init__(message)

    def report(self) -> str:
        """The PAUSED-MEMORY text a job prints before exiting PAUSED_EXIT."""
        names = "\n".join(f"  {h}" for h in self.holders)
        return f"PAUSED-MEMORY: {self}\nholding the most memory:\n{names}"


def ram_bytes() -> int:
    """This machine's physical RAM."""
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def parse_vm_stat(text: str) -> int:
    """macOS `vm_stat` output -> bytes available: free + purgeable pages,
    plus the larger of (inactive + speculative) and the file-backed pages.

    WHY the file-backed term. macOS keeps freed file data as page cache and
    drops it on demand, much of it on the ACTIVE list, so free + inactive
    alone undercounts: on 2026-10-22 a 69.8 GiB job paused at "72.6 GiB
    available" while memory_pressure reported 92% free on a 96 GiB box.
    vm_stat does not say how file-backed pages split between the active and
    inactive lists, so the two terms overlap; the larger one is a lower
    bound on their union and never double counts. The kernel's pressure
    level (`pressure`) stays the safety net while a job runs."""
    page = int(re.search(r"page size of (\d+) bytes", text).group(1))
    pages = {k: int(v) for k, v in re.findall(r"^([^:\"]+):\s+(\d+)\.", text, re.MULTILINE)}
    listed = pages.get("Pages inactive", 0) + pages.get("Pages speculative", 0)
    reclaimable = max(listed, pages.get("File-backed pages", 0))
    return page * (pages.get("Pages free", 0) + pages.get("Pages purgeable", 0) + reclaimable)


def parse_meminfo(text: str) -> int:
    """Linux /proc/meminfo -> MemAvailable in bytes."""
    return int(re.search(r"^MemAvailable:\s+(\d+) kB", text, re.MULTILINE).group(1)) * 1024


def available_bytes() -> int:
    """Memory a new allocation can take without swapping, now."""
    if sys.platform == "darwin":
        return parse_vm_stat(subprocess.run(["vm_stat"], capture_output=True, text=True,
                                            check=True).stdout)
    return parse_meminfo(Path("/proc/meminfo").read_text())


def top_holders(n: int = 5) -> list[Holder]:
    """The `n` processes with the most resident memory (ps; [] if it fails)."""
    try:
        out = subprocess.run(["ps", "-axo", "pid=,rss=,comm="], capture_output=True,
                             text=True, check=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for ln in out.splitlines():
        parts = ln.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            rows.append(Holder(int(parts[0]), int(parts[1]) * 1024, Path(parts[2]).name))
    return sorted(rows, key=lambda h: -h.rss_bytes)[:n]


def pressure() -> str:
    """"normal", "warn" or "critical": the kernel's own level where it has
    one (macOS kern.memorystatus_vm_pressure_level), else from the
    available fraction against CRITICAL_AVAILABLE_FRACTION."""
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                                 capture_output=True, text=True, check=True, timeout=10)
            return _PRESSURE.get(int(out.stdout.strip()), "warn")
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    frac = available_bytes() / ram_bytes()
    if frac < CRITICAL_AVAILABLE_FRACTION:
        return "critical"
    return "warn" if frac < 2 * CRITICAL_AVAILABLE_FRACTION else "normal"


def check_bytes(need: int, headroom: int = HEADROOM_BYTES) -> tuple[bool, int]:
    """(whether `need` bytes plus `headroom` fit in what is available now,
    the bytes available)."""
    avail = available_bytes()
    return need + headroom <= avail, avail


def require_bytes(need: int, what: str, headroom: int = HEADROOM_BYTES) -> None:
    """Refuse a job before it loads: TooLargeForMachine (a ValueError) when `need` exceeds this
    machine's RAM or the GPU's working set outright (it can never run here),
    MemoryPressure when it exceeds only what is available now (it can, later)."""
    shrink = "run it on a larger machine or shrink it (fewer tokens per step, --stream)"
    if need + headroom > ram_bytes():
        raise TooLargeForMachine(f"{what} needs ~{need / GIB:.1f} GiB and this machine has "
                                 f"{ram_bytes() / GIB:.0f} GiB of RAM; {shrink}")
    if need > (ws := gpu_working_set_bytes()):
        raise TooLargeForMachine(f"{what} needs ~{need / GIB:.1f} GiB and this GPU keeps at "
                                 f"most {ws / GIB:.1f} GiB resident; {shrink}")
    ok, avail = check_bytes(need, headroom)
    if not ok:
        raise MemoryPressure(f"{what} needs ~{need / GIB:.1f} GiB (+{headroom / GIB:.0f} "
                             f"GiB headroom) and {avail / GIB:.1f} GiB is available now; "
                             f"rerun when memory frees (a queue retries on its own)")


def watchdog(what: str) -> None:
    """Raise MemoryPressure when the machine is at critical pressure (the
    caller checkpoints first, or has just checkpointed)."""
    if pressure() == "critical":
        raise MemoryPressure(f"memory pressure is critical during {what} "
                             f"({available_bytes() / GIB:.1f} GiB available)")


def guard(need: int, what: str, force: bool, log: Callable[[str], None]) -> dict:
    """A job's memory preflight: refuse `what` before it loads when `need`
    bytes do not fit (require_bytes: TooLargeForMachine, or MemoryPressure
    when they would fit an idle machine), then cap MLX at what is available
    (apply_limit), never above what the GPU may keep resident
    (gpu_working_set_bytes), as a last stop for an estimate that missed. The swap
    protection is the pressure watchdog (step_watchdog) a job checks between
    steps; the limit only bounds MLX's own allocations. `force` (a job's
    --force-memory) skips both, logged; MLX's buffer cache is capped either
    way (cap_cache: it holds no part of the job's estimate). The [thermal]
    limits the step
    watchdog will use are read here too, so a bad table refuses before the
    load (thermal.BadLimits). -> the record a job keeps."""
    thermal.Limits.from_config()
    cap_cache()
    rec = {"estimate_gib": round(need / GIB, 2), "forced": force, "limit_applied": False}
    if force:
        log(f"--force-memory: {what} needs ~{need / GIB:.1f} GiB; the memory "
            f"preflight and limit are OFF for this run")
        return rec
    require_bytes(need, what)
    limit = usable_bytes()
    apply_limit(limit)
    log(f"memory: {what} needs ~{need / GIB:.1f} GiB; MLX limit {limit / GIB:.1f} GiB")
    return {**rec, "limit_applied": True, "limit_gib": round(limit / GIB, 2)}


@contextlib.contextmanager
def exit_codes() -> Iterator[None]:
    """A job's memory outcomes as its exit: TooLargeForMachine a REFUSED
    line (it can never run here), MemoryPressure its report and
    PAUSED_EXIT (a pause, not a failure: a queue reruns it and it resumes);
    a bad [thermal] table (thermal.BadLimits) a REFUSED line too."""
    try:
        yield
    except (TooLargeForMachine, thermal.BadLimits) as e:
        raise SystemExit(f"REFUSED: {e}") from e
    except MemoryPressure as e:
        print(e.report(), file=sys.stderr)
        raise SystemExit(PAUSED_EXIT) from e


def step_watchdog(what: str, force: bool, record: dict | None = None,
                  log: Callable[[str], None] | None = None) -> Callable[[], None]:
    """The no-argument check a job calls between its steps (layers,
    batches): `watchdog` for `what` (off under `force`, --force-memory),
    then the thermal pause (core/box/thermal.ThermalWatch: sleeps in-process
    while the die is hot; heat is not memory, so --force-memory leaves it
    on). Each thermal pause is logged through `log` and appended to
    `record["thermal_pauses"]`: pass the record the job writes out."""
    heat = thermal.ThermalWatch(what, record=record, log=log)

    def check() -> None:
        if not force:
            watchdog(what)
        heat()
    return check


def usable_bytes() -> int:
    """What a job starting now may use: what is available less
    HEADROOM_BYTES, never above the GPU's working set (the MLX limit
    `guard` sets)."""
    return min(available_bytes() - HEADROOM_BYTES, gpu_working_set_bytes())


def gpu_working_set_bytes() -> int:
    """What the GPU may keep resident (Metal's recommended working set; past
    it a command buffer fails with "Insufficient Memory"), or this machine's
    RAM where MLX reports none (no MLX, no Metal device, or no such key).
    A limit above it never trips: MLX would only free its buffer cache once
    the GPU had already run out. The first call initialises MLX's Metal
    device in this process."""
    try:
        import mlx.core as mx
        info = mx.device_info()
    except (ImportError, AttributeError, RuntimeError):
        return ram_bytes()
    return int(info.get("max_recommended_working_set_size") or ram_bytes())


def cap_cache(limit: int = CACHE_LIMIT_BYTES) -> None:
    """Hold MLX's freed-buffer cache at `limit` bytes (default
    CACHE_LIMIT_BYTES): past it, freed memory goes back to the system on the
    next allocation instead of staying resident beside the job's active
    peak. A job already near the working set passes less."""
    import mlx.core as mx
    mx.set_cache_limit(int(limit))


def apply_limit(limit: int) -> None:
    """Cap MLX's allocations at `limit` bytes and wire none: a last stop for
    a job that outgrows its estimate. It does not keep the machine out of
    swap (MLX enforces it only once RAM and swap are short, and memory
    outside MLX is not counted); the pressure watchdog does that."""
    import mlx.core as mx
    mx.set_wired_limit(0)
    mx.set_memory_limit(int(limit))


def is_allocation_failure(err: BaseException) -> bool:
    """Whether an MLX error is an allocation that did not fit."""
    return isinstance(err, RuntimeError) and bool(
        re.search(r"alloc|out of memory|memory limit", str(err), re.IGNORECASE))


def wait_for_room(need: int, sleep_s: float, stopped: Callable[[], bool],
                  headroom: int = HEADROOM_BYTES) -> bool:
    """Sleep in `sleep_s` steps until `need` bytes fit what is available and
    pressure is not critical (a paused job's relaunch gate) -> True, or
    False once `stopped()` says to give up."""
    while not stopped():
        time.sleep(sleep_s)
        if check_bytes(need, headroom)[0] and pressure() != "critical":
            return True
    return False
