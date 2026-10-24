"""This machine's die temperature, its thermal limits, and the wait a job
takes when it runs hot.

WHY. Long GPU jobs (distill training, streamed scoring, generation) hold an
Apple Silicon die near its throttle point for hours. A job that pauses
itself above `hot_c` until the die cools to `cool_c` (or `max_pause_s` has
passed) trades a few minutes for not cooking the machine; a paused job
keeps its model loaded, so nothing is redone.

The sensor is the PMU's `tdie*` die sensors read through IOKit HID (usage
page 0xff00, usage 5, temperature event type 15) with ctypes: no root, no
extra package. `die_temp()` is None where that is not available (another
OS, a chip without the sensors), and every consumer then does nothing.

Two consumers: `ThermalWatch`, the in-process wait a job's step watchdog
runs (core/box/memory.step_watchdog), and `vqlab lab thermal-guard`
(agents/thermal_guard.py), which pauses processes without the hook by
signal. Limits come from the `[thermal]` table of vqlab.config.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import functools
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from vqlab import config

# 80 C sits under the ~90-100 C where Apple Silicon starts throttling, so a
# pause comes before the clocks drop; 70 C gives a 10 C hysteresis band so a
# job does not flap at the line; 600 s bounds a pause on a box whose fans
# cannot pull it down (a job that waits forever looks hung). Set on the
# 2026-10-24 scratch guard, tested on a live generation.
HOT_C = 80.0
COOL_C = 70.0
MAX_PAUSE_S = 600.0
POLL_S = 15.0                    # between sensor reads while paused, and the
                                 # least time between two checks of one watch
_SENSOR_RANGE_C = (0.0, 130.0)   # readings outside it are idle / bogus sensors
_DIE_NAMES = ("tdie", "pmu", "soc")
_USAGE_PAGE, _USAGE, _EVENT_TEMPERATURE = 0xFF00, 5, 15
_UTF8 = 0x08000100
_CF_SINT32 = 3

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Limits:
    """When a job pauses (`hot_c`), resumes (`cool_c`) and gives up waiting
    (`max_pause_s`), and how often it reads the sensor (`poll_s`)."""
    hot_c: float = HOT_C
    cool_c: float = COOL_C
    max_pause_s: float = MAX_PAUSE_S
    poll_s: float = POLL_S

    def __post_init__(self) -> None:
        if not self.cool_c < self.hot_c:
            raise ValueError(f"[thermal] cool_c ({self.cool_c}) must be below "
                             f"hot_c ({self.hot_c})")

    @classmethod
    def from_config(cls) -> Limits:
        """This box's limits: the [thermal] table over the defaults."""
        known = {k: float(v) for k, v in config.thermal().items()
                 if k in cls.__dataclass_fields__}
        return cls(**known)


@functools.lru_cache(maxsize=1)
def _libs() -> tuple[ctypes.CDLL, ctypes.CDLL] | None:
    """IOKit and CoreFoundation with the signatures the read uses, or None."""
    if sys.platform != "darwin":
        return None
    io_path = ctypes.util.find_library("IOKit")
    cf_path = ctypes.util.find_library("CoreFoundation")
    if not io_path or not cf_path:
        return None
    io, cf = ctypes.cdll.LoadLibrary(io_path), ctypes.cdll.LoadLibrary(cf_path)
    v = ctypes.c_void_p
    for lib, name, res, args in (
            (io, "IOHIDEventSystemClientCreate", v, [v]),
            (io, "IOHIDEventSystemClientSetMatching", None, [v, v]),
            (io, "IOHIDEventSystemClientCopyServices", v, [v]),
            (io, "IOHIDServiceClientCopyEvent", v, [v, ctypes.c_int64, ctypes.c_int32,
                                                    ctypes.c_int64]),
            (io, "IOHIDServiceClientCopyProperty", v, [v, v]),
            (io, "IOHIDEventGetFloatValue", ctypes.c_double, [v, ctypes.c_int32]),
            (cf, "CFStringCreateWithCString", v, [v, ctypes.c_char_p, ctypes.c_uint32]),
            (cf, "CFNumberCreate", v, [v, ctypes.c_int, v]),
            (cf, "CFDictionaryCreate", v, [v, v, v, ctypes.c_long, v, v]),
            (cf, "CFArrayGetCount", ctypes.c_long, [v]),
            (cf, "CFArrayGetValueAtIndex", v, [v, ctypes.c_long]),
            (cf, "CFStringGetCString", ctypes.c_bool,
             [v, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]),
            (cf, "CFRelease", None, [v])):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    return io, cf


def sensor_temps() -> dict[str, float]:
    """Every HID temperature sensor this machine exposes, by product name
    ({} where IOKit HID is not available)."""
    libs = _libs()
    if libs is None:
        return {}
    io, cf = libs
    owned: list[int] = []

    def keep(ref: int | None) -> int | None:
        if ref:
            owned.append(ref)
        return ref

    def cfstr(text: str) -> int | None:
        return keep(cf.CFStringCreateWithCString(None, text.encode(), _UTF8))

    def cfnum(n: int) -> int | None:
        i = ctypes.c_int32(n)
        return keep(cf.CFNumberCreate(None, _CF_SINT32, ctypes.byref(i)))

    out: dict[str, float] = {}
    try:
        keys = (ctypes.c_void_p * 2)(cfstr("PrimaryUsagePage"), cfstr("PrimaryUsage"))
        vals = (ctypes.c_void_p * 2)(cfnum(_USAGE_PAGE), cfnum(_USAGE))
        kcb = ctypes.c_void_p.in_dll(cf, "kCFTypeDictionaryKeyCallBacks")
        vcb = ctypes.c_void_p.in_dll(cf, "kCFTypeDictionaryValueCallBacks")
        match = keep(cf.CFDictionaryCreate(None, keys, vals, 2, ctypes.addressof(kcb),
                                           ctypes.addressof(vcb)))
        client = keep(io.IOHIDEventSystemClientCreate(None))
        if not client:
            return {}
        io.IOHIDEventSystemClientSetMatching(client, match)
        services = keep(io.IOHIDEventSystemClientCopyServices(client))
        product = cfstr("Product")
        for i in range(cf.CFArrayGetCount(services) if services else 0):
            svc = cf.CFArrayGetValueAtIndex(services, i)
            name_ref = keep(io.IOHIDServiceClientCopyProperty(svc, product))
            buf = ctypes.create_string_buffer(128)
            name = (buf.value.decode() if name_ref and cf.CFStringGetCString(
                name_ref, buf, len(buf), _UTF8) else f"sensor{i}")
            event = keep(io.IOHIDServiceClientCopyEvent(svc, _EVENT_TEMPERATURE, 0, 0))
            if event:
                out[name] = io.IOHIDEventGetFloatValue(event, _EVENT_TEMPERATURE << 16)
    finally:
        for ref in reversed(owned):
            cf.CFRelease(ref)
    return out


def hottest_die(temps: dict[str, float]) -> float | None:
    """The hottest die sensor in `temps` (PMU tdie / SoC names, readings in
    range), else the hottest in-range sensor of any name, else None."""
    lo, hi = _SENSOR_RANGE_C
    sane = {k: v for k, v in temps.items() if lo < v < hi}
    die = [v for k, v in sane.items() if any(n in k.lower() for n in _DIE_NAMES)]
    pool = die or list(sane.values())
    return round(max(pool), 1) if pool else None


def die_temp() -> float | None:
    """The hottest die temperature now, in C; None where unsupported."""
    try:
        return hottest_die(sensor_temps())
    except (OSError, AttributeError, ValueError) as e:     # a missing symbol / library
        _log.debug("thermal sensor unavailable: %s", e)
        return None


@dataclass
class Pause:
    """One thermal pause: when, how long, and the temperatures around it."""
    what: str
    start: str
    seconds: float
    start_c: float
    end_c: float | None
    cooled: bool          # False: resumed because max_pause_s ran out

    def record(self) -> dict:
        return {"what": self.what, "start": self.start,
                "seconds": round(self.seconds, 1), "start_c": self.start_c,
                "end_c": self.end_c, "cooled": self.cooled}


def wait_until_cool(start_c: float, limits: Limits, read: Callable[[], float | None],
                    sleep: Callable[[float], None] = time.sleep,
                    clock: Callable[[], float] = time.monotonic,
                    what: str = "this job") -> Pause:
    """Sleep in `poll_s` steps until `read()` is at or below `cool_c` (or
    unreadable) or `max_pause_s` has passed -> the pause it took."""
    began, stamp = clock(), time.strftime("%Y-%m-%dT%H:%M:%S")
    t: float | None = start_c
    while clock() - began < limits.max_pause_s:
        sleep(limits.poll_s)
        t = read()
        if t is None or t <= limits.cool_c:
            break
    cooled = t is None or t <= limits.cool_c
    return Pause(what, stamp, clock() - began, start_c, t, cooled)


@dataclass
class ThermalWatch:
    """A no-argument check a job calls between steps: at most once per
    `poll_s` it reads the die, and at `hot_c` or above it sleeps in-process
    until cool (wait_until_cool), logs the pause and appends it to
    `record["thermal_pauses"]` when a record is given (the dict a job
    writes into its state / results; the list is there from the start, so
    a record copied before the first pause still shares it)."""
    what: str
    limits: Limits = field(default_factory=Limits.from_config)
    record: dict | None = None
    read: Callable[[], float | None] | None = None   # None: die_temp
    sleep: Callable[[float], None] | None = None     # None: time.sleep
    clock: Callable[[], float] | None = None         # None: time.monotonic
    log: Callable[[str], None] | None = None    # None: this module's logger
    _last: float | None = None

    def __post_init__(self) -> None:
        if self.record is not None:
            self.record.setdefault("thermal_pauses", [])

    def __call__(self) -> Pause | None:
        clock = self.clock or time.monotonic
        now = clock()
        if self._last is not None and now - self._last < self.limits.poll_s:
            return None
        self._last = now
        read = self.read or die_temp
        t = read()
        if t is None or t < self.limits.hot_c:
            return None
        say = self.log or _log.warning
        say(f"THERMAL: die {t:.1f} C >= {self.limits.hot_c:g} C during {self.what}; "
            f"pausing until {self.limits.cool_c:g} C (at most "
            f"{self.limits.max_pause_s:g} s)")
        p = wait_until_cool(t, self.limits, read, self.sleep or time.sleep, clock,
                            self.what)
        say(f"THERMAL: resumed {self.what} after {p.seconds:.0f} s at "
            f"{p.end_c if p.end_c is not None else '?'} C"
            f"{'' if p.cooled else ' (max pause reached, still hot)'}")
        if self.record is not None:
            self.record["thermal_pauses"].append(p.record())
        self._last = clock()
        return p
