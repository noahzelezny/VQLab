"""A queue's `after`: which queues it waits on, and whether they passed.

`after` lists queue dirs (an entry holding a `/`) or queue NAMES. `pin`
resolves it once, when the queue is launched, and keeps the answer in
state.json (`after_resolved`); `wait` then blocks until every one passes or
one cannot. Judged from state.json (`report.live_status`, the judgement
`queue wait` makes), plus what a plain state cannot show:

* a cycle -- an upstream that waits, through its own `waiting_on`, on this
  queue -- fails at once (checked on every poll);
* an upstream still `created` with no live runner for CREATED_GRACE_S never
  started (a runner claims its queue before it waits for anything);
* an upstream whose state.json disappears fails it;
* an upstream running on ANOTHER box is asked over ssh (`remote.status_on`,
  `queue wait` run there) every REMOTE_CHECK_S; a runner gone there fails
  it. A box that cannot be asked (unreachable, or the check failed there) is
  reported once and waited on, bounded only by the queue's optional
  `after_timeout_s` (absent: unbounded).
"""
from __future__ import annotations

import pathlib
import time
from collections.abc import Callable

from vqlab import config as _config
from vqlab.queue import remote, report
from vqlab.queue.files import load_state, queue_dirs

POLL_S = 30.0                 # how often a waiting queue re-reads its upstreams' state.json
CREATED_GRACE_S = 600.0       # `created` with no live runner this long: it never started
STOP_SLICE_S = 1.0           # longest a stopped wait sleeps on
REMOTE_CHECK_S = 600.0        # how often an upstream on another box is checked over ssh
ENDED = (*report.TERMINAL, "died")                # passed included
FAILED = tuple(e for e in ENDED if e != "passed")


def resolve(entries: list[str], exclude: pathlib.Path | None = None
            ) -> tuple[list[tuple[str, pathlib.Path]], list[str]]:
    """([(entry, queue dir)], problems): an entry holding a `/` is a queue
    dir (`config.expand`ed); any other is a queue NAME, the newest full run
    (not a preflight) of that name. `exclude` (the waiting queue) is left
    out: a queue never waits on itself. An entry naming no queue dir is a
    problem, never skipped."""
    found, probs = [], []
    exclude = exclude.resolve() if exclude else None
    for e in entries:
        if "/" in e:
            d = pathlib.Path(_config.expand(e)).resolve()    # a detached runner has another cwd
            hits = [d] if (d / "state.json").is_file() and d.resolve() != exclude else []
        else:
            hits = [p for p in queue_dirs() if p.resolve() != exclude and _full_run_named(p, e)]
        if hits:
            found.append((e, hits[-1]))
        else:
            probs.append(f"after: {e} names no queue dir "
                         "(no state.json, or no full run of that name)")
    return found, probs


def _full_run_named(qdir: pathlib.Path, name: str) -> bool:
    try:
        s = load_state(qdir)
    except ValueError:
        return False          # half-written
    return s.get("name") == name and not s.get("preflight")


def pin(qdir: pathlib.Path, state: dict, entries: list[str]) -> list[str]:
    """Resolve `entries` once into state's `after_resolved` (entry, dir,
    status, created), printing each; the problems that refuse the queue. A
    NAME whose newest run had already ended is refused: it is last night's
    run, a typo, or an upstream not created yet. Name its dir to wait on a
    PASSED run on purpose; a dir that already ended otherwise is refused."""
    found, probs = resolve(entries, exclude=qdir)
    recs = []
    for e, d in found:
        s = _read(d)
        if s is None:
            probs.append(f"after: {e} -> {d.name}: its state.json is gone")
            continue
        st = report.live_status(d, s)
        recs.append({"entry": e, "dir": str(d), "status": st, "created": s.get("created")})
        print(f"after: {e} -> {d} ({st}, created {s.get('created')})", flush=True)
        if "/" not in e and st in ENDED:
            probs.append(f"after: {e} -> {d.name} had already ended ({st}) when this queue "
                         "was launched; give its dir to wait on a finished run")
        elif st in FAILED:      # by path too: it can only fail on the first poll
            probs.append(f"after: {d} already ended {st}; it can never pass")
    # kept only when it stands: a refused queue resumed must resolve, and refuse, again
    if probs:
        state.pop("after_resolved", None)
    else:
        state["after_resolved"] = recs
    return probs


def _read(d: pathlib.Path) -> dict | None:
    """An upstream's state, or None when its state.json is gone or unreadable."""
    try:
        return load_state(d)
    except (OSError, ValueError):
        return None


def cycle(qdir: pathlib.Path, dirs: list[pathlib.Path]) -> list[str]:
    """The chain of queue names from `dirs` back to `qdir` through each
    upstream's `waiting_on`, else []: those queues wait on each other forever."""
    me, todo, seen = qdir.resolve(), [(d, [d.name]) for d in dirs], set()
    while todo:
        d, path = todo.pop()
        if d.resolve() == me:
            return path
        if d.resolve() in seen:
            continue
        seen.add(d.resolve())
        ups = (_read(d) or {}).get("waiting_on") or []
        todo += [(pathlib.Path(u), [*path, pathlib.Path(u).name]) for u in ups]
    return []


class _Watch:
    """Per-upstream memory across polls: when it was first seen `created`
    without a runner, and when its box was last asked over ssh."""

    def __init__(self) -> None:
        self.unclaimed: dict[pathlib.Path, float] = {}
        self.asked: dict[pathlib.Path, float] = {}
        self.unreachable: set[pathlib.Path] = set()

    def problem(self, d: pathlib.Path, s: dict, now: float) -> str | None:
        """Why upstream `d` (state `s`) can no longer pass, else None."""
        st = report.live_status(d, s)
        if st == "passed":
            return None
        if st in FAILED:
            return f"after: {d.name} ended {st}"
        if st == "created" and report.runner_pid(d, s, strict=False) is None:
            first = self.unclaimed.setdefault(d, now)
            if now - first >= CREATED_GRACE_S:
                return (f"after: {d.name} never started (created, no runner for "
                        f"{now - first:.0f} s)")
            return None
        self.unclaimed.pop(d, None)
        if not report.ran_here(s) and now - self.asked.get(d, -REMOTE_CHECK_S) >= REMOTE_CHECK_S:
            self.asked[d] = now
            there, why = remote.status_on(s.get("host"), s.get("qdir") or str(d))
            if why and d not in self.unreachable:
                self.unreachable.add(d)
                print(f"after: could not check {d.name}'s runner ({why}); "
                      "waiting on its state.json", flush=True)
            elif there in FAILED:
                return f"after: {d.name}'s runner on {s.get('host')} is gone ({there} there)"
        return None


def wait(qdir: pathlib.Path, dirs: list[pathlib.Path], stop: Callable[[], bool],
         timeout_s: float | None = None) -> list[str] | None:
    """Block until every upstream passes ([]), one cannot (its problems), or
    `stop()` (None). `timeout_s` bounds the whole wait."""
    watch, t0 = _Watch(), time.time()
    while not stop():
        now = time.time()
        loop = cycle(qdir, dirs)
        if loop:
            return [f"after: cycle {' -> '.join([qdir.name, *loop])}"]
        states = {d: _read(d) for d in dirs}
        probs = [f"after: {d.name}'s state.json is gone" for d, s in states.items() if s is None]
        probs += [p for p in (watch.problem(d, s, now) for d, s in states.items() if s) if p]
        if probs:
            return probs
        if all(report.live_status(d, s) == "passed" for d, s in states.items()):
            return []
        if timeout_s and now - t0 > timeout_s:
            return [f"after: still waiting after after_timeout_s={timeout_s:.0f}"]
        _nap(POLL_S, stop)
    return None


def _nap(seconds: float, stop: Callable[[], bool]) -> None:
    """Sleep `seconds` in slices of at most STOP_SLICE_S, ending early once
    `stop()`, so `queue stop` ends a wait within a second."""
    end = time.time() + seconds
    while True:
        time.sleep(min(max(end - time.time(), 0.0), STOP_SLICE_S))
        if stop() or time.time() >= end:
            return
