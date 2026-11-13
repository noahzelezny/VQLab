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
* an upstream running on ANOTHER box is asked over ssh (`remote.status_on`,
  `queue wait` run there) every REMOTE_CHECK_S; a runner gone there fails
  it. An unreachable box is reported and waited on, bounded only by the
  queue's optional `after_timeout_s`.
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
            d = pathlib.Path(_config.expand(e))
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
    finished run on purpose."""
    found, probs = resolve(entries, exclude=qdir)
    recs = []
    for e, d in found:
        s = load_state(d)
        st = report.live_status(d, s)
        recs.append({"entry": e, "dir": str(d), "status": st, "created": s.get("created")})
        print(f"after: {e} -> {d} ({st}, created {s.get('created')})", flush=True)
        if "/" not in e and st in ENDED:
            probs.append(f"after: {e} -> {d.name} had already ended ({st}) when this queue "
                         "was launched; give its dir to wait on a finished run")
    state["after_resolved"] = recs
    return probs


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
        try:
            ups = load_state(d).get("waiting_on") or []
        except (OSError, ValueError):
            continue
        todo += [(pathlib.Path(u), [*path, pathlib.Path(u).name]) for u in ups]
    return []


class _Watch:
    """Per-upstream memory across polls: when it was first seen `created`
    without a runner, and when its box was last asked over ssh."""

    def __init__(self) -> None:
        self.unclaimed: dict[pathlib.Path, float] = {}
        self.asked: dict[pathlib.Path, float] = {}
        self.unreachable: set[pathlib.Path] = set()

    def problem(self, d: pathlib.Path, now: float) -> str | None:
        """Why upstream `d` can no longer pass, else None (passed or open)."""
        s = load_state(d)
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
            there = remote.status_on(s.get("host"), s.get("qdir") or str(d))
            if there is None and d not in self.unreachable:
                self.unreachable.add(d)
                print(f"after: cannot reach {s.get('host')} to check {d.name}'s runner; "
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
        probs = [p for p in (watch.problem(d, now) for d in dirs) if p]
        if probs:
            return probs
        if all(report.live_status(d, load_state(d)) == "passed" for d in dirs):
            return []
        if timeout_s and now - t0 > timeout_s:
            return [f"after: still waiting after after_timeout_s={timeout_s:.0f}"]
        time.sleep(POLL_S)
    return None
