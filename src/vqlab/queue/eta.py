"""ETAs for `vqlab queue status` / MCP queue_status, from the data.

WHY (2026-10-03): "free by 01:00", then "until morning", then "02:30" -- the
ETA came from someone's head. It now comes from two measured sources, in
order, and is "ETA unknown" when neither applies (never a guess):

1. the RUNNING step's own progress lines:
   * fit-moe prints ``[i/N] <shard>  (Ts)`` after each shard, T cumulative
     seconds (fit/fit_moe.py);
   * kl-ladder prints ``[kl-ladder] RUNG x CACHE`` then ``    KL ...`` per
     cell, ``(resumed from saved record)`` for a cell it did not recompute;
     the cell count is --rung x --cache from the step's args (1 under
     --preflight). Resumed cells are excluded from the rate.
   * distill (`fit distill train`) prints ``step i/N loss L lr X (Ss/step wall,
     peak ...)`` every 10 steps (a vq-latent run adds ``latent moved P%``
     before the parenthesis), S this attempt's mean seconds per step
     (fit/distill_train.py); `fit distill targets` prints ``generated N/M
     sequences, T tokens, X tok/s`` while it self-generates (fit/selfgen.py),
     M an estimate, so the rest is (M - N) x T/N tokens at X tok/s.
   Remaining = per-unit time x units left - time since the last unit line.
2. past runs of the SAME step (same cmd/script and identical args) that
   passed in a non-preflight queue under the queues dir: their median
   seconds, minus this run's elapsed time. Pending steps use this too.
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import re
import statistics
import time
from typing import NamedTuple
from vqlab.util.clock import slug

_FIT = re.compile(r"^\[(\d+)/(\d+)\]\s+\S+\s+\((\d+(?:\.\d+)?)s\)\s*$", re.M)
_KL_CELL = re.compile(r"^[ \t]+KL[ \t]", re.M)
_KL_RESUMED = re.compile(r"^[ \t]+\(resumed from saved record\)", re.M)
# `step i/N loss L [lr X] [latent moved P%] (Ss/step ...`: the fields between
# the loss and the timing vary by run, so none is matched by name
_DISTILL = re.compile(r"\bstep (\d+)/(\d+) loss \S+ [^\n(]*\((\d+(?:\.\d+)?)s/step\b")
_SELFGEN = re.compile(r"\bgenerated (\d+)/(\d+) sequences, (\d+) tokens, (\d+(?:\.\d+)?) tok/s")


def _ts(iso):
    try:
        return dt.datetime.fromisoformat(iso).timestamp()
    except (TypeError, ValueError):
        return None


def _count_flag(args, flag):
    return sum(1 for a in args if a == flag or a.startswith(flag + "="))


def _key(st):
    return (st.get("cmd") or "script:" + str(st.get("script")),
            tuple(str(a) for a in st.get("args", [])))


def past_runs(qroot: pathlib.Path, exclude: pathlib.Path | None = None) -> dict:
    """{step key: [seconds, ...]} of every passed step of every non-preflight
    queue under qroot: one read of the queues dir for any number of steps."""
    out: dict = {}
    skip = pathlib.Path(exclude).resolve() if exclude is not None else None
    for q in sorted(pathlib.Path(qroot).glob("*")):
        if skip is not None and q.resolve() == skip:
            continue
        try:
            s = json.loads((q / "state.json").read_text())
            qd = json.loads((q / "queue.json").read_text())
        except (OSError, ValueError):
            continue
        if s.get("preflight"):
            continue
        for sd, rec in zip(qd.get("steps", []), s.get("steps", [])):
            if rec.get("status") == "pass" and rec.get("seconds"):
                out.setdefault(_key(sd), []).append(float(rec["seconds"]))
    return out


def history(qroot: pathlib.Path, st: dict, exclude: pathlib.Path | None = None) -> list[float]:
    """Seconds of every passed, non-preflight past run of the same step."""
    return past_runs(qroot, exclude).get(_key(st), [])


def median_past(past: dict, st: dict) -> float | None:
    """The median seconds of a step's past runs in a past_runs() index, or None."""
    runs = past.get(_key(st))
    return statistics.median(runs) if runs else None


class _Output(NamedTuple):
    """A running step's output, as its progress reader sees it."""
    args: list[str]             # the step's args
    text: str                   # its stdout so far
    started: float | None       # this attempt's start
    mtime: float                # when it last printed
    since_last: float           # seconds since then


def _fit_moe(o: _Output):
    """fit-moe's `[i/N] <shard>  (Ts)` lines."""
    ms = _FIT.findall(o.text)
    if not ms:
        return None
    i, n, t = int(ms[-1][0]), int(ms[-1][1]), float(ms[-1][2])
    per = t / i
    return (max(0.0, per * (n - i) - o.since_last), f"fit-moe {i}/{n} shards at {per:.0f} s/shard")


def _distill(o: _Output):
    """distill train's `step i/N loss L ... (Ss/step, ...)` lines, or targets'
    `generated N/M sequences, T tokens, X tok/s` while it self-generates."""
    ms = _DISTILL.findall(o.text)
    if not ms:
        return _selfgen(o)
    i, n, per = int(ms[-1][0]), int(ms[-1][1]), float(ms[-1][2])
    return (max(0.0, per * (n - i) - o.since_last), f"distill step {i}/{n} at {per:.1f} s/step")


def _selfgen(o: _Output):
    """targets' self-generation lines; None once the estimate is reached."""
    ms = _SELFGEN.findall(o.text)
    if not ms:
        return None
    n, m, t, rate = int(ms[-1][0]), int(ms[-1][1]), int(ms[-1][2]), float(ms[-1][3])
    if n >= m or not n or rate <= 0:
        return None
    return (max(0.0, (m - n) * t / n / rate - o.since_last),
            f"self-generated {n}/{m} sequences at {rate:.1f} tok/s")


def _kl_ladder(o: _Output):
    """kl-ladder's cells, fresh ones only in the rate."""
    total = 1 if "--preflight" in o.args else \
        _count_flag(o.args, "--rung") * _count_flag(o.args, "--cache")
    done = len(_KL_CELL.findall(o.text))
    fresh = done - len(_KL_RESUMED.findall(o.text))
    if not total or fresh <= 0 or o.started is None:
        return None
    per = max(0.0, o.mtime - o.started) / fresh
    return (max(0.0, per * (total - done) - o.since_last),
            f"kl-ladder {done}/{total} cells at {per:.0f} s/cell")


# a step's cmd -> the reader of its progress lines
_PROGRESS = {"fit-moe": _fit_moe, "distill": _distill, "kl-ladder": _kl_ladder}


def _from_progress(st, stdout: pathlib.Path, started, now):
    """(remaining s, basis) from the step's own output, or None."""
    reader = _PROGRESS.get(st.get("cmd"))
    if reader is None:
        return None
    try:
        text = stdout.read_text(errors="replace")
        mtime = stdout.stat().st_mtime
    except OSError:
        return None
    return reader(_Output([str(a) for a in st.get("args", [])], text, started, mtime,
                          max(0.0, now - mtime)))


def step_eta(st: dict, rec: dict, sdir: pathlib.Path, qroot: pathlib.Path,
             qdir: pathlib.Path | None = None, now: float | None = None,
             past: dict | None = None) -> dict:
    """{'eta_s': float | None, 'basis': str} for one step."""
    now = time.time() if now is None else now
    status = rec.get("status")
    if status not in ("running", "pending"):
        return {"eta_s": 0.0 if status in ("pass", "skipped") else None, "basis": status or "?"}
    started = _ts(rec.get("started"))
    if status == "running":
        stdout = pathlib.Path(sdir) / "stdout"
        try:          # this attempt's start: retries rename the earlier stdout away
            started = getattr(stdout.stat(), "st_birthtime", None) or started
        except OSError:
            pass
        got = _from_progress(st, stdout, started, now)
        if got:
            return {"eta_s": round(got[0]), "basis": got[1]}
    past = (past_runs(qroot, exclude=qdir) if past is None else past).get(_key(st), [])
    if past:
        med = statistics.median(past)
        elapsed = (now - started) if (status == "running" and started) else 0.0
        if elapsed > med:
            return {"eta_s": None, "basis": f"over the median of {len(past)} past run(s) "
                                            f"({med:.0f} s) by {elapsed - med:.0f} s"}
        return {"eta_s": round(med - elapsed),
                "basis": f"median of {len(past)} past run(s) of this step ({med:.0f} s)"}
    return {"eta_s": None, "basis": "no progress lines in its output and no past run of this step"}


def queue_eta(qdir: pathlib.Path, qroot: pathlib.Path, now: float | None = None) -> dict:
    """Per-step ETAs plus the queue's: the sum, or None if any open step is unknown."""
    now = time.time() if now is None else now
    qdir = pathlib.Path(qdir)
    s = json.loads((qdir / "state.json").read_text())
    try:
        q = json.loads((qdir / "queue.json").read_text())
    except (OSError, ValueError):
        q = {"steps": [{"name": r["name"]} for r in s["steps"]]}
    steps, total, past = [], 0.0, past_runs(qroot, exclude=qdir)
    for i, (st, rec) in enumerate(zip(q["steps"], s["steps"])):
        e = step_eta(st, rec, qdir / "steps" / f"{i:02d}-{slug(st.get('name', ''))}", qroot, qdir, now,
                     past)
        steps.append(e)
        if rec.get("status") in ("running", "pending"):
            total = None if (total is None or e["eta_s"] is None) else total + e["eta_s"]
    # waiting on its `after`: its own steps' sum would say done too early
    open_ = s.get("status") in ("running", "created") and not s.get("waiting_on")
    return {"steps": steps, "eta_s": round(total) if open_ and total is not None else None,
            "finish": (dt.datetime.fromtimestamp(now + total).astimezone().isoformat(timespec="minutes")
                       if open_ and total is not None else None)}


def fmt(eta_s) -> str:
    if eta_s is None:
        return "ETA unknown"
    s = int(eta_s)
    return f"ETA {s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"ETA {s // 60}m{s % 60:02d}s"
