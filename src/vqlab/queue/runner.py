#!/usr/bin/env python3
"""vqlab queue — run a list of steps from PINNED code, under the GPU lease,
failing loudly.

    vqlab queue run <queue.json> [--commit REV] [--preflight] [--detach]
    vqlab queue run --resume <queue dir>      skip steps that already passed
    vqlab queue run <queue.json> --on peer    another box: reservation + remote-path check first
    vqlab queue run --on peer --resume <qdir> resume it there (same checks)
    (a box reserved for someone else by `vqlab reserve` is refused unless
    --override-reservation, which state.json records)
    vqlab queue status [<queue dir>]          default: the latest queue
    vqlab queue list

WHY (night 4, 2026-09-26, run by hand): every step imported vqlab from the
live checkout, so the tree was frozen all night; a speed step piped stderr to
/dev/null, died on a stale data path, and was logged "done: 0 runs"; the
lease was a pgrep script edited twice mid-night; builds had no GPU-timeout
retry. This runner fixes each:

* PINNED CODE. The queue resolves one commit (default HEAD, refusing a dirty
  src/ or scripts/ unless --allow-dirty) and checks out a detached git
  worktree of it in the queue dir. Every step runs from that tree
  (cwd + PYTHONPATH), so anyone may commit mid-run, and every step's line in
  the run log carries that commit. families/ writes go to the LIVE repo
  (VQLAB_FAMILIES_DIR), since that is shared state, not code.
* LOUD FAILURE. Each step's stdout and stderr are kept in steps/NN-name/ and
  judged by records/step_verdict.py: nonzero exit, a traceback, or missing
  expected output is a FAIL, and the default queue stops on it.
  stdout must be non-empty unless the step's `expect` says otherwise.
* ONE LEASE. The queue takes the SAME GPU lease MCP `run` uses (one
  protocol, core/gpu_lease.acquire_lease) for its whole length when any
  step needs the GPU, and re-checks for a placed exo instance before each
  GPU step.
* RETRY. Resumable builds (fit-moe, fit-dense, geo-build, alloc-sweep,
  validate) retry after a failure (GPU timeouts under disk contention); each
  attempt's output is kept.
* PAUSE. A step that exits 75 paused itself for memory after a checkpoint
  (core/box/memory.py). It is not a failed attempt: status shows PAUSED,
  the `[alerts] command` runs, and the step relaunches (resuming) once its
  `memory_gib` (default 0) fits what is available and pressure is not
  critical, up to memory.MAX_PAUSES times. A failed step also runs the alert.
* PINS. A scoring step refuses any artifact dir whose vqlab_pin.json does
  not allow it (gate/pin.py check_pin).
* PREFLIGHT. `--preflight` runs every step for real on its `preflight`
  arguments (the first cell / module / a few tokens), then stops. Before
  that it checks every input PATH a step names -- in its args, and string
  literals in a by-path script's source -- exists IN THE PINNED TREE. A
  step with no `preflight` block fails preflight: saying how to run a small
  real version is part of writing the step.

Queue file (JSON):

    {"name": "night5", "commit": "HEAD", "python": "/path/to/env/bin/python",
     "steps": [
       {"name": "kl-27b", "cmd": "kl-ladder", "args": ["--teacher-cache", "...", "--rung", "..."],
        "expect": {"stdout_regex": "paired", "files": ["<scratch>/out.json"]},
        "preflight": {"append": ["--preflight"]}},
       {"name": "speed", "script": "scripts/speed_pair.py", "args": ["--n", "3"],
        "preflight": {"args": ["--n", "1"]}, "retries": 0, "on_fail": "continue",
        "timeout_s": 3600}
     ]}

`cmd` is a vqlab subcommand, flat (`fit-moe`) or namespaced (`fit moe`; stored
flat); `script` is a path relative to the repo (run
from the pinned tree). `python` (queue or step) picks the interpreter, e.g.
the exo env. `preflight` is {"args": [...]} (replace), {"append": [...]} or
{"skip": "reason"}, or {"full": "reason"} to run the real step full-size on
purpose (checked against free scratch first -- its input size, or the
"writes_gib" it declares, e.g. 0 for a pin; an identical {"append": []} is
refused). Any non-skip preflight may declare "writes_gib" (a one-layer
fit-moe still rewrites every base shard), and scratch is checked against it. A passing preflight deletes its outputs unless --keep-preflight. geo-build and kl-ladder take `--preflight` (first
module / first cache x rung), so {"append": ["--preflight"]} is their block. In preflight, every OUTPUT flag's value (--out,
--out-dir, ...) is redirected to <scratch>/queue-preflight/<queue>/<step>/<name>, so a
preflight never writes into a real step's output; and a later step that names
an earlier step's real output is pointed at that step's PREFLIGHT output, so
chained steps (pin <- build) preflight end to end. A `name=path` argument
(kl-ladder --cache prose=/..., --rung r39=/...) is checked as its path.

AFTER: `"after": [<queue dir> | <queue name>, ...]` (optionally
`"after_timeout_s"`, a positive number; absent, the wait is unbounded)
makes a campaign one command. `queue run` resolves it
at launch, before `--detach`, printing `after: NAME -> DIR (status, created
T)` and keeping it in state.json (`after_resolved`); a name is the newest
full run of that name, and one that had already ended is REFUSED (a typo,
last night's run, or an upstream not created yet -- give a dir to wait on a
finished run). A runner claims its queue (status running) before it waits
on anything, then blocks WITHOUT the GPU lease (`waiting_on`) until every
upstream passes; what fails it, with a `note` and an alert, is in
queue/after.py's docstring (an upstream that ended other than passed, a
cycle, one never started, one whose state.json is gone, a runner gone on
another box, the timeout). A refused queue keeps no `after_resolved`, so a
resume resolves and refuses again. The pin and the box's reservation are
checked again after the wait; a deferral then, or on
the lease, alerts. `queue stop` ends the wait and `--resume` waits again on
the same dirs; preflight ignores `after`. With `--on` the queue resolves on
that box (its shared queue dir), and a path entry is read-checked there.

Module map (untangle step 12, 2026-10-10; was agents/run_queue.py):
  queue/runner.py  this file: the run loop, one step's attempts, the CLI
  queue/steps.py   step schema, preflight args, input-path and pin checks
  queue/files.py   queue dirs, state.json, creating (pinning) a queue
  queue/report.py  status / list / wait
  queue/remote.py  --on BOX
  queue/after.py   a queue's `after`: resolve it, judge its upstreams
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time

from vqlab import config as _config
from vqlab.core.box import alerts, exo, memory, thermal
from vqlab.core.box import gpu_lease
from vqlab.gate import knurlogic_link
from vqlab.queue import after, report
from vqlab.queue import reserve as resv
from vqlab.queue import steps as _steps
from vqlab.queue.files import (cli_launch, create, load_queue, load_state, package_hash,
                               save_state)
from vqlab.queue.remote import resume_on, run_on, stop_on
from vqlab.records import step_verdict as sv
from vqlab.util.clock import now_iso, slug
from vqlab.util.vcs import REPO, git

_stop = {"flag": False, "proc": None}


def _term(_s, _f):
    _stop["flag"] = True
    p = _stop["proc"]
    if p and p.poll() is None:
        p.terminate()


# ------------------------------------------------------------------ one step
def _step_args(st, state, preflight, outmap) -> tuple[list[str] | None, dict | None]:
    """(args to run with, None), or (None, verdict) when it must not run."""
    tree = pathlib.Path(state["tree"])
    # <teachers>/X: this box's root, so static_check sees the real path
    args = [_config.expand(str(a)) for a in st.get("args", [])]
    if preflight:
        return _steps.preflight_args(st, args, state, outmap)
    _steps.make_out_parents(args, tree, st.get("cmd"))
    return args, None


def _gate(st, tree, args, force) -> tuple[dict | None, list[str]]:
    """(failing verdict or None, warnings): input paths, pins, exo placement."""
    probs = _steps.static_check(st, tree, args)
    refuse, warns = _steps.pin_check(st, args)
    if probs or refuse:
        return {"verdict": "fail", "reasons": probs + refuse, "warnings": warns}, warns
    if _steps.needs_gpu(st) and not force:
        placed = exo.exo_instances()
        if placed:
            reason = f"exo instance placed on this cluster: {placed}"
            return {"verdict": "fail", "reasons": [reason], "warnings": warns}, warns
    return None, warns


TIMEOUT_POLL_S = 30      # how often a step's timeout re-reads the thermal pause log


def _wait_active(p: subprocess.Popen, timeout_s: float | None, t0: float) -> int:
    """Wait for `p`; past `timeout_s` of ACTIVE time (wall time less the
    thermal pauses it was held for, thermal.paused_seconds) raise
    TimeoutExpired. A step does not time out for being paused while hot:
    at the deadline, a pause still in progress (thermal.held_now) keeps it
    waiting. The credit is by pid, so it holds for `cmd` steps (the tool
    runs in the pid the runner started); a `script` step whose vqlab runs
    in a child gets none and times out on wall time, as before."""
    if not timeout_s:
        return p.wait()
    while True:
        left = timeout_s + thermal.paused_seconds(p.pid, t0) - (time.time() - t0)
        if left <= 0 and not thermal.held_now(p.pid):
            raise subprocess.TimeoutExpired(p.args, timeout_s)
        try:      # held past the deadline: look again in a poll
            return p.wait(timeout=min(left, TIMEOUT_POLL_S) if left > 0
                          else TIMEOUT_POLL_S)
        except subprocess.TimeoutExpired:
            continue


def _spawn(argv, tree, env, sdir, timeout_s, rec) -> int:
    """One attempt, stdout/stderr into sdir; its exit code. Thermal pause
    time is kept out of the timeout and recorded (`thermal_pause_s`)."""
    with open(sdir / "stdout", "wb") as o, open(sdir / "stderr", "wb") as e:
        t0 = time.time()
        p = subprocess.Popen(argv, cwd=str(tree), env=env, stdin=subprocess.DEVNULL,
                             stdout=o, stderr=e, start_new_session=True)
        _stop["proc"] = p
        rec["pid"] = p.pid
        try:
            rc = _wait_active(p, timeout_s, t0)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                rc = p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
                rc = p.wait()
            rc = rc or -9
        _stop["proc"] = None
        paused = thermal.paused_seconds(p.pid, t0)
        if paused:
            rec["thermal_pause_s"] = round(paused, 1)
            print(f"  thermal pauses held this step {paused:.0f} s (not counted "
                  f"against its timeout)", flush=True)
    return rc


def _pause(st, rec, state, verdict, pauses: int) -> bool:
    """A step paused for memory: alert, show PAUSED, back off until it fits
    again (memory.wait_for_room) -> whether to relaunch it."""
    alerts.alert(st["name"], "; ".join(verdict["reasons"]))
    rec["pauses"] = pauses
    if pauses > memory.MAX_PAUSES:
        return False
    rec["status"] = "paused"
    save_state(pathlib.Path(state["qdir"]), state)
    print(f"  PAUSED   {st['name']}  (memory; pause {pauses} of {memory.MAX_PAUSES})", flush=True)
    need = int(float(st.get("memory_gib", 0)) * memory.GIB)
    sleep_s = float(os.environ.get("VQLAB_QUEUE_PAUSE_SLEEP", memory.PAUSE_SLEEP_S))
    return memory.wait_for_room(need, sleep_s, lambda: _stop["flag"])


def _attempts(st, rec, sdir, state, argv, expect, retries,
              outs: dict[str, str] | None = None, *, pfenv=None) -> dict:
    """Run the step until it passes, is stopped, or its retries run out. A
    memory pause (exit 75) is not a failed attempt: it backs off and
    relaunches once memory fits, up to memory.MAX_PAUSES times."""
    tree = pathlib.Path(state["tree"])
    env = _steps.env(st, state, outs, pfenv=pfenv)
    verdict, attempt, launch, pauses = None, 0, 0, 0
    while attempt <= retries and not _stop["flag"]:
        attempt += 1
        launch += 1
        for f in ("stdout", "stderr"):
            if (sdir / f).exists():
                (sdir / f).rename(sdir / f"{f}.attempt{launch - 1}")
        for k in ("rc", "seconds", "attempts", "finished", "reasons", "warnings",
                  "thermal_pause_s"):
            rec.pop(k, None)                    # the last attempt's verdict
        rec.update(status="running", attempt=attempt, started=rec.get("started") or now_iso())
        save_state(pathlib.Path(state["qdir"]), state)
        t0 = time.time()
        rc = _spawn(argv, tree, env, sdir, st.get("timeout_s"), rec)
        verdict = sv.step_verdict(rc, sdir / "stdout", sdir / "stderr", expect)
        verdict.update(rc=rc, seconds=round(time.time() - t0, 1), attempt=attempt)
        if verdict["verdict"] == "paused":
            pauses += 1
            if _pause(st, rec, state, verdict, pauses):
                attempt -= 1                    # a pause is not a failed attempt
                continue
            break
        active = verdict["seconds"] - rec.get("thermal_pause_s", 0)
        if st.get("timeout_s") and active >= st["timeout_s"]:
            verdict["reasons"].append(f"timed out after {st['timeout_s']} s")
            verdict.update(ok=False, verdict="fail")
        if verdict["ok"] or _stop["flag"]:
            break
        if attempt <= retries:
            time.sleep(int(os.environ.get("VQLAB_QUEUE_RETRY_SLEEP", "60")))
    verdict["env"] = _steps.applied_env(st, pfenv)
    return verdict


def run_step(q, st, rec, sdir, state, preflight, force, outmap=None) -> dict:
    """Check, then run, one step; its verdict dict."""
    tree = pathlib.Path(state["tree"])
    args, early = _step_args(st, state, preflight, outmap)
    if early:
        return early
    bad, warns = _gate(st, tree, args, force)
    if bad:
        return bad
    argv = _steps.argv(q, st, args, tree)
    pfenv = st.get("preflight", {}).get("env") if preflight else None
    (sdir / "cmd").write_text(_steps.cmd_text(argv, _steps.applied_env(st, pfenv)))
    verdict = _attempts(st, rec, sdir, state, argv, _steps.expect(st, tree, preflight),
                        _steps.retries(st, preflight),
                        _steps.preflight_outs(args, outmap) if preflight and outmap else None,
                        pfenv=pfenv)
    verdict["warnings"] = warns
    if _stop["flag"] and not verdict.get("ok"):
        verdict["verdict"] = "stopped"
    return verdict


# ------------------------------------------------------------------ the queue
def _check_pin(state):
    """The pinned tree must still be what the queue was created at."""
    tree = pathlib.Path(state["tree"])
    if not tree.is_dir():
        raise SystemExit(f"pinned tree is gone: {tree}")
    if state.get("installed"):
        now = package_hash()
        if not state["commit"].endswith(":" + now):
            raise SystemExit(f"installed vqlab changed since the queue was created "
                             f"({state['commit']} -> {now}); create the queue again")
    else:
        head = git("rev-parse", "HEAD", cwd=tree)
        if head != state["commit"]:
            raise SystemExit(f"pinned tree moved: HEAD {head[:10]} != {state['commit'][:10]}")


def _print_step(st, v, status):
    print(f"  {status.upper():8s} {st['name']}"
          + (f"  ({v.get('seconds')} s)" if v.get("seconds") is not None else ""), flush=True)
    for r in v.get("reasons", []) + v.get("warnings", []):
        print(f"           {r}", flush=True)
    for ln in (v.get("stderr_tail") or [])[-4:] if status == "fail" else []:
        print(f"           | {ln}", flush=True)


def _drain(qdir, q, state, todo, preflight, force) -> bool:
    """Run the pending steps in order; True if any failed or was stopped."""
    failed = False
    outmap = {}                 # preflight: real output path -> preflight output path
    for i in todo:
        st, rec = q["steps"][i], state["steps"][i]
        sdir = qdir / "steps" / f"{i:02d}-{slug(st['name'])}"
        sdir.mkdir(parents=True, exist_ok=True)
        v = run_step(q, st, rec, sdir, state, preflight, force, outmap)
        (sdir / "verdict.json").write_text(json.dumps(v, indent=1))
        status = {"pass": "pass"}.get(v["verdict"], v["verdict"])
        rec.update(status=status, finished=now_iso(), rc=v.get("rc"),
                   seconds=v.get("seconds"), attempts=v.get("attempt"),
                   reasons=v.get("reasons", []), warnings=v.get("warnings", []))
        rec.pop("pid", None)
        save_state(qdir, state)
        _print_step(st, v, status)
        if status == "fail" and not preflight:      # a pause alerted as it paused
            alerts.alert(st["name"], "; ".join(v.get("reasons", [])) or status)
        if status in ("fail", "stopped", "paused"):
            failed = True
            # preflight reports EVERY problem in one pass; a real run stops
            if status == "stopped" or (not preflight and st.get("on_fail", "stop") == "stop"):
                break
    return failed


def _tidy(qdir, state, done, preflight, keep_preflight):
    """After the drain: preflight outputs, and the pinned worktree."""
    pfroot = None
    if preflight:
        try:
            pfroot = _config.preflight_dir() / qdir.name
        except SystemExit:
            pass
    if pfroot is not None and state["status"] != "stopped":
        # the knurlogic-link step's entry dies with its preflight, pass or fail;
        # a stopped one resumes past that step and still needs it
        state["preflight_links_removed"] = [str(e) for e in knurlogic_link.unlink_into(pfroot)]
    if preflight and done and pfroot and pfroot.is_dir() and not keep_preflight:
        # preflight outputs are proof the steps RUN, not artifacts: a passed
        # preflight leaves nothing on scratch (a failed one keeps its outputs
        # for inspection)
        shutil.rmtree(pfroot, ignore_errors=True)
        state["preflight_outputs"] = "removed after pass"
        save_state(qdir, state)
    elif preflight and pfroot and pfroot.is_dir():
        state["preflight_outputs"] = str(pfroot)
        save_state(qdir, state)
    if done and not preflight and not state.get("installed"):
        subprocess.run(["git", "worktree", "remove", "--force", state["tree"]], cwd=REPO,
                       capture_output=True)
        state["tree_removed"] = True
        save_state(qdir, state)


def _claim(qdir, state):
    """Record this process as the queue's live runner (status running),
    before it waits on anything (its `after`, the GPU lease), so a queue
    waiting on it sees a runner; a resumed queue's last `note` goes."""
    state.update(status="running", started=state.get("started") or now_iso(),
                 queue_run_id=os.environ.get("VQLAB_RUN_ID"), pid=os.getpid(),
                 runner_cmd=gpu_lease.pid_cmdline(os.getpid()),
                 host=_config.short_host())
    state.pop("note", None)
    save_state(qdir, state)


def _end_early(qdir, state, status: str, note: str, alert: bool, rc: int) -> int:
    """End a run before its steps (after-wait failed or stopped, lease or
    reservation deferral): record `status` and why, release the claim,
    alert when asked; `rc`."""
    state.update(status=status, note=note, finished=now_iso())
    for k in ("pid", "runner_cmd", "waiting_on"):
        state.pop(k, None)
    save_state(qdir, state)
    print(f"queue {status}: {note}", flush=True)
    if alert:
        alerts.alert(state["name"], note)
    return rc


def _pin_after(qdir: pathlib.Path) -> None:
    """At launch: resolve the queue's `after` once (after.pin) and print it;
    a problem fails the queue and refuses the launch."""
    state, q = load_state(qdir), load_queue(qdir)
    if not q.get("after") or state.get("preflight"):
        return
    probs = after.pin(qdir, state, q["after"])
    save_state(qdir, state)
    if probs:
        _end_early(qdir, state, "failed", "; ".join(probs), alert=False, rc=4)
        raise SystemExit("REFUSED, nothing runs:\n  " + "\n  ".join(probs))


def _wait_after(qdir, state, q) -> int | None:
    """Block, WITHOUT the GPU lease, until the queues `after` resolved to
    pass (after.wait); None to go on, else the run's exit code: 4 when one
    cannot (failed loudly, with a note and an alert), 1 when this runner is
    stopped while waiting (`--resume` waits again)."""
    if "after_resolved" not in state:
        probs = after.pin(qdir, state, q["after"])
        if probs:
            return _end_early(qdir, state, "failed", "; ".join(probs), alert=True, rc=4)
    dirs = [pathlib.Path(r["dir"]) for r in state["after_resolved"]]
    state["waiting_on"] = [str(d) for d in dirs]
    save_state(qdir, state)
    print(f"queue {state['name']}: waiting on {', '.join(d.name for d in dirs)}", flush=True)
    probs = after.wait(qdir, dirs, lambda: _stop["flag"], q.get("after_timeout_s"))
    if probs is None:
        return _end_early(qdir, state, "stopped", "stopped while waiting on its after queues",
                          alert=False, rc=1)
    if probs:
        return _end_early(qdir, state, "failed", "; ".join(probs), alert=True, rc=4)
    state.pop("waiting_on", None)
    save_state(qdir, state)
    return None


def run(qdir: pathlib.Path, force=False, lease_wait=1800, keep_preflight=False) -> int:
    """Drain one queue dir (the runner process). 0 all passed, 4 a step
    failed, 3 the GPU lease stayed held, 1 otherwise unfinished."""
    state, q = load_state(qdir), load_queue(qdir)
    state["qdir"] = str(qdir)
    _check_pin(state)
    preflight = state.get("preflight", False)
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    todo = [i for i, r in enumerate(state["steps"]) if r["status"] not in ("pass", "skipped")]
    _claim(qdir, state)
    waited = bool(q.get("after")) and not preflight
    if waited:
        rc = _wait_after(qdir, state, q)
        if rc is not None:
            return rc
        # hours may have passed: the code may have changed under an installed
        # pin, and the box may be reserved since the launch checked
        try:
            _check_pin(state)
        except (SystemExit, RuntimeError) as e:     # vcs.git: no longer a worktree
            return _end_early(qdir, state, "failed", str(e), alert=True, rc=4)
        why = resv.refusal("here", bool(state.get("reservation_override")))
        if why:
            return _end_early(qdir, state, "deferred", why, alert=True, rc=3)
    fd = None
    if any(_steps.needs_gpu(q["steps"][i]) for i in todo):
        fd = gpu_lease.acquire_lease(gpu_lease.lease_path(), f"vqlab:queue:{state['name']}",
                                     os.environ.get("VQLAB_RUN_ID"), wait_s=lease_wait)
        if fd is None:
            # nobody watches a queue that waited on others: say so
            return _end_early(qdir, state, "deferred",
                              f"GPU lease ({gpu_lease.lease_path()}) held for {lease_wait} s; "
                              "nothing ran", alert=waited, rc=3)
    print(f"queue {state['name']} @ {state['commit'][:10]}  ({qdir})"
          + ("  PREFLIGHT" if preflight else ""), flush=True)
    try:
        failed = _drain(qdir, q, state, todo, preflight, force)
    finally:
        if fd is not None:
            gpu_lease.release_lease(fd)
    done = all(r["status"] in ("pass", "skipped") for r in state["steps"])
    state.update(status="stopped" if _stop["flag"] else ("passed" if done else "failed"),
                 finished=now_iso())
    state.pop("pid", None)
    state.pop("runner_cmd", None)
    save_state(qdir, state)
    _tidy(qdir, state, done, preflight, keep_preflight)
    print(f"queue {state['status']}: "
          f"{sum(r['status'] == 'pass' for r in state['steps'])}/{len(state['steps'])} passed", flush=True)
    return 0 if done else (4 if failed else 1)


# ------------------------------------------------------------------ CLI
def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vqlab queue", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("file", nargs="?")
    pr.add_argument("--resume", help="an existing queue dir: re-run what did not pass")
    pr.add_argument("--commit", help="pin this revision (default: the file's `commit`, else HEAD)")
    pr.add_argument("--allow-dirty", action="store_true",
                    help="run HEAD even though src/ or scripts/ has uncommitted changes")
    pr.add_argument("--preflight", action="store_true",
                    help="run every step's small REAL version, then stop")
    pr.add_argument("--detach", action="store_true", help="run in its own session; survives the shell")
    pr.add_argument("--json", action="store_true",
                    help='with --detach: end with one line {"qdir": ..., "pid": ...} for tools')
    pr.add_argument("--force", action="store_true", help="ignore a placed exo instance")
    pr.add_argument("--lease-wait", type=int, default=1800)
    pr.add_argument("--on", help="run (or --resume) on another box: a [boxes.NAME] "
                                 "in the vqlab config, or its hostname")
    pr.add_argument("--override-reservation", action="store_true",
                    help="run on a box reserved for someone else (`vqlab reserve`); recorded in state.json")
    pr.add_argument("--keep-preflight", action="store_true",
                    help="keep preflight outputs after a passing preflight (default: removed)")
    ps = sub.add_parser("status")
    ps.add_argument("qdir", nargs="?")
    sub.add_parser("list")
    pw = sub.add_parser("wait", help="block until the queue(s) finish; exit 0 only if all passed")
    pw.add_argument("qdirs", nargs="*")
    pw.add_argument("--timeout", type=float)
    pw.add_argument("--poll", type=float, default=15.0)
    pst = sub.add_parser("stop", help="end a queue run's running step (resumable); a "
                                      "queue launched with --on is stopped on its box")
    pst.add_argument("qdir")
    return ap


def _record_override(qdir, held):
    state = load_state(qdir)
    state["reservation_override"] = {**{k: held.get(k) for k in ("box", "for", "until", "note", "by")},
                                     "overridden_by": resv.who(), "at": now_iso()}
    save_state(qdir, state)
    print(f"overriding: {resv.describe(held)}", flush=True)


def _detach(qdir, a) -> int:
    """Re-launch this queue as `queue run --resume` in its own session."""
    pre, env, cwd = cli_launch()
    cmd = pre + ["queue", "run", "--resume", str(qdir), "--lease-wait", str(a.lease_wait)] \
        + (["--force"] if a.force else []) \
        + (["--override-reservation"] if a.override_reservation else []) \
        + (["--keep-preflight"] if a.keep_preflight else [])
    p = subprocess.Popen(cmd, cwd=cwd, env=env,
                         stdin=subprocess.DEVNULL, stdout=open(qdir / "queue.log", "ab"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    # Claim the queue for the new runner now: a resumed queue's state still
    # names the dead runner, and a `queue wait` issued before the child
    # writes its own state would read that as `died`.
    state = load_state(qdir)
    state.update(status="running", pid=p.pid, host=_config.short_host())
    save_state(qdir, state)
    if a.json:
        print(json.dumps({"qdir": str(qdir), "pid": p.pid}))
    else:
        print(f"detached (pid {p.pid}); vqlab queue status {qdir}")
    return 0


def _cmd_run(ap, a) -> int:
    if bool(a.file) == bool(a.resume):
        ap.error("give a queue file, or --resume <queue dir>")
    if a.json and not a.detach:
        ap.error("--json reports a detached runner; give --detach")
    if a.on:
        if a.resume:
            qdir = pathlib.Path(a.resume)
            if not (qdir / "state.json").is_file():
                raise SystemExit(f"REFUSED, nothing launched: {qdir} is not a queue dir "
                                 "(no state.json)")
            return resume_on(a.on, qdir, load_state(qdir), a.force,
                             a.override_reservation, a.lease_wait)
        return run_on(a.on, a.file, a.preflight, a.force, a.override_reservation)
    why = resv.refusal("here", a.override_reservation)
    if why:
        raise SystemExit(why)
    held = resv.get("here") or resv.get_by_host()
    qdir = pathlib.Path(a.resume) if a.resume else create(a.file, a.commit, a.allow_dirty, a.preflight)
    if not a.resume:
        _pin_after(qdir)
    if a.override_reservation and held and held.get("for") != resv.who():
        _record_override(qdir, held)
    if a.detach:
        _check_pin(load_state(qdir))     # refuse here, before the queue is claimed
        return _detach(qdir, a)
    return run(qdir, force=a.force, lease_wait=a.lease_wait, keep_preflight=a.keep_preflight)


def stop(qdir: pathlib.Path) -> int:
    """SIGTERM this queue's runner on this machine and return its pid. The
    runner ends the running step and records `stopped`; `queue run --resume`
    (or the Jobs page) picks up from the step that did not pass. Only a
    runner whose command line names this queue, or is the one it recorded
    for itself (a foreground run), is signalled
    (report.runner_pid). Raises ValueError when there is none to stop."""
    pid = report.runner_pid(qdir, load_state(qdir), strict=True)
    if pid is None:
        raise ValueError(f"{qdir} has no live runner on this machine")
    try:
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError) as e:
        raise ValueError(f"could not stop the runner of {qdir}: {e}") from e
    return pid


def _cmd_stop(qdir: pathlib.Path) -> int:
    """`queue stop`: this machine's runner by its pid; a queue another box
    ran (`run --on`) on the [boxes.NAME] its recorded host names, over ssh."""
    state = load_state(qdir)
    if not report.ran_here(state):
        box = _config.box_for_host(state.get("host"))
        if box is None:
            print(f"FAIL: {qdir} ran on {state.get('host')}, which no [boxes.NAME] in "
                  f"{_config.config_file()} names; stop it there")
            return 1
        return stop_on(box, state.get("qdir") or qdir)
    try:
        print(f"stopped the runner (pid {stop(qdir)}); "
              f"resume with `vqlab queue run --resume {qdir}`")
    except ValueError as e:
        print(f"FAIL: {e}")
        return 1
    return 0


def main(argv=None) -> int:
    ap = _parser()
    a = ap.parse_args(argv)
    if a.cmd == "list":
        return report.list_queues()
    if a.cmd == "status":
        return report.status(a.qdir)
    if a.cmd == "wait":
        return report.wait(a.qdirs, a.timeout, a.poll)
    if a.cmd == "stop":
        return _cmd_stop(pathlib.Path(a.qdir))
    return _cmd_run(ap, a)


if __name__ == "__main__":
    sys.exit(main())
