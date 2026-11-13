"""`vqlab queue run --on BOX`: launch a queue file on another box over ssh,
after checking that every path it names READS there; `--on BOX --resume QDIR`
resumes one there (`resume_on`), and `queue stop` of such a queue reaches its
runner over the same path (`stop_on`)."""
from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import subprocess

from vqlab import config as _config
from vqlab.queue import reserve as resv
from vqlab.queue import steps as _steps
from vqlab.util.fs import mount_point
from vqlab.util.vcs import CloneError, clone_at_head

# Runs ON the remote with that box's python: for each path, does it exist,
# list, and READ? A network-share mount can list directories while every read returns
# EIO (a peer box, 2026-10-03), so one file per path is actually read.
_REMOTE_PROBE = r"""
import errno, json, os, sys
def probe(p):
    r = {"path": p}
    if not os.path.exists(p):
        a = p
        while a != os.path.dirname(a) and not os.path.exists(a):
            a = os.path.dirname(a)
        r.update(exists=False, ancestor=a)
        return r
    r["exists"] = True
    try:
        f = None
        if os.path.isdir(p):
            names = sorted(os.listdir(p))
            r["listed"] = True
            for n in names[:64]:
                q = os.path.join(p, n)
                if os.path.isfile(q) and not n.startswith("."):
                    f = q
                    break
        else:
            f = p
        if f:
            with open(f, "rb") as h:
                h.read(64)
            r["read"] = f
        r["readable"] = True
    except OSError as e:
        r.update(readable=False, errno=errno.errorcode.get(e.errno, str(e.errno)), error=str(e)[:200])
    return r
print(json.dumps([probe(p) for p in json.loads(sys.argv[1])]))
"""


def remote_paths(q, file, b, name, preflight=False) -> list[str]:
    """Every absolute path a queue names, as the box `name` will see it:
    the queue file, the clone, config and queue dir, the queue dirs its
    `after` names by path, each step's input paths (but not one an EARLIER
    step writes, `steps.earlier_output`: it cannot exist yet) and the nearest
    existing ancestor of each output."""
    out = [str(pathlib.Path(file).resolve()), b["repo"], b["config"],
           str(pathlib.Path(b["queue_dir"]).parent)]
    # a path entry is probed like a step input: absolute only (steps.validate
    # refuses a relative one; the ssh login dir is not the launch cwd)
    out += [p for p in (_config.expand(a, box=name) for a in q.get("after", []))
            if p.startswith("/")]
    made: set[str] = set()
    for st in q["steps"]:
        arglists, step_outs = [st.get("args", [])], []
        pf = st.get("preflight") or {}
        if preflight and "args" in pf:
            arglists.append(pf["args"])
        for args in arglists:
            ins, outs = _steps.path_args([_config.expand(str(a), box=name) for a in args],
                                        st.get("cmd"))
            out += [p for p in ins if p.startswith("/") and _steps.earlier_output(p, made) is None]
            step_outs += [o.rstrip("/") for o in outs]
            for o in outs:
                if o.startswith("/"):
                    a = pathlib.Path(o).parent
                    while not a.exists() and a != a.parent:
                        a = a.parent
                    out.append(str(a))
        made.update(step_outs)
    return list(dict.fromkeys(out))


SSH_TIMEOUT_S = 120      # one captured ssh command; a hung mount there must not hang this box


def _ssh_capture(b, remote: str) -> subprocess.CompletedProcess | None:
    """`remote` run over ssh to box `b`, never prompting, output captured;
    None when it timed out."""
    try:
        return subprocess.run(["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", b["ssh"],
                               remote], capture_output=True, text=True, timeout=SSH_TIMEOUT_S,
                              check=False)
    except subprocess.TimeoutExpired:
        return None


def _ssh_probe(name, b, paths):
    """(results, None) from the probe on box `name`, or (None, problem)."""
    cmd = f"{shlex.quote(b['python'])} -c {shlex.quote(_REMOTE_PROBE)} {shlex.quote(json.dumps(paths))}"
    r = _ssh_capture(b, cmd)
    if r is None:
        return None, f"on {name}: the path check timed out after {SSH_TIMEOUT_S} s (a hung mount?)"
    if r.returncode:
        return None, (f"on {name}: could not run the path check over ssh {b['ssh']} "
                      f"(exit {r.returncode}): {(r.stderr or r.stdout).strip()[-300:]}")
    try:
        return json.loads(r.stdout.strip().splitlines()[-1]), None
    except (ValueError, IndexError):
        return None, f"on {name}: path check printed no result: {r.stdout.strip()[-300:]}"


def remote_check(name, b, paths) -> list[str]:
    """Plain problems with `paths` on box `name` (empty: all readable)."""
    res, why = _ssh_probe(name, b, paths)
    if why:
        return [why]
    probs, said = [], set()
    for x in res:
        p, m = x["path"], mount_point(x["path"])
        vol = pathlib.PurePosixPath(m).name if m else None
        if not x.get("exists"):
            anc = x.get("ancestor") or "/"
            if m and not (anc == m or anc.startswith(m + "/")):
                if m not in said:
                    said.add(m)
                    probs.append(f"on {name}: {m} is not mounted ({p} does not exist): "
                                 f"mount {vol} on {name}")
            else:
                probs.append(f"on {name}: {p} does not exist")
        elif not x.get("readable"):
            key = m or p
            if key not in said:
                said.add(key)
                probs.append(f"on {name}: {key} is listed but unreadable ({x.get('errno')}): "
                             + (f"remount {vol} on {name}" if m else f"check {p} on {name}"))
    return probs


def _fast_forward(clone: pathlib.Path) -> str:
    """Fast-forward the box's clone to this repo's HEAD; its new HEAD."""
    try:
        return clone_at_head(clone, fast_forward=True)
    except CloneError as e:
        raise SystemExit(str(e)) from e


def _remote_cli(name, b, fwd="", module: str = "vqlab.cli") -> str:
    """The shell prefix that runs `vqlab` (`python -m module`) in box
    `name`'s clone with that box's config and queue dir (append the
    subcommand)."""
    # VQLAB_BOX names the box there (its reservation, its `teachers` override);
    # the override is forwarded too, since that box's own config may not carry it
    ident = f"{_config.BOX_ENV}={shlex.quote(name)} VQLAB_WHO={shlex.quote(resv.who())}" + (
        f" VQLAB_TEACHERS_DIR={shlex.quote(b['teachers'])}" if b.get("teachers") else "")
    return (f"cd {shlex.quote(b['repo'])} && {fwd} {ident} "
            f"{_config.CONFIG_ENV}={shlex.quote(b['config'])} "
            f"VQLAB_QUEUE_DIR={shlex.quote(b['queue_dir'])} PYTHONPATH=src "
            f"{shlex.quote(b['python'])} -m {module}")


def _queue_box(box: str) -> tuple[str, dict]:
    """(NAME, [boxes.NAME]) for BOX given as a box NAME or a short hostname
    (`config.box_for_host`), refused unless it names what running queues
    there needs."""
    name = box if box in _config.boxes() else _config.box_for_host(box)
    b = _config.boxes().get(name or "")
    if not b:
        raise SystemExit(f"no [boxes.{box}] in {_config.config_file()}")
    missing = _config.missing_keys(b, (*_config.RUN_KEYS, "queue_dir"))
    if missing:
        raise SystemExit(f"[boxes.{name}] cannot run queues: it names no {', '.join(missing)} "
                         "(a vqlab clone on that box, its python, config and a shared queue dir)")
    return name, b


def _ssh(b, remote: str) -> int:
    return subprocess.call(["ssh", "-o", "ConnectTimeout=10", b["ssh"], remote])


def stop_on(box, qdir) -> int:
    """`vqlab queue stop QDIR` on BOX, over the same ssh path and
    environment `run --on` launched it with (its runner's pid means nothing
    here); that box's exit status."""
    name, b = _queue_box(box)
    print(f"{name}: stopping {qdir} over ssh {b['ssh']}", flush=True)
    return _ssh(b, f"{_remote_cli(name, b)} queue stop {shlex.quote(str(qdir))}")


SSH_UNREACHABLE = 255      # ssh's own exit status: no connection, the command never ran


def status_on(host: str | None, qdir: str) -> tuple[str | None, str | None]:
    """(status, None) as the box that runs queue `qdir` (the [boxes.NAME] for
    `host`) judges it, over the ssh path `stop_on` uses -- `queue wait`
    there sees a dead runner as died, which this box cannot; else (None, why
    it could not be asked). The status is read from the line `queue wait`
    prints for that queue, never inferred from an exit code (an argparse
    error there exits 2, as a timeout does). It runs `vqlab.queue.runner`,
    not `vqlab.cli`, so a long wait writes nothing to that box's run log."""
    box = _config.box_for_host(host)
    if box is None:
        return None, f"no [boxes.NAME] names {host}"
    try:
        name, b = _queue_box(box)
    except SystemExit as e:
        return None, str(e)
    r = _ssh_capture(b, f"{_remote_cli(name, b, module='vqlab.queue.runner')} wait "
                        f"{shlex.quote(qdir)} --timeout 0.001 --poll 0")
    if r is None:
        return None, f"the status check on {host} timed out after {SSH_TIMEOUT_S} s"
    if r.returncode == SSH_UNREACHABLE:
        return None, f"cannot reach {host} over ssh {b['ssh']}"
    said = re.findall(rf"\s{re.escape(pathlib.PurePath(qdir).name)}: (\w+) \(", r.stdout)
    if not said:
        return None, (f"status check failed on {host} (exit {r.returncode}): "
                      f"{(r.stderr or r.stdout).strip()[-300:]}")
    return said[-1], None


def _launch_box(box, override_reservation) -> tuple[str, dict]:
    """`_queue_box`, refused first when BOX is reserved for someone else."""
    name, b = _queue_box(box)
    why = resv.refusal(name, override_reservation)
    if why:
        raise SystemExit(why)
    return name, b


def _launch(name, b, paths, run_args: list[str], override_reservation) -> int:
    """The shared tail of `run_on` / `resume_on` (box already cleared by
    `_launch_box`): refuse when `paths` do not READ there, fast-forward its
    clone (shared storage) to this repo's HEAD, then `queue run <run_args>
    --detach` there over ssh with that box's config and SHARED queue dir, so
    `vqlab queue wait <qdir>` works from here."""
    probs = remote_check(name, b, paths)
    if probs:
        raise SystemExit("REFUSED, nothing launched:\n  " + "\n  ".join(probs))
    head = _fast_forward(pathlib.Path(b["repo"]))
    # numerics switches must match on both boxes (runtime VQ_* flags, family
    # scorer variants such as VQLAB_DS4_SHARED_CLAMP): forward the ones set here
    fwd = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(os.environ.items())
                   if k.startswith(("VQ_", "VQLAB_DS4_")))
    args = [*run_args, "--detach", *(["--override-reservation"] if override_reservation else [])]
    remote = f"{_remote_cli(name, b, fwd)} queue run {shlex.join(args)}"
    print(f"{name}: paths readable, clone at {head[:10]}; launching over ssh {b['ssh']}"
          + (f" with {fwd}" if fwd else ""), flush=True)
    return _ssh(b, remote)


def run_on(box, file, preflight=False, force=False, override_reservation=False) -> int:
    """Launch a queue file on BOX after checking every path it names is
    READABLE there (`_launch`). The queue still pins its own worktree there."""
    name, b = _launch_box(box, override_reservation)
    q = json.loads(pathlib.Path(file).read_text())
    errs = _steps.validate(q)
    if errs:
        raise SystemExit("queue file invalid:\n  " + "\n  ".join(errs))
    args = [str(pathlib.Path(file).resolve()), *(["--preflight"] if preflight else []),
            *(["--force"] if force else [])]
    paths = remote_paths(q, file, b, name, preflight)
    return _launch(name, b, paths, args, override_reservation)


def resume_on(box, qdir, state: dict, force=False, override_reservation=False,
              lease_wait: int | None = None) -> int:
    """`queue run --resume QDIR --detach` on BOX: the queue dir as that box
    recorded it (state's `qdir`; a shared queue dir names the same folder on
    both boxes), after it READS there (`_launch`). The resumed runner keeps
    the queue's own pinned worktree, so only the clone's runner code moves."""
    name, b = _launch_box(box, override_reservation)
    where = str(state.get("qdir") or qdir)
    args = ["--resume", where, *(["--force"] if force else []),
            *(["--lease-wait", str(lease_wait)] if lease_wait is not None else [])]
    paths = [b["repo"], b["config"], where]
    return _launch(name, b, paths, args, override_reservation)
