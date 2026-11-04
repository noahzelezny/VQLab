"""Queue files on disk: where queues live, their state.json, and creating one.

A queue dir is `<records>/queues/<stamp>-<slug>[-preflight]/` holding
queue.json (the steps, as given), state.json (written after every step) and,
from a git checkout, tree/ (the detached worktree every step runs from).
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

from vqlab import _layout
from vqlab import config as _config
from vqlab.queue import steps as _steps
from vqlab.util.clock import now_iso, slug
from vqlab.util.fs import write_json_atomic

REPO = _layout.SRC.parent
SCHEMA = "vqlab.queue/1"          # data written into every state.json; never rename

def queues_dir() -> pathlib.Path:
    return _config.queues_dir()


def git(*a, cwd=REPO):
    r = subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"git {' '.join(a)}: {r.stderr.strip()}")
    return r.stdout.strip()


def dirty(path: pathlib.Path = REPO) -> str:
    """The checkout `path`'s uncommitted tracked changes (`git status
    --porcelain`, untracked files ignored), "" when clean: what a run from
    its working tree would carry that its HEAD does not."""
    return git("status", "--porcelain", "--untracked-files=no", cwd=path)


class CloneError(RuntimeError):
    """A box's clone of this repo is not (and could not be brought) at this
    repo's HEAD."""


def clone_at_head(clone: pathlib.Path, fast_forward: bool = False) -> str:
    """Box clone `clone` (on shared storage) at this repo's HEAD -> that
    commit; `fast_forward` first pulls it there (refused over local
    changes). Raises CloneError when it is missing, not a git checkout, or
    not at HEAD."""
    clone = pathlib.Path(clone)
    if not clone.is_dir():
        raise CloneError(f"the clone {clone} is not reachable from this machine")
    try:
        if fast_forward:
            if dirty(clone):
                raise CloneError(f"{clone} has local changes; refusing to fast-forward it")
            br = git("rev-parse", "--abbrev-ref", "HEAD")
            r = subprocess.run(["git", "-C", str(clone), "pull", "-q", "--ff-only", str(REPO), br],
                               capture_output=True, text=True)
            if r.returncode:
                raise CloneError(f"fast-forward of {clone} failed: {r.stderr.strip()}")
        head, here = git("rev-parse", "HEAD", cwd=clone), git("rev-parse", "HEAD")
    except CloneError:
        raise
    except RuntimeError as e:          # git itself failed: not a checkout, say
        raise CloneError(f"{clone}: {e}") from e
    if head != here:
        raise CloneError(f"{clone} is at {head[:10]}, not this repo's HEAD {here[:10]}")
    return head


def load_state(qdir) -> dict:
    return json.loads((pathlib.Path(qdir) / "state.json").read_text())


def load_queue(qdir) -> dict:
    return json.loads((pathlib.Path(qdir) / "queue.json").read_text())


def save_state(qdir, state):
    write_json_atomic(pathlib.Path(qdir) / "state.json", state)


def queue_dirs() -> list[pathlib.Path]:
    """Every queue dir with a state.json, oldest first (names start with a stamp)."""
    return sorted(p for p in queues_dir().glob("*") if (p / "state.json").exists())


def sources() -> set[str]:
    """The queue file every queue dir was created from (a full run's is its
    preflight's queue.json)."""
    out = set()
    for p in queue_dirs():
        try:
            s = load_state(p).get("source")
        except ValueError:
            continue    # half-written: the Jobs list skips it too
        if s:
            out.add(s)
    return out


def full_run_started(qdir: pathlib.Path, started: set[str] | None = None) -> bool:
    """Whether a preflight's full run has been created; `started` is a
    precomputed sources() for callers checking many dirs."""
    started = sources() if started is None else started
    return str((qdir / "queue.json").resolve()) in started


def latest():
    qs = queue_dirs()
    return qs[-1] if qs else None


def installed() -> bool:
    """True when vqlab runs from an installed package, not a git checkout.
    Then there is no tree to pin: the installed files ARE the pin, and the
    state records the version plus a hash of every installed .py file."""
    return not (REPO / ".git").exists()


def cli_launch() -> tuple[list[str], dict, str]:
    """(argv prefix, env, cwd) to run `vqlab` as this process does: from a
    source tree, its src/ on PYTHONPATH and the tree as cwd; installed, the
    package needs no path and runs where it was asked from."""
    env = dict(os.environ)
    src = str(REPO / "src")
    if not (REPO / "src" / "vqlab").is_dir():
        return [sys.executable, "-m", "vqlab.cli"], env, str(pathlib.Path.cwd())
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return [sys.executable, "-m", "vqlab.cli"], env, str(REPO)


def run_cli(*args: str, timeout: float) -> subprocess.CompletedProcess:
    """Run `vqlab ARGS...` as this process would (cli_launch), capturing its
    output. Raises subprocess.TimeoutExpired past `timeout` seconds."""
    pre, env, cwd = cli_launch()
    return subprocess.run([*pre, *args], capture_output=True, text=True, env=env, cwd=cwd,
                          timeout=timeout)


def output_tail(r: subprocess.CompletedProcess, n: int) -> str:
    """The last `n` non-blank lines of a run's stdout then stderr."""
    lines = [ln for ln in f"{r.stdout or ''}\n{r.stderr or ''}".splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


def package_hash() -> str:
    h = hashlib.sha256()
    pkg = _layout.SRC / "vqlab"
    for f in sorted(pkg.rglob("*.py")):
        h.update(str(f.relative_to(pkg)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _new_qdir(q, qfile, preflight) -> pathlib.Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = slug(q.get("name") or pathlib.Path(qfile).stem)
    qdir = queues_dir() / f"{stamp}-{name}{'-preflight' if preflight else ''}"
    qdir.mkdir(parents=True, exist_ok=False)
    (qdir / "queue.json").write_text(json.dumps(q, indent=1))
    return qdir


def _new_state(q, qfile, preflight, **pin) -> dict:
    return {"schema": SCHEMA, "name": q.get("name"), "source": str(pathlib.Path(qfile).resolve()),
            **pin, "host": _config.short_host(), "preflight": preflight,
            "created": now_iso(), "status": "created", "queue_run_id": None,
            "steps": [{"name": st["name"], "status": "pending"} for st in q["steps"]]}


def _refuse_dirty():
    dirty = "\n".join(
        ln for ln in git("status", "--porcelain", "--", "src", "scripts").splitlines()
        # untracked junk (.DS_Store, __pycache__, notes) is not code the
        # queue would miss; untracked CODE is, and still blocks
        if not (ln.startswith("??") and not re.search(r"\.(py|sh|json|metal)/?$", ln)))
    if dirty:
        raise SystemExit(
            "uncommitted changes in src/ or scripts/ would NOT be in the pinned tree:\n"
            + dirty + "\ncommit them first, or pass --allow-dirty to run HEAD without them")


def create(qfile, commit=None, allow_dirty=False, preflight=False):
    """Validate a queue file and make its queue dir, pinned at one commit
    (a detached worktree) or, installed, at the package version + hash."""
    q = json.loads(pathlib.Path(qfile).read_text())
    errs = _steps.validate(q)
    if errs:
        raise SystemExit("queue file invalid:\n  " + "\n  ".join(errs))
    if installed():
        from vqlab import __version__
        qdir = _new_qdir(q, qfile, preflight)
        state = _new_state(q, qfile, preflight,
                           commit=f"installed:{__version__}:{package_hash()}", installed=True,
                           tree=str(_layout.SRC), live_repo=str(_layout.SRC))
        save_state(qdir, state)
        return qdir
    rev = commit or q.get("commit") or "HEAD"
    if rev == "HEAD" and not allow_dirty:
        _refuse_dirty()
    sha = git("rev-parse", "--verify", rev + "^{commit}")
    qdir = _new_qdir(q, qfile, preflight)
    git("worktree", "add", "--detach", str(qdir / "tree"), sha)
    state = _new_state(q, qfile, preflight, commit=sha, tree=str(qdir / "tree"),
                       live_repo=str(REPO))
    save_state(qdir, state)
    return qdir
