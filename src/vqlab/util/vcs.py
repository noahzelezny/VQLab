"""This repo's checkout and its clones: running git in a checkout, a
checkout's uncommitted changes, and whether a box's clone sits at HEAD."""
from __future__ import annotations

import pathlib
import subprocess

from vqlab import _layout

REPO = _layout.SRC.parent


def git(*a: str, cwd: pathlib.Path = REPO, timeout_s: float | None = None) -> str:
    """git `a` in the checkout `cwd` -> its stdout without the surrounding
    newlines (a porcelain line's leading status column is kept). RuntimeError
    when git fails; subprocess.TimeoutExpired past `timeout_s` seconds."""
    r = subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True,
                       timeout=timeout_s)
    if r.returncode:
        raise RuntimeError(f"git {' '.join(a)}: {r.stderr.strip()}")
    return r.stdout.strip("\n")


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
