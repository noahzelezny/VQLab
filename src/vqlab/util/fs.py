"""Filesystem measurements, the lab's small atomic file writes, and the
absolute-path roots that path recognisers share."""
from __future__ import annotations

import contextlib
import gzip
import json
import os
import pathlib
import re
import secrets
import shutil
from collections.abc import Callable, Iterator

GIB = 2**30

# Directories whose children are mount points, on whichever OS the path lives
# (a remote box's, not this one's): a missing path under one is an unmounted
# volume, not a missing file. Only <root>/<volume> layouts are recognised, so
# /media (udisks mounts at /media/<user>/<label>) is not one.
# A volume mounted AT /mnt itself is reported one level down (/mnt/<first
# segment> "not mounted"): the hint names the wrong directory, but the
# missing path is still caught.
MOUNT_ROOTS: tuple[str, ...] = ("/Volumes", "/mnt")
# Top-level directories under which an absolute path names a user's storage
# on any platform: the mount roots, other removable media, home and temp.
ABS_PATH_ROOTS: tuple[str, ...] = (*MOUNT_ROOTS, "/media", "/Users", "/home", "/tmp")


def mount_point(path: str | os.PathLike) -> str | None:
    """The mount point `path` lies on (MOUNT_ROOTS/<volume>), or None."""
    p = pathlib.PurePosixPath(path)
    for root in map(pathlib.PurePosixPath, MOUNT_ROOTS):
        if p.is_relative_to(root) and len(p.parts) > len(root.parts):
            return str(root / p.parts[len(root.parts)])
    return None


def roots_pattern(extra: tuple[str, ...] = ()) -> str:
    """Regex alternation `(?:Volumes|mnt|...)` over ABS_PATH_ROOTS + `extra`,
    without leading slashes, for path recognisers."""
    names = dict.fromkeys(r.strip("/") for r in (*ABS_PATH_ROOTS, *extra))
    return "(?:" + "|".join(map(re.escape, names)) + ")"


def dir_bytes(d, suffixes: tuple[str, ...] | None = None, recursive: bool = True) -> int:
    """Bytes of the REGULAR files under `d` (symlinks are another directory's
    bytes and are not counted), optionally only names ending in `suffixes`.

    recursive=True walks the tree (what deleting `d` frees). recursive=False
    sums `d`'s own entries and treats an unreadable `d` as 0 bytes."""
    total = 0
    if recursive:
        for dirpath, _, filenames in os.walk(d):
            for f in filenames:
                if suffixes is not None and not f.endswith(suffixes):
                    continue
                p = os.path.join(dirpath, f)
                if not os.path.islink(p):
                    total += os.lstat(p).st_size
        return total
    try:
        with os.scandir(d) as it:
            for e in it:
                if e.is_file(follow_symlinks=False) and (
                        suffixes is None or e.name.endswith(suffixes)):
                    total += e.stat(follow_symlinks=False).st_size
    except OSError:
        pass
    return total


@contextlib.contextmanager
def atomic_path(path):
    """Yield a temp path beside `path` to write; on success it replaces
    `path` whole (a reader sees the old file or the new one, never a part),
    on failure it is removed. The name is unique, so writers on two boxes
    sharing the folder never share one; not mkstemp, whose 0600 would make a
    shared file unreadable to the other box. Creates the parent."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
    try:
        yield tmp
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


PARTIAL = ".partial"     # a dir being built: <dir>.partial, renamed when whole


@contextlib.contextmanager
def building(out: str | os.PathLike[str], log: Callable[[str], None] = print,
             what: str = "write") -> Iterator[pathlib.Path]:
    """atomic_path for a directory: yield `<out>.partial` to write into,
    rename it to `out` only when the block completes, remove it if the block
    raises. A stale partial is what a killed writer leaves (a queue stop's
    SIGTERM ends the process without raising), so it is removed first rather
    than blocking the rerun; only a finished `out` refuses. `what` names the
    writer in the log lines."""
    out = pathlib.Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; a build always writes a NEW dir")
    part = out.with_name(out.name + PARTIAL)
    if part.exists():
        log(f"removing a stale {part.name} (an earlier {what} was interrupted)")
        shutil.rmtree(part)
    part.mkdir(parents=True)
    try:
        yield part
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    try:
        part.rename(out)
    except OSError as e:
        log(f"the {what} completed but could not be renamed into place ({e}): "
            f"the whole build is at {part}; rename it by hand, or the next run "
            f"removes it as stale")
        raise


def write_text_atomic(path, text: str) -> pathlib.Path:
    with atomic_path(path) as tmp:
        with open(tmp, "x") as f:
            f.write(text)
    return pathlib.Path(path)


def copy_atomic(src, dst) -> pathlib.Path:
    """shutil.copyfile, landing whole (atomic_path)."""
    with atomic_path(dst) as tmp:
        shutil.copyfile(src, tmp)
    return pathlib.Path(dst)


def write_json_atomic(path, obj, indent: int | None = 1) -> pathlib.Path:
    return write_text_atomic(path, json.dumps(obj, indent=indent))


def read_json(path):
    return json.loads(pathlib.Path(path).read_text())


def write_json(path, obj, indent: int | None = None) -> pathlib.Path:
    """json.dump to `path` in place (no temp file: a symlinked `path` is
    written through, as open(path, "w") would)."""
    path = pathlib.Path(path)
    path.write_text(json.dumps(obj, indent=indent))
    return path


def read_jsonl(path, limit: int | None = None, strict: bool = False) -> list:
    """The JSON lines of `path` (gzipped when it ends in .gz; [] when it does
    not exist), only the last `limit` when given. A line that is not JSON is
    skipped, so one torn line does not hide the rest; strict=True raises
    ValueError instead."""
    path = pathlib.Path(path)
    try:
        text = (gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz"
                else path.read_text())
        lines = [ln for ln in text.splitlines() if ln.strip()]
    except FileNotFoundError:
        return []
    if limit:
        lines = lines[-limit:]
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except ValueError:
            if strict:
                raise
    return out
