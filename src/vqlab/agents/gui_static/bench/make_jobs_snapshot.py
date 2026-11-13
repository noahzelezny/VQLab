#!/usr/bin/env python3
"""Write bench/jobs.json (the /api/queues shape + snapshot time + gpu) and
refresh the `const JOBS_SNAPSHOT=...;` line in bench.html, then regenerate
../index.html. Public repo: `source` is reduced to its basename and the
host name is dropped.

    python src/vqlab/agents/gui_static/bench/make_jobs_snapshot.py [--n 40]
"""
import argparse
import datetime
import functools
import json
import pathlib
import re
import sys

from vqlab import config
from vqlab.agents import gui
from vqlab.util.fs import mount_point, roots_pattern

HERE = pathlib.Path(__file__).resolve().parent

HEAD = ('<!doctype html><html><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">')

_ROOTS = roots_pattern(("/private",))
# Where a path may start: a word start, after a short flag (-o/...), a host
# (host:/...), a list separator (A:/b, a,b) or `=`; never inside a word, a
# relative path (runs/tmp/a), or a <placeholder>/${VAR} prefix.
_START = r"(?:(?<=-\w)|(?<![\w.~/>}-]))"
# A URL is matched first and kept whole.
_URL = r"(?P<url>\b(?!file:)[a-z][\w+.-]*://\S+)"
# What ends an unquoted path.
_STOP = r"\s:),;\"'"
# A quoted absolute path under a shared root, to its closing quote (spaces
# and all): the quotes are kept, the path becomes its basename.
_QUOTED = re.compile(r"""(["'])(?:file://)?(?:/[^/"'\n]+)*?/""" + _ROOTS
                     + r"""/[^"'\n]*/([^/"'\n]+)\1""")
# An unquoted one: may carry file:// and leading segments (a system prefix
# before a root, /var/home/...) and runs to the first stop character.
_UNQUOTED = re.compile(_URL + "|" + _START + rf"(?:file://)?(?:/[^/{_STOP}]+)*?/"
                       + _ROOTS + rf"/[^{_STOP}]*/(?P<base>[^/{_STOP}]+)")


def local_roots() -> list[pathlib.Path]:
    """This machine's configured storage roots, the volumes they sit on and
    home: the prefixes scrub replaces literally, so a volume or folder name
    with spaces is still reduced (and so is any other path on that volume)."""
    roots = [config.scratch(), config.models(), config.teachers(), *config.fit_store()]
    mounts = [pathlib.Path(m) for m in map(mount_point, roots) if m]
    return [*roots, *mounts, pathlib.Path.home()]


def _stand_in(root: pathlib.Path) -> str:
    """What a bare root becomes: `~` for home, `<volume>` for a mount point
    (its name is the machine's), else its own last name."""
    if root == pathlib.Path.home():
        return "~"
    return "<volume>" if mount_point(root) == str(root) else root.name


def _literal(root: pathlib.Path) -> re.Pattern:
    """`root` as a prefix, at a path start, followed by the rest of its path
    up to the first stop character; a URL is matched first and kept."""
    return re.compile(_URL + "|" + _START + r"(?:file://)?" + re.escape(str(root))
                      + rf"(?=[/{_STOP}]|$)(?P<rest>(?:/[^{_STOP}]*)?)")


def _reduce(m: re.Match, stand_in: str) -> str:
    if m["url"]:
        return m["url"]
    parts = [p for p in m["rest"].split("/") if p]
    return parts[-1] if parts else stand_in


def scrub(text: str, roots: list[pathlib.Path] | None = None) -> str:
    """`text` with every local absolute path reduced to its basename (a bare
    root to a stand-in), in three passes: the configured root prefixes
    literally (space-proof), quoted paths to their closing quote, then
    unquoted paths."""
    for root in sorted(local_roots() if roots is None else roots,
                       key=lambda r: -len(str(r))):
        text = _literal(root).sub(functools.partial(_reduce, stand_in=_stand_in(root)), text)
    text = _QUOTED.sub(r"\1\2\1", text)
    return _UNQUOTED.sub(lambda m: m["url"] or m["base"], text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    n = ap.parse_args().n
    runs = gui.queues_snapshot(n)
    roots = local_roots()
    for r in runs:
        r.pop("host", None)
        if r.get("source"):
            r["source"] = pathlib.PurePath(r["source"]).name
        for st in r["steps"]:
            for k in ("reasons", "warnings", "tail"):
                st[k] = [scrub(x, roots) for x in st.get(k) or []]
            if st.get("cmd"):
                st["cmd"] = scrub(st["cmd"], roots)
    gpu = None
    try:
        import importlib
        g = importlib.import_module("vqlab.agents.mcp.tools_runs").t_gpu_state()
        h = g.get("lease_holder")
        by = (h.get("holder") or scrub(h.get("cmd") or "", roots) or "unknown") if h else None
        gpu = {"held": bool(h), "by": by}
    except Exception:
        pass
    snap = {"snapshot": datetime.datetime.now().isoformat(timespec="seconds"), "gpu": gpu, "queues": runs}
    (HERE / "jobs.json").write_text(json.dumps(snap, indent=1) + "\n")
    html = (HERE / "bench.html").read_text()
    line = "const JOBS_SNAPSHOT=" + json.dumps(snap, separators=(",", ":")) + ";"
    html, k = re.subn(r"^const JOBS_SNAPSHOT=.*;$", lambda m: line, html, flags=re.M)
    if not k:
        sys.exit("bench.html has no `const JOBS_SNAPSHOT=...;` line")
    (HERE / "bench.html").write_text(html)
    (HERE.parent / "index.html").write_text(HEAD + html)
    print(f"{len(runs)} queues -> jobs.json, bench.html, ../index.html")


if __name__ == "__main__":
    main()
