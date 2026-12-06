"""Queue steps: the schema, the arguments a step really runs with (its
preflight version included), and the checks made before it may run.

A step names a vqlab command by NAME (`cmd`, resolved through
vqlab.commands) or a repo script by path (`script`); nothing here imports a
tool module. See queue/runner.py's docstring for the queue file format.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import shutil
import sys

from vqlab import commands as _commands
from vqlab import config as _config
from vqlab.gate import pin as pinmod
from vqlab.util.clock import slug
from vqlab.util.fs import GIB, roots_pattern

SCORING = {"score", "kl", "kl-ladder", "kl-pair", "tasks", "decode-timeline",
           "decode-ladder", "active-bytes"}
# Flags whose value is an OUTPUT path: it need not exist yet, its parent must.
OUT_FLAGS = {"--out", "--out-dir", "--output", "-o", "--per-pos-dir",
             "--parts", "--parts-dir", "--out-parts", "--save", "--log", "--json-out", "--cache-out",
             "--kl-per-position", "--per-position", "--keep-dir"}
# ...except where a command READS that flag: kl-pair pairs the per-position
# arrays two earlier kl-ladder runs wrote, so its --per-pos-dir must exist.
INPUT_FLAGS = {"kl-pair": {"--per-pos-dir"}}
_PATHLIKE = re.compile(r"""["'](/""" + roots_pattern(("/opt", "/private")) + r"""/[^"'\n]+|(?:src|scripts|research|families)/[^"'\s\n]+)["']""")
GPU_FREE = _commands.mcp_gpu_free()
PREFLIGHT_MARGIN = 10 << 30        # never take scratch below this (the step itself is sized separately)


def out_flags(cmd: str | None = None) -> set[str]:
    """The flags whose value is an output path for command `cmd`."""
    return OUT_FLAGS - INPUT_FLAGS.get(cmd, set())


# ------------------------------------------------------------------ schema
def _owns_env(k: str) -> bool:
    """True if the runner owns env key `k`: it sets this into every step's
    environment (PYTHONPATH, the preflight-outs variable, VQLAB_QUEUE*)."""
    return (k == "PYTHONPATH" or k.startswith("VQLAB_QUEUE")
            or k == _config.PREFLIGHT_OUTS_ENV)


def _env_problems(tag: str, env) -> list[str]:
    """Validation for a step's declared `env`, tagged `tag`: a mapping of
    string keys to string values, none of which the runner owns."""
    if env is None or env == {}:
        return []
    if not isinstance(env, dict):
        return [f"{tag}: env must be a mapping of string keys to string values"]
    errs = []
    for k, v in env.items():
        if not isinstance(k, str):
            errs.append(f"{tag}: env key must be a string, got {k!r}")
        elif not isinstance(v, str):
            errs.append(f"{tag}: env value for {k!r} must be a string, got {v!r}")
        elif _owns_env(k):
            errs.append(f"{tag}: env key {k!r} is set by the runner, not a step")
    return errs


def _preflight_shape(st: dict):
    """A step's preflight block without its `env` (an env override, not a
    shape: a block may carry both a shape key and an env); None when the step
    has no block, the block itself when it is not a dict (validate says so)."""
    pf = st.get("preflight")
    return {k: v for k, v in pf.items() if k != "env"} if isinstance(pf, dict) else pf


def _preflight_problem(st) -> str | None:
    pf = _preflight_shape(st)
    if pf is None:
        return None             # no block: valid here; `--preflight` refuses it (preflight_args)
    pfk = [k for k in pf if k != "writes_gib"] if isinstance(pf, dict) else []
    if not (isinstance(pf, dict) and len(pfk) == 1
            and pfk[0] in ("args", "append", "skip", "full")
            and ("writes_gib" not in pf or "skip" not in pf)):
        return ("preflight must be one of {args}, {append}, {skip}, {full}; "
                "writes_gib may be added to any of them but skip")
    if pf and (pf.get("append") == [] or pf.get("args") == st.get("args")):
        # a "preflight" identical to the real step is a full-size run
        # into scratch (2026-09-27: two stream-converts left 201 GiB in
        # queue-preflight/ and filled the scratch volume). Say so explicitly.
        return ("preflight is identical to the real step; give a small "
                "real version, or {\"full\": \"why\"} to run it full-size "
                "on purpose, or {\"skip\": \"why\"}")
    return None


def validate(q) -> list[str]:
    """Problems with a queue file (empty: valid). Normalizes each `cmd` to
    its flat name in place."""
    errs = []
    if not isinstance(q.get("steps"), list) or not q["steps"]:
        return ["queue has no steps"]
    names = set()
    for i, st in enumerate(q["steps"]):
        tag = f"step {i} ({st.get('name', '?')})"
        if not st.get("name"):
            errs.append(f"{tag}: no name")
        elif st["name"] in names:
            errs.append(f"{tag}: duplicate name")
        names.add(st.get("name"))
        if bool(st.get("cmd")) == bool(st.get("script")):
            errs.append(f"{tag}: give exactly one of cmd / script")
        if isinstance(st.get("cmd"), str) and st["cmd"]:
            # `fit moe` and `fit-moe` are one command; the queue (SCORING,
            # GPU_FREE, RESUMABLE, the saved queue.json) speaks the flat name
            flat, extra = _commands.resolve(st["cmd"].split())
            if flat is None or extra:
                errs.append(f"{tag}: unknown command {st['cmd']!r}")
            else:
                st["cmd"] = flat
        if st.get("cmd") == "publish":
            errs.append(f"{tag}: publish is a human action, never queued")
        if st.get("on_fail", "stop") not in ("stop", "continue"):
            errs.append(f"{tag}: on_fail must be stop or continue")
        why = _preflight_problem(st)
        if why:
            errs.append(f"{tag}: {why}")
        errs += _env_problems(tag, st.get("env"))
        # a preflight may override the step's env; its own `env` is validated
        # against the same rules (a preflight may not set what the runner owns)
        pf = st.get("preflight")
        if isinstance(pf, dict):
            errs += _env_problems(f"{tag}: preflight", pf.get("env"))
    return errs + _after_problems(q)


def _after_problems(q) -> list[str]:
    """The queue-level `after` / `after_timeout_s` fields (queue/after.py)."""
    errs = []
    after = q.get("after", [])
    if not (isinstance(after, list) and all(isinstance(a, str) and a for a in after)):
        errs.append("after must be a list of queue dirs or queue names")
    elif any("/" in a and not _config.expand(a).startswith("/") for a in after):
        errs.append("after: a queue dir must be an absolute path (a name needs no slash)")
    t = q.get("after_timeout_s")
    if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float)) or t <= 0):
        errs.append("after_timeout_s must be a positive number of seconds (absent: unbounded)")
    return errs


def needs_gpu(st) -> bool:
    return not (st.get("cmd") in GPU_FREE or st.get("gpu") is False)


def retries(st, preflight) -> int:
    if preflight:          # a small run that fails says so at once; a retry hides nothing
        return 0
    n = st.get("retries")
    if n is None:
        n = _commands.DEFAULT_RETRIES if st.get("cmd") in _commands.RESUMABLE else 0
    return n


def expect(st, tree: pathlib.Path, preflight) -> dict:
    """What step_verdict demands of the step's output."""
    exp = dict(st.get("expect") or {"stdout_nonempty": True})
    if preflight:
        # a preflight is a SMALL run: it proves the step runs and says
        # something, not that it produced the full run's lines/files
        exp = {"stdout_nonempty": True,
               **({"allow_traceback": True} if exp.get("allow_traceback") else {})}
    files = [_config.expand(str(f)) for f in exp.get("files", ())]
    exp["files"] = [str(f if pathlib.Path(f).is_absolute() else tree / f)
                    for f in files] if not preflight else []
    return exp


# ------------------------------------------------------------------ paths
_NAMED = re.compile(r"^[\w.+-]+=(?=[/.~]|src/|scripts/)")


# flags whose value is PATH:NAME (kl-snapshots --ref-per-pos DIR:NAME, score kl
# --tuned RUN[:STEP], train --init-from RUN[:STEP] and --skip-seen-from
# RUN[:STEP],...): only there is a trailing `:NAME` not part of the path,
# which elsewhere may hold a colon of its own
SUFFIX_NAMED_FLAGS = frozenset({"--ref-per-pos", "--tuned", "--init-from", "--skip-seen-from"})
# flags whose value is a comma list of such values (train --skip-seen-from)
LIST_FLAGS = frozenset({"--skip-seen-from"})
_SUFFIX_NAMED = re.compile(r"(?<=[^/:]):[\w.+-]+$")


def strip_name(v):
    """`prose=/path` -> `/path` (kl-ladder --cache, --rung; kl-pair)."""
    return _NAMED.sub("", v, count=1)


def bare_path(v: str, flag: str | None = None) -> str:
    """A path argument without its name: `strip_name`, then, for the value
    of a flag in SUFFIX_NAMED_FLAGS, a trailing `/path:name` -> `/path`."""
    v = strip_name(v)
    return _SUFFIX_NAMED.sub("", v, count=1) if flag in SUFFIX_NAMED_FLAGS else v


def bare_paths(v: str, flag: str | None = None) -> list[str]:
    """Every path a flag's value names (a value holding a `/`, not a URL):
    one `bare_path`, or for a flag in LIST_FLAGS each comma-separated item's."""
    items = v.split(",") if flag in LIST_FLAGS else [v]
    return [p for p in (bare_path(i, flag) for i in items if i)
            if "/" in p and not p.startswith(("http:", "https:"))]


def path_args(args, cmd: str | None = None):
    """(inputs, outputs) among a step's args: values that look like paths.
    A flag owns only the one value after it: `--flag=value` owns none, and
    the next non-flag value is positional, never the flag's."""
    outf = out_flags(cmd)
    ins, outs = [], []
    prev = None
    for a in args:
        if a.startswith("-"):
            flag, eq, v = a.partition("=")
            prev = None if eq else flag
            if eq:
                (outs if flag in outf else ins).extend(bare_paths(v, flag))
            continue
        (outs if prev in outf else ins).extend(bare_paths(a, prev))
        prev = None
    return ins, outs


def input_bytes(args, tree):
    """Rough size a full-size step writes: the safetensors of the input dirs
    it names (a convert / build writes about what it reads)."""
    n = 0
    for p in path_args(args)[0]:
        pp = pathlib.Path(p) if pathlib.Path(p).is_absolute() else tree / p
        if pp.is_dir():
            n += sum(os.path.getsize(os.path.realpath(f)) for f in pp.glob("*.safetensors"))
    return n


def make_out_parents(args, tree: pathlib.Path, cmd: str | None = None):
    """A declared output's parent is created, not demanded: preflight
    redirects outputs into dirs it makes itself, so it can never catch a
    missing parent (2026-09-28: reselect_kl/ did not exist, and the queue
    failed after 72 min of applies)."""
    for o_ in path_args(args, cmd)[1]:
        op = pathlib.Path(o_) if pathlib.Path(o_).is_absolute() else tree / o_
        op.parent.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ checks
def _script_literals(st, tree: pathlib.Path, exists) -> list[str]:
    sp = tree / st["script"]
    if not sp.is_file():
        return [f"script not in the pinned tree: {st['script']}"]
    probs = []
    for lit in sorted(set(_PATHLIKE.findall(sp.read_text(errors="replace")))):
        if "{" in lit or "*" in lit:
            continue                       # a template, not a path
        if not exists(lit) and not pathlib.Path(lit).parent.exists():
            probs.append(f"{st['script']} names a path that does not exist: {lit}")
    return probs


def static_check(st, tree: pathlib.Path, args) -> list[str]:
    """Every input path a step names must exist IN THE PINNED TREE (or be
    absolute and exist). The night-4 miss was a DATA path inside a script, so
    a by-path script's string literals are checked too."""
    probs = []
    ins, outs = path_args(args, st.get("cmd"))

    def exists(p):
        pp = pathlib.Path(p)
        return (pp if pp.is_absolute() else tree / pp).exists()

    for p in ins:
        if not exists(p):
            probs.append(f"input path does not exist: {p}")
    for p in outs:
        pp = pathlib.Path(p)
        par = (pp if pp.is_absolute() else tree / pp).parent
        if not par.exists():
            probs.append(f"output's parent dir does not exist: {p}")
    if st.get("script"):
        probs += _script_literals(st, tree, exists)
    return probs


def pin_check(st, args) -> tuple[list[str], list[str]]:
    """(refusals, warnings) for the artifact dirs a scoring step names."""
    if st.get("cmd") not in SCORING:
        return [], []
    ref, warn = [], []
    for a in path_args(args, st.get("cmd"))[0]:
        d = pathlib.Path(a)
        if d.is_dir() and (d / "config.json").exists():
            ok, msg = pinmod.check_pin(d)
            if not ok:
                ref.append(msg)
            elif msg:
                warn.append(msg)
            elif not (d / pinmod.MARKER).exists():
                warn.append(f"NOTE {d}: not a pin (AGENTS.md: pin, then smoke, then measure)")
    return ref, warn


# ------------------------------------------------------------------ preflight


def earlier_output(path: str, outs) -> str | None:
    """The output of an EARLIER step that `path` is or lies under (the
    longest match among `outs`, real output paths without a trailing `/`),
    else None: such an input is made by the queue itself, so it need not
    exist before the queue runs."""
    for real in sorted(outs, key=len, reverse=True):
        if path == real or path.startswith(real + "/"):
            return real
    return None


def redirect_outs(args, pfdir: pathlib.Path, outmap: dict, cmd: str | None = None):
    """Preflight: send every output-flag value under pfdir (recording
    real -> preflight in outmap), and point any arg naming an EARLIER step's
    real output at that step's preflight output."""
    outf = out_flags(cmd)
    res, prev = [], None
    for a in args:
        if a.startswith("-"):
            flag, eq, val = a.partition("=")
            if eq and flag in outf:
                new = str(pfdir / pathlib.Path(val).name)
                outmap[val.rstrip("/")] = new
                a = f"{flag}={new}"
            prev = flag if not eq else None
            res.append(a)
            continue
        if prev in outf:
            new = str(pfdir / pathlib.Path(a).name)
            outmap[a.rstrip("/")] = new
            a = new
        else:
            name = a[: len(a) - len(strip_name(a))]
            path = a[len(name):]
            real = earlier_output(path, outmap)
            if real is not None:
                a = name + outmap[real] + path[len(real):]
        res.append(a)
        prev = None
    return res


def preflight_args(st, args, state, outmap) -> tuple[list[str] | None, dict | None]:
    """(args, None) to run the step's preflight version, or (None, verdict)
    when it must not run: no preflight block, skipped, or too little scratch."""
    pf = _preflight_shape(st)
    if pf is None:
        return None, {"verdict": "fail", "reasons": [
            "no preflight defined: add preflight.args / preflight.append (a small REAL "
            "run: first cell, one module, a few tokens) or preflight.skip with a reason"]}
    if "skip" in pf:
        return None, {"verdict": "skipped", "reasons": [f"preflight skipped: {pf['skip']}"]}
    if "args" in pf:
        args = [_config.expand(str(a)) for a in pf["args"]]
    elif "append" in pf:
        args = args + [_config.expand(str(a)) for a in pf["append"]]
    pfdir = _config.preflight_dir() / pathlib.Path(state["qdir"]).name / slug(st["name"])
    pfdir.mkdir(parents=True, exist_ok=True)
    args = redirect_outs(args, pfdir, outmap if outmap is not None else {}, st.get("cmd"))
    need = preflight_writes(st, args, state.get("tree"), preflight=True)
    free = shutil.disk_usage(pfdir).free
    if free - need < PREFLIGHT_MARGIN:
        return None, {"verdict": "fail", "reasons": [
            f"not enough scratch for this preflight on {pfdir}: {free / GIB:.0f} GiB "
            f"free, full-size step may write ~{need / GIB:.0f} GiB, margin "
            f"{PREFLIGHT_MARGIN / GIB:.0f} GiB"]}
    return args, None


def preflight_writes(st, args, tree, preflight: bool) -> int:
    """Bytes a step writes to scratch: its preflight block's writes_gib when
    stated; else a preflight run that is not full-size writes little and is
    not measured (0); else the full-size step's input size (input_bytes).
    `args` are the args that run: the preflight's for a preflight."""
    pf = st.get("preflight") or {}
    if "writes_gib" in pf:
        return int(float(pf["writes_gib"]) * GIB)
    if preflight and "full" not in pf:
        return 0
    return input_bytes(args, pathlib.Path(tree))


# ------------------------------------------------------------------ launch
def argv(q, st, args, tree):
    """The command line a step runs: a command BY NAME through vqlab.cli,
    or a repo script from the pinned tree."""
    py = st.get("python") or q.get("python") or sys.executable
    if st.get("cmd"):
        return [py, "-m", "vqlab.cli", st["cmd"], *args]
    return [py, str(tree / st["script"]), *args]


def preflight_outs(args, outmap: dict) -> dict[str, str]:
    """{preflight output: real output} for the outputs this step's
    preflight `args` were redirected to (`redirect_outs` filled `outmap`)."""
    named = {a.partition("=")[2] if a.startswith("-") else a for a in args}
    return {new: real for real, new in outmap.items() if new in named}


def applied_env(st, pfenv=None) -> dict[str, str]:
    """The step-declared env map a run applies: the preflight's own (`pfenv`)
    when it has one, else the step's. Recorded in `cmd` and the verdict."""
    return dict((pfenv if pfenv is not None else st.get("env")) or {})


def cmd_text(argv: list[str], applied: dict[str, str]) -> str:
    """The `cmd` file body: one `KEY=value` line per applied env entry, then
    the quoted command."""
    lines = [f"{k}={shlex.quote(v)}" for k, v in applied.items()]
    return "\n".join([*lines, " ".join(shlex.quote(a) for a in argv)]) + "\n"


def env(st, state, outs: dict[str, str] | None = None, *, pfenv=None):
    """The environment a step (or its preflight) runs with. A preflight's map
    is `pfenv` when the step declares `preflight.env`, else the step's own
    `st["env"]` — so a preflight inherits its step's env unless it sets its
    own. The chosen map is applied first (so a step may set e.g.
    VQLAB_PREFILL_CHUNK), then the runner's keys, which always win (PYTHONPATH,
    the preflight-outs variable, and VQLAB_QUEUE*). `outs` is the preflight's
    `preflight_outs` (read back by config.preflight_real_out)."""
    e = dict(os.environ)
    e.update(applied_env(st, pfenv))
    e.pop(_config.PREFLIGHT_OUTS_ENV, None)
    if outs:
        e[_config.PREFLIGHT_OUTS_ENV] = json.dumps(outs)
    tree = state["tree"]
    src = pathlib.Path(tree) if state.get("installed") else pathlib.Path(tree) / "src"
    e["PYTHONPATH"] = str(src) + (
        os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    e.setdefault("PYTHONPYCACHEPREFIX", str(_config.pycache_dir()))
    e.setdefault("VQLAB_FAMILIES_DIR", str(_config.families_dir()))
    e["VQLAB_QUEUE"] = state["qdir"]
    e["VQLAB_QUEUE_COMMIT"] = state["commit"]
    return e
