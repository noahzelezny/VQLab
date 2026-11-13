"""Machine-local storage locations.

vqlab never hardcodes where artifacts live. Each location resolves, in
order, from:

1. its environment variable,
2. the ``[paths]`` table of the config file (``$VQLAB_CONFIG``, default
   ``~/.config/vqlab/config.toml``),
3. a default under the LAB FOLDER: ``lab`` (``$VQLAB_HOME``, ``[paths] lab``,
   default ``~/VQLab``), one visible folder holding ``models/``,
   ``scratch/``, ``fits/`` and ``records/``. bf16 teachers default to the
   models folder (most people keep one); set ``teachers`` to keep them apart,
   e.g. on another volume. A single-disk
   user sets nothing, or just ``lab``; a multi-disk setup overrides any
   location on its own.

A setup made before the lab folder existed keeps resolving where it did:
with no ``lab`` set, data already under ``~/.vqlab`` (and records under
``~/.local/share/vqlab``) stay the defaults.

Example config::

    [paths]
    lab       = "~/VQLab"                         # one folder for everything below
    scratch   = "/Volumes/Fast/vqlab-scratch"     # builds, pins, run outputs
    models    = "/Volumes/Fast/models"            # served artifacts
    teachers  = "/Volumes/Archive/teachers"       # bf16 teacher checkpoints
    fit_store = ["/Volumes/Archive/vqlab-fits"]   # first entry receives new fits
    roots     = ["/Volumes/Fast", "/Volumes/Archive"]  # where lookups may search
    gpu_lease = "/Volumes/Fast/gpu.lease"         # shared with other GPU tenants
    records   = "~/.local/share/vqlab"            # findings log, registry, families, notes

``records`` holds the state vqlab WRITES that is not an artifact: the
findings log, the artifact registry, family profiles, research notes and
queue records, each in a fixed subfolder (see `records()`). It never
defaults into the installed package or a checkout; a checkout user who
wants the old in-repo ``lab/`` sets ``records`` to it.

Large outputs belong on the volumes named here: `require_storage` refuses a
write path that is not under one of them.

Optional ``[card]`` table, read by `vqlab card` (see `card()`): a support /
contact block appended to every generated model card. Unset keys print
nothing; with no table the card has no support section::

    [card]
    sponsor_url = "https://github.com/sponsors/<you>"
    contact     = "you@example.com"          # email or URL
    blurb       = "One paragraph shown above the links."
    contract    = "One line on paid work you take, if any."

Optional ``[alerts]`` table, read by the queue runner and the run
supervisor (see `alert_command()`): a command run when a step PAUSES for
memory or FAILS, given the step's name and a short report (the reason and
the processes holding the most memory) as its two last arguments. Unset:
nothing runs. Its exit status is ignored; it gets 30 s::

    [alerts]
    command = "/path/to/notify.sh"           # e.g. a push notification or a bell

Optional ``[hub]`` table, read by `hub_owner()`: the Hugging Face owner an
artifact directory without an ``owner--`` prefix publishes under. No
default; a command that needs it and finds none refuses::

    [hub]
    owner = "<your-hf-user-or-org>"          # $VQLAB_HUB_OWNER overrides
"""
from __future__ import annotations

import functools
import ipaddress
import json
import os
import pathlib
import re
import shlex
import socket
import tomllib

from vqlab import _layout

# Small per-user state (run log, reservations). Large data defaults to lab().
HOME = pathlib.Path.home() / ".vqlab"
LAB_DEFAULT = pathlib.Path.home() / "VQLab"
_XDG_RECORDS = pathlib.Path(os.environ.get("XDG_DATA_HOME")
                            or pathlib.Path.home() / ".local" / "share") / "vqlab"

_ENV = {
    "lab": "VQLAB_HOME",
    "scratch": "VQLAB_SCRATCH",
    "models": "VQLAB_MODELS_DIR",
    "teachers": "VQLAB_TEACHERS_DIR",
    "fit_store": "VQLAB_FIT_STORE",
    "roots": "VQLAB_ROOTS",
    "gpu_lease": "VQLAB_GPU_LEASE",
    "records": "VQLAB_RECORDS",
}
# subfolder of the lab folder each location defaults to
_SUB = {"scratch": "scratch", "models": "models", "teachers": "teachers",
        "fit_store": "fits", "gpu_lease": "gpu.lease", "records": "records"}


def _legacy_home_used() -> bool:
    """Data from before the lab folder: any of ~/.vqlab/{scratch,models,teachers,fits}."""
    return any((HOME / d).is_dir() and any((HOME / d).iterdir())
               for d in ("scratch", "models", "teachers", "fits"))


def _default(key: str) -> pathlib.Path:
    """Where `key` lives when nothing sets it. An install from before the lab
    folder (no `lab` set, data under ~/.vqlab or ~/.local/share/vqlab) keeps
    resolving there; otherwise everything goes under lab(), with bf16
    teachers sharing the models folder."""
    legacy = not _raw("lab") and _legacy_home_used()
    if key == "records":
        return _XDG_RECORDS if not _raw("lab") and _XDG_RECORDS.is_dir() else lab() / "records"
    if legacy:
        return HOME / _SUB[key]
    if key == "teachers":
        return models()
    return lab() / _SUB[key]


KEYS = ("lab", "scratch", "models", "teachers", "fit_store", "roots", "gpu_lease", "records")
# the environment that says which config file and which [boxes.NAME] a
# process runs under (`queue run --on` and `fit distill launch` set both on
# another box's process)
CONFIG_ENV = "VQLAB_CONFIG"
BOX_ENV = "VQLAB_BOX"
# what running vqlab on another box needs of its [boxes.NAME] table: a clone
# of this repo, the python that runs it and that box's own config file
RUN_KEYS = ("repo", "python", "config")
MULTI = ("fit_store", "roots")


def config_file() -> pathlib.Path:
    return pathlib.Path(os.environ.get(CONFIG_ENV)
                        or pathlib.Path.home() / ".config" / "vqlab" / "config.toml")


@functools.lru_cache(maxsize=None)
def _file_paths(path: str) -> dict:
    p = pathlib.Path(path)
    if not p.is_file():
        return {}
    with p.open("rb") as f:
        return tomllib.load(f).get("paths", {})


def _raw(key: str):
    env = os.environ.get(_ENV[key])
    if env:
        return env.split(os.pathsep) if key in ("fit_store", "roots") else env
    return _file_paths(str(config_file())).get(key)


def _one(key: str) -> pathlib.Path:
    v = _raw(key)
    return pathlib.Path(v).expanduser() if v else _default(key)


def _many(key: str) -> list[pathlib.Path]:
    v = _raw(key)
    if isinstance(v, str):
        v = [v]
    return [pathlib.Path(p).expanduser() for p in v if p] if v else []


@functools.lru_cache(maxsize=None)
def _file_table(path: str, table: str) -> dict:
    p = pathlib.Path(path)
    if not p.is_file():
        return {}
    with p.open("rb") as f:
        return tomllib.load(f).get(table, {})


def hub_owner() -> str | None:
    """The Hub owner for unprefixed artifact dirs: $VQLAB_HUB_OWNER, else
    [hub] owner; None when neither is set."""
    return (os.environ.get("VQLAB_HUB_OWNER")
            or _file_table(str(config_file()), "hub").get("owner") or None)


def card() -> dict:
    """The [card] table (sponsor_url, contact, blurb, contract); {} when unset."""
    return dict(_file_table(str(config_file()), "card"))


class RepoIdError(SystemExit):
    """A Hub repo id that cannot be formed or is malformed. A SystemExit
    like config's other refusals (the CLI prints it as is); api maps it to
    INVALID_ARG."""

    def __init__(self, why: str):
        super().__init__(f"REFUSED: {why}")


def check_repo(repo: str) -> str:
    """`repo` if it is a Hub repo id `owner/name` (both sides non-empty, no
    further `/`, no `--`, no blanks); RepoIdError otherwise."""
    owner, _, name = repo.partition("/")
    if not (owner and name) or "/" in name or "--" in repo or any(c.isspace() for c in repo):
        raise RepoIdError(f"{repo!r} is not a Hub repo id owner/name")
    return repo


def hub_repo(name: str, owner: str | None = None) -> str:
    """The Hub repo id `owner/title` for artifact directory `name`: `owner`
    when given, else the directory's own `owner--title` prefix (the Hub
    cache's naming), else hub_owner(). Refuses (RepoIdError) when none says,
    or when the result is not a valid owner/name."""
    prefix, sep, title = name.partition("--")
    if sep and not (prefix and title):
        raise RepoIdError(f"{name!r} is not owner--title: one side is empty")
    if not sep:
        title = name
    elif not owner:
        return check_repo(f"{prefix}/{title}")
    owner = owner or hub_owner()
    if not owner:
        raise RepoIdError(f"no Hub owner for {name!r}: name the directory owner--{name}, "
                        "or set [hub] owner in the vqlab config ($VQLAB_HUB_OWNER)")
    return check_repo(f"{owner}/{title}")


def alert_command() -> list[str]:
    """The [alerts] command as argv words ([] when unset)."""
    cmd = _file_table(str(config_file()), "alerts").get("command")
    return shlex.split(cmd) if cmd else []


def thermal() -> dict:
    """The [thermal] table (hot_c, cool_c, max_pause_s, poll_s); {} when unset.
    Each machine's config file carries its own, so limits are per box;
    core/box/thermal.Limits fills in the defaults and says why they are."""
    return dict(_file_table(str(config_file()), "thermal"))


def boxes() -> dict:
    """Other machines a queue may run on (`vqlab queue run --on NAME`).

        [boxes.peer]
        ssh       = "user@192.0.2.2"
        repo      = "/path/to/shared/vqlab-clone"   # a clone of THIS repo on shared storage
        python    = "/path/to/envs/exo/bin/python"
        config    = "/path/to/shared/peer-config.toml" # that box's own [paths]
        queue_dir = "/path/to/shared/queues-peer"    # shared, so this box can `queue wait` on it
        teachers  = "/path/to/local/teachers"     # optional: that box's LOCAL teacher copies
        models    = "/path/to/models"             # optional: that box's served-artifacts root
                                                    # (check-release --cluster-peer reads it)
        hostname  = "box-b"                         # optional: its short hostname, if
                                                    # neither NAME nor the ssh host
                                                    # (vision-smoke --knurlogic NAME needs it)
        ips       = ["192.0.2.2"]                   # optional: the address(es) a pipelined
                                                    # run's ranks reach it at (`fit distill
                                                    # launch`; default: the ssh host when it
                                                    # is an address)
        rdma      = {other = "rdma_en2"}            # optional, `launch --backend jaccl`: the
                                                    # RDMA device to each other box, by NAME

    `repo`, `python` and `config` (RUN_KEYS, `missing_keys`) are what
    running vqlab there takes: `queue run --on NAME` (also `queue_dir`) and
    `fit distill launch`, whose rank on that box imports vqlab from `repo`
    (at this repo's commit) under that box's `config`, set as $VQLAB_CONFIG
    with $VQLAB_BOX = NAME (CONFIG_ENV, BOX_ENV).
    `teachers` makes `teachers()` resolve to the box's local copy when
    running ON that box (see `this_box`), so minibase / fit-moe read local
    shards without hand-written paths (a local copy roughly halved a remote
    box's fit read contention over a network share, 2026-10-02). Teacher shards are shared
    by hard link with other tenants: never rewrite one in place.
    """
    return _file_table(str(config_file()), "boxes")


def missing_keys(box: dict, keys: tuple[str, ...] = RUN_KEYS) -> list[str]:
    """The `keys` a [boxes.NAME] table `box` leaves unset, in order."""
    return [k for k in keys if not box.get(k)]


def short_host() -> str:
    """This machine's short hostname, as recorded in queue state, reservations
    and the registry (case as the system reports it)."""
    return socket.gethostname().split(".")[0]


def is_this_host(name: str | None) -> bool:
    """Whether a recorded host NAME is this machine. Hostnames are
    case-insensitive, and records written before a rename of case stay ours."""
    return bool(name) and name.lower() == short_host().lower()


def this_box() -> str | None:
    """The [boxes.NAME] this process runs on: $VQLAB_BOX (`queue run --on`
    sets it on the remote), else the box whose NAME or `hostname` is this
    machine's short hostname, else None (this is the home box)."""
    return os.environ.get(BOX_ENV) or box_for_host(short_host())


def _box_keys(name: str, b: dict) -> set[str]:
    """Every lower-cased name box NAME answers to: NAME, its `hostname`, its
    `ssh` target, that target's host and the host's short name (the first
    label, as `short_host` records it: `u@box-b.local` answers to `box-b`)."""
    remote = str(b.get("ssh", "")).lower()
    host = remote.split("@")[-1]
    keys = {name.lower(), str(b.get("hostname", "")).lower(), remote, host}
    if not is_ip(host):                     # 192.0.2.2 has no short name
        keys.add(host.split(".")[0])
    return {k for k in keys if k}


def is_ip(host: str) -> bool:
    """Whether `host` is an IP address (bracketed IPv6 too), not a name."""
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True


def _box_named(*names: str) -> str | None:
    """The one [boxes.NAME] answering to any of NAMES (`_box_keys`), or None.
    Two boxes answering (a role NAME equal to another box's host) is a
    config error: refused, naming both, never resolved to the first."""
    want = {n.lower() for n in names if n}
    hits = [name for name, b in boxes().items() if want & _box_keys(name, b)]
    if len(hits) > 1:
        raise SystemExit(f"{' / '.join(sorted(want))} names more than one box in "
                         f"{config_file()}: {', '.join(hits)}; make their names and hosts distinct")
    return hits[0] if hits else None


def box_for_host(host: str | None) -> str | None:
    """The [boxes.NAME] that the short hostname `host` (as queue state
    records it) names: by NAME, `hostname` or `ssh` host (`_box_named`), or None."""
    return _box_named(host) if host else None


def box_teachers(name: str | None = None) -> pathlib.Path | None:
    """The `teachers` override of box NAME (default: this box), or None."""
    b = boxes().get(name if name is not None else (this_box() or ""))
    v = (b or {}).get("teachers")
    return pathlib.Path(v).expanduser() if v else None


def box_models(peer: str) -> str | None:
    """The `models` root of the [boxes.NAME] whose NAME, `ssh` or `hostname`
    is PEER (as given to --cluster-peer), or None. Returned as the string the
    config holds: it names a path on THAT box, so it is not expanded here."""
    name = _box_named(peer, peer.split("@")[-1])
    v = boxes()[name].get("models") if name else None
    return str(v) if v else None


def lab() -> pathlib.Path:
    """The lab folder every other location defaults under: $VQLAB_HOME,
    [paths] lab, else ~/VQLab."""
    v = _raw("lab")
    return pathlib.Path(v).expanduser() if v else LAB_DEFAULT


def scratch() -> pathlib.Path:
    """Builds, pins and run outputs."""
    return _one("scratch")


def preflight_dir() -> pathlib.Path:
    """Where queue preflights write: $VQLAB_PREFLIGHT_DIR, else
    <scratch>/queue-preflight. Their outputs are artifacts (a 1-module
    build, a pin), so they live on scratch storage."""
    env = os.environ.get("VQLAB_PREFLIGHT_DIR")
    return pathlib.Path(env) if env else scratch() / "queue-preflight"


# {preflight output: the real step's output} of the queue step running (set
# by queue/steps.env), so a tool can look beside where the real run writes
PREFLIGHT_OUTS_ENV = "VQLAB_PREFLIGHT_OUTS"


def preflight_real_out(path: str | os.PathLike) -> pathlib.Path | None:
    """The real step's output a queue preflight redirected `path` from, when
    this process runs as one; else None."""
    outs = json.loads(os.environ.get(PREFLIGHT_OUTS_ENV) or "{}")
    real = outs.get(str(path).rstrip("/"))
    return pathlib.Path(real) if real else None


def models() -> pathlib.Path:
    """Served (published or candidate) artifacts."""
    return _one("models")


def teachers() -> pathlib.Path:
    """bf16 teacher checkpoints: $VQLAB_TEACHERS_DIR, else this box's
    `[boxes.NAME] teachers` override (a local copy), else [paths]."""
    if not os.environ.get(_ENV["teachers"]):
        local = box_teachers()
        if local:
            return local
    return _one("teachers")


def fit_store() -> list[pathlib.Path]:
    """Fit archive roots; the first receives new fits."""
    return _many("fit_store") or [_default("fit_store")]


def gpu_lease() -> pathlib.Path:
    """Advisory lock file every GPU job on this machine takes."""
    return _one("gpu_lease")


def records() -> pathlib.Path:
    """User-written state that is not an artifact ($VQLAB_RECORDS, [paths]
    records, else <lab>/records; an existing ~/.local/share/vqlab is kept
    while no lab folder is set)."""
    return _one("records")


def findings_log() -> pathlib.Path:
    """The F-numbered findings log: $VQLAB_FINDINGS_LOG, else
    <records>/FINDINGS-LOG.md."""
    env = os.environ.get("VQLAB_FINDINGS_LOG")
    return pathlib.Path(env).expanduser() if env else records() / "FINDINGS-LOG.md"


def pycache_dir() -> pathlib.Path:
    """Where the runs vqlab launches (queue steps, MCP runs) write bytecode
    (PYTHONPYCACHEPREFIX): <scratch>/pycache, so a pinned code tree stays
    clean and nothing lands in the home folder."""
    return scratch() / "pycache"


def run_log() -> pathlib.Path:
    """The run log every `vqlab <cmd>` appends to (records/runlog.py):
    $VQLAB_LOG_DIR/runs.jsonl, else one already at ~/.vqlab/runs.jsonl (kept,
    so an install's history is not orphaned), else <records>/runs.jsonl."""
    env = os.environ.get("VQLAB_LOG_DIR")
    if env:
        return pathlib.Path(env).expanduser() / "runs.jsonl"
    legacy = HOME / "runs.jsonl"
    return legacy if legacy.is_file() else records() / "runs.jsonl"


def registry_dir() -> pathlib.Path:
    """Artifact registry (artifacts.jsonl, hub.jsonl): <records>/registry."""
    return records() / "registry"


def families_dir() -> pathlib.Path:
    """Family entries and teacher profiles: $VQLAB_FAMILIES_DIR, else
    <records>/families."""
    env = os.environ.get("VQLAB_FAMILIES_DIR")
    return pathlib.Path(env).expanduser() if env else records() / "families"


def checkout_families_dir() -> pathlib.Path:
    """The `families/` data checked in at the root of a source checkout
    (src/vqlab/config.py -> <checkout>/families). A checkout-only read: an
    installed package has no such directory and readers skip a missing one.
    families_dir() is the user's location; registries read both."""
    here = pathlib.Path(__file__).resolve()
    return here.parent.parent.parent / "families"


def family_dirs() -> list[pathlib.Path]:
    """Every folder teacher profiles and family entries are read from,
    checkout first, the user's overriding: what the family registry and the
    fit store both read (one list, so a profile counts everywhere or nowhere)."""
    return [checkout_families_dir(), families_dir()]


def research_dir() -> pathlib.Path:
    """Research notes, sweep plans, result tables: <records>/research."""
    return records() / "research"


def queues_dir() -> pathlib.Path:
    """Queue run records: $VQLAB_QUEUE_DIR, else <records>/queues."""
    env = os.environ.get("VQLAB_QUEUE_DIR")
    return pathlib.Path(env).expanduser() if env else records() / "queues"


def queue_files_dir() -> pathlib.Path:
    """Queue files the GUI offers to start (a compiled Recipe lands here):
    <records>/queue-files."""
    return records() / "queue-files"


# Where records lived before they moved under `records` (2026-10): a checkout's
# lab/FINDINGS-LOG.md and registry/*.jsonl, and ~/.vqlab/queues. Read only, to
# warn; nothing here moves or reads the data.
CHECKOUT = _layout.SRC.parent


def _is_checkout() -> bool:
    return (CHECKOUT / "pyproject.toml").is_file()


def legacy_findings_log() -> pathlib.Path | None:
    """A checkout's old lab/FINDINGS-LOG.md, when it exists and is not the
    log this config resolves to."""
    p = CHECKOUT / "lab" / "FINDINGS-LOG.md"
    if not (_is_checkout() and p.is_file()):
        return None
    try:
        if p.resolve() == findings_log().resolve():
            return None
    except OSError:
        pass
    return p


def legacy_records() -> list[dict]:
    """Old-location records that the current resolution no longer reads:
    [{what, path, fix}], only while `records` (and the per-kind override) is
    unset. Empty when nothing was left behind."""
    if source("records") != "default":
        return []
    out = []
    log = legacy_findings_log()
    if log and not os.environ.get("VQLAB_FINDINGS_LOG"):
        out.append({"what": "findings log", "path": str(log),
                    "fix": f"vqlab lab config set records {log.parent}   "
                           f"(or export VQLAB_FINDINGS_LOG={log})"})
    reg = CHECKOUT / "registry"
    if _is_checkout() and any(f.stat().st_size for f in reg.glob("*.jsonl")):
        out.append({"what": "artifact registry", "path": str(reg),
                    "fix": f"vqlab lab config set records <dir>, then copy {reg}/*.jsonl "
                           f"into <dir>/registry/ (default now {registry_dir()})"})
    q = pathlib.Path.home() / ".vqlab" / "queues"
    if not os.environ.get("VQLAB_QUEUE_DIR") and q.is_dir() and any(q.iterdir()):
        out.append({"what": "queue records", "path": str(q),
                    "fix": f"export VQLAB_QUEUE_DIR={q}"})
    return out


def legacy_warnings() -> list[str]:
    return [f"records moved: {r['what']} at {r['path']} is no longer read (records now "
            f"default to {records()}). To keep using it: {r['fix']}"
            for r in legacy_records()]


def source(key: str) -> str:
    """Where `key`'s value comes from: 'env', 'file' or 'default'."""
    if os.environ.get(_ENV[key]):
        return "env"
    return "file" if _file_paths(str(config_file())).get(key) else "default"


def roots() -> list[pathlib.Path]:
    """Where lookups (`where_is`, the MCP path guard) may search."""
    explicit = _many("roots")
    if explicit:
        return explicit
    seen, out = set(), []
    for p in (scratch(), models(), teachers(), *fit_store()):
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


_HF_SNAPSHOT = re.compile(r"/models--([^/]+)--([^/]+)/snapshots/([0-9a-f]+)")


def portable(path) -> str:
    """`path` as it should be RECORDED (profiles, build records): relative
    to a configured location (``<teachers>/X``, ``<models>/X``), or
    ``hf://org/name@rev`` for a Hugging Face cache snapshot, so records do
    not carry one machine's disk layout. Anything else stays absolute."""
    p = pathlib.Path(os.path.realpath(path))
    m = _HF_SNAPSHOT.search(str(p))
    if m:
        return f"hf://{m.group(1)}/{m.group(2)}@{m.group(3)[:12]}"
    for label, r in _labelled_roots():
        if r in p.parents:
            return f"<{label}>/{p.relative_to(r)}"
    return str(p)


def _labelled_roots() -> list[tuple[str, pathlib.Path]]:
    """[(label, realpath)] of the roots records name, most specific first.
    bf16 teachers that share the models folder (the default) are recorded
    as <models>: the label must say where a path lives, not what it holds,
    or setting teachers apart later would orphan every record."""
    roots = {"models": models(), "scratch": scratch()}
    if os.path.realpath(teachers()) != os.path.realpath(models()):
        roots["teachers"] = teachers()
    pairs = [(label, pathlib.Path(os.path.realpath(r))) for label, r in roots.items()]
    return sorted(pairs, key=lambda x: -len(str(x[1])))


CHECKOUT_LABEL = "<checkout>"


def checkout_dir() -> pathlib.Path | None:
    """The git checkout this package runs from, or None for a wheel install."""
    repo = _layout.SRC.parent
    return repo if (repo / ".git").exists() and (repo / "src" / "vqlab").is_dir() else None


def private_prefixes() -> list[tuple[str, str]]:
    """[(absolute prefix, placeholder)], longest prefix first: every local
    path that must not leave this machine in a record or a published file,
    and what a record writes instead. Both the configured spelling and its
    realpath are listed (a root may be a symlink)."""
    pairs = []
    co = checkout_dir()
    if co is not None:
        pairs.append((co, CHECKOUT_LABEL))
    pairs += [(models(), "<models>"), (scratch(), "<scratch>")]
    if os.path.realpath(teachers()) != os.path.realpath(models()):
        pairs.append((teachers(), "<teachers>"))   # shared with models: <models>
    pairs += [(p, "<fits>") for p in fit_store()]
    pairs += [(p, "<root>") for p in _many("roots")]
    pairs.append((pathlib.Path.home(), "~"))
    out, seen = [], set()
    for p, label in pairs:
        for s in (str(p), os.path.realpath(p)):
            s = s.rstrip("/")
            if s and s != "/" and s not in seen:
                seen.add(s)
                out.append((s, label))
    out.sort(key=lambda x: -len(x[0]))
    return out


def portable_text(s: str, prefixes=None) -> str:
    """Every absolute local path inside `s` (an argv element, a cwd, a
    ``--src=/x`` pair, a message) rewritten to its portable form: Hugging
    Face cache snapshots to ``hf://org/name@rev``, paths under configured
    roots to ``<models>/X`` etc., the checkout to ``<checkout>``, anything
    else under the home directory to ``~/X``. Text with no such path comes
    back unchanged (the same object)."""
    if "/" not in s:
        return s
    s2 = re.sub(r"/[^\s\"']*?/models--([^/\s\"']+)--([^/\s\"']+)/snapshots/([0-9a-f]{12})[0-9a-f]*",
                lambda m: f"hf://{m.group(1)}/{m.group(2)}@{m.group(3)}", s)
    for pre, label in (prefixes if prefixes is not None else private_prefixes()):
        s2 = re.sub(re.escape(pre) + r"(?=/|$|[\s\"',:;)\]])", lambda _m, lab=label: lab, s2)
    return s if s2 == s else s2


def portable_obj(o, prefixes=None):
    """`portable_text` applied to every string in a JSON-shaped value
    (dict keys and values, lists). Numbers, bools and None pass through."""
    prefixes = prefixes if prefixes is not None else private_prefixes()
    if isinstance(o, str):
        return portable_text(o, prefixes)
    if isinstance(o, dict):
        return {portable_obj(k, prefixes): portable_obj(v, prefixes) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [portable_obj(v, prefixes) for v in o]
    if isinstance(o, pathlib.PurePath):
        return portable_text(str(o), prefixes)
    return o


def resolve_recorded(path: str) -> str:
    """A path as a record holds it -> a local path to open: placeholders
    (``<models>/X``, ``<fits>/X``, ``<checkout>/X``, ``~/X``) are expanded on
    this box; an absolute path from an older record is returned as is."""
    if path.startswith("~/") or path == "~":
        return os.path.expanduser(path)
    if path.startswith(CHECKOUT_LABEL):
        co = checkout_dir()
        return str(co) + path[len(CHECKOUT_LABEL):] if co is not None else path
    if path.startswith("<fits>"):
        return str(fit_store()[0]) + path[len("<fits>"):]
    return expand(path)


_PLACEHOLDER = re.compile(r"(^|=)<(teachers|models|scratch)>(?=/|$)")


_HF_REF = re.compile(r"(^|=)hf://([^/@\s]+)/([^/@\s]+)@([0-9a-f]{7,})(?=/|$)")


def hf_cache() -> pathlib.Path:
    """The Hugging Face hub cache: $HF_HUB_CACHE, $HF_HOME/hub, the config
    file's [paths] hf_cache (a cache on a storage volume, where nothing in the
    environment points), else ~/.cache/huggingface/hub."""
    env = os.environ.get("HF_HUB_CACHE")
    if env:
        return pathlib.Path(env).expanduser()
    home = os.environ.get("HF_HOME")
    if home:
        return pathlib.Path(home).expanduser() / "hub"
    configured = _file_paths(str(config_file())).get("hf_cache")
    if configured:
        return pathlib.Path(configured).expanduser()
    return pathlib.Path.home() / ".cache" / "huggingface" / "hub"


def hf_snapshot(org: str, name: str, rev: str) -> pathlib.Path | None:
    """The cached snapshot folder `portable` recorded as hf://org/name@rev
    (rev is a commit prefix), or None when this machine does not hold it."""
    snaps = hf_cache() / f"models--{org}--{name}" / "snapshots"
    hits = sorted(snaps.glob(f"{rev}*")) if snaps.is_dir() else []
    return hits[0] if len(hits) == 1 else None


def expand(arg: str, box: str | None = None) -> str:
    """``<teachers>/X`` (the form `portable` records) -> this box's teachers
    root + /X; likewise ``<models>`` and ``<scratch>``; ``hf://org/name@rev``
    -> this machine's cached snapshot (left as is when it holds none). Also after an ``=``
    (``--src=<teachers>/X``, ``prose=<scratch>/c``). `vqlab <cmd>` applies it
    to every argument, so a queue step naming ``<teachers>/DeepSeek-V4`` reads
    that box's local copy on a box with a `teachers` override and the shared [paths] teachers elsewhere. `box` resolves for
    another box ([boxes.NAME] teachers, else this config's [paths])."""
    def sub(m):
        key = m.group(2)
        if key == "teachers" and box is not None:
            root = box_teachers(box) or _one("teachers")
        else:
            root = {"teachers": teachers, "models": models, "scratch": scratch}[key]()
        return m.group(1) + str(root)
    def hf(m):
        snap = hf_snapshot(m.group(2), m.group(3), m.group(4))
        return m.group(1) + str(snap) if snap else m.group(0)
    return _HF_REF.sub(hf, _PLACEHOLDER.sub(sub, arg, count=1), count=1)


def existing(p: pathlib.Path) -> pathlib.Path | None:
    """`p`, or its nearest ancestor that exists; None when none does."""
    while not p.exists() and p != p.parent:
        p = p.parent
    return p if p.exists() else None


def free_bytes(path) -> int | None:
    """Free bytes on the volume that holds `path` (or its nearest existing
    ancestor); None when nothing on the way up exists."""
    import shutil
    e = existing(pathlib.Path(path).expanduser())
    try:
        return shutil.disk_usage(e).free if e else None
    except OSError:
        return None


# room every writer leaves on its volume beyond its own estimate
FREE_MARGIN_GIB = 5.0


def free_when_short(path, need_bytes: int,
                   margin_gib: float = FREE_MARGIN_GIB) -> int | None:
    """The free bytes on `path`'s volume when they cannot hold `need_bytes`
    plus `margin_gib`, else None. VQLAB_SKIP_DISK_CHECK=1 never falls short
    (you know the estimate is wrong)."""
    if os.environ.get("VQLAB_SKIP_DISK_CHECK") == "1":
        return None
    free = free_bytes(path) or 0
    return free if need_bytes + margin_gib * 2**30 > free else None


def require_free(path, need_bytes: int, what: str,
                 margin_gib: float = FREE_MARGIN_GIB) -> None:
    """Refuse a writer BEFORE it starts when its output volume cannot hold it.
    `need_bytes` is the writer's own estimate of what it still has to write;
    a run that would die hours in at 0 bytes free is refused in a second."""
    free = free_when_short(path, need_bytes, margin_gib)
    if free is not None:
        raise SystemExit(f"REFUSED ({what}): {path} needs ~{need_bytes / 2**30:.1f} GiB "
                         f"+ {margin_gib:g} GiB margin, only {free / 2**30:.1f} GiB free "
                         f"(VQLAB_SKIP_DISK_CHECK=1 overrides)")


def require_storage(path) -> pathlib.Path:
    """Refuse a large-output path outside the configured storage."""
    rp = pathlib.Path(os.path.realpath(path))
    allowed = [pathlib.Path(os.path.realpath(r)) for r in (*roots(), scratch())]
    if not any(rp == a or a in rp.parents for a in allowed):
        raise SystemExit(f"REFUSED: {path} is outside the configured storage "
                         f"({', '.join(map(str, allowed))}); see `vqlab.config`")
    return rp
