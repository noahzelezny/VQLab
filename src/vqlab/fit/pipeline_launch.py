"""Start a pipelined `fit distill train` across machines: mlx.launch's
hostfile built from vqlab.config's [boxes], one rank per stage, in stage
order, over the ring backend (TCP; smokes) or JACCL (RDMA over
Thunderbolt; the training runs).

    vqlab fit distill launch --boxes NAME,NAME [--backend ring|jaccl] [--dry-run] \\
        -- <train args>

Each named box needs, in its [boxes.NAME] table:
  ssh    what mlx.launch connects to;
  ips    the address(es) the ranks reach it at (a list), else the `ssh`
         host itself when that is an address. Ring talks over them; JACCL
         takes the first box's first address as its coordinator;
  rdma   JACCL only: {OTHER_NAME = "rdma_enN", ...}, the RDMA device this
         box reaches each other named box through (`ibv_devices` lists
         them). Every pair of boxes in the run needs one, both ways.
The interpreter is the boxes' shared `python` (one path for all, since
mlx.launch takes one), else this process's own. Nothing here names a
machine: every value comes from the config. Every path in the train args
must resolve the same on every box (configured shared storage), since each
rank opens the artifact, the targets and its stage's sub-run under --out
itself.

The box this launch runs on (`config.this_box()`) is started without SSH:
its entry's `ssh` is LOCAL_SSH, the one value mlx.launch runs as a local
subprocess (it compares the host to "127.0.0.1" and ssh-es to anything
else, "localhost" and this machine's own name included, which fails where
that host key is not in known_hosts). Its `ips` and `rdma` are unchanged:
the backends connect over those, never over `ssh`.

mlx.launch gives every rank one working directory, one environment and one
command, so what differs per box rides in the hostfile instead. Each host
entry carries RANK_ENV_KEY, the environment its rank runs under (`rank_env`:
config.BOX_ENV = NAME and config.CONFIG_ENV = that box's own config file;
this machine's, the file this process reads), and RANK_SRC_KEY, the `src`
directory its vqlab is imported from (this checkout here; a remote box's
`repo` clone, which must be at this checkout's HEAD, and this checkout must
then have no uncommitted tracked changes, `check_clones`).
Every rank runs BOOT (`python -c`), a stdlib-only bootstrap that finds its
entry through HOSTFILE_ENV and MLX_RANK, applies the environment and the
path (exiting if that src holds no vqlab, rather than importing the box's
installed one), and only then imports and runs `vqlab.fit.distill`: so nothing reads
a config, and no vqlab is imported, before the rank is its own box's. A
remote box needs `repo`, `python` and `config` (config.RUN_KEYS, as a queue
box does). The shared --cwd need not exist there (mlx.launch reports it and
runs on), so give the train args absolute paths.
"""
from __future__ import annotations

import enum
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from vqlab import _layout, config
from vqlab.fit.vq_train import DistillError
from vqlab.queue.files import CloneError, clone_at_head, dirty

HOSTFILE_DIR = "pipeline-launch"     # under the scratch root: the hostfiles written
LOCAL_SSH = "127.0.0.1"              # the one host mlx.launch starts without ssh
HOSTFILE_ENV = "VQLAB_PIPELINE_HOSTFILE"   # set on every rank: the hostfile it was started from
RANK_ENV_KEY = "vqlab_env"           # a host entry's per-box environment (mlx.launch ignores it)
RANK_SRC_KEY = "vqlab_src"           # ...and the src dir its rank imports vqlab from
# every rank's program (`python -c BOOT train ...`): stdlib only, so the
# rank's environment and import path are its own box's before vqlab loads
BOOT = ("import json, os, runpy, sys; "
        f"e = json.load(open(os.environ[{HOSTFILE_ENV!r}]))['hosts'][int(os.environ['MLX_RANK'])]; "
        f"os.environ.update(e[{RANK_ENV_KEY!r}]); s = e[{RANK_SRC_KEY!r}]; "
        # a missing src would silently import the box's installed vqlab
        "os.path.isdir(os.path.join(s, 'vqlab')) or "
        "sys.exit(f\"rank {os.environ['MLX_RANK']}: no vqlab src at {s}\"); "
        "sys.path.insert(0, s); "
        "runpy.run_module('vqlab.fit.distill', run_name='__main__', alter_sys=True)")


class Backend(enum.StrEnum):
    """mx.distributed backends a pipelined run launches over."""
    RING = "ring"        # TCP over `ips`
    JACCL = "jaccl"      # RDMA over Thunderbolt, devices per peer from `rdma`


def hosts(names: Sequence[str], boxes: Mapping[str, dict],
          backend: Backend = Backend.RING, local: str | None = None) -> list[dict]:
    """mlx.launch's host entries for the boxes `names`, in rank order (rank
    r runs stage r): {"ssh", "ips"}, plus under JACCL "rdma", the device
    to each rank (None for itself). The box `local` (this machine) gets
    `ssh` LOCAL_SSH, so mlx.launch starts it without SSH. Refuses a box the
    config lacks, one without `ssh` or an address, and under JACCL a pair
    with no device."""
    if len(names) < 2:
        raise DistillError("a pipelined run needs two or more --boxes, one per stage")
    out = []
    for name in names:
        b = boxes.get(name)
        if b is None or not b.get("ssh"):
            raise DistillError(f"box {name!r} has no [boxes.{name}] ssh in "
                               f"{config.config_file()}")
        host = str(b["ssh"]).split("@")[-1]
        ips = list(b.get("ips") or ([host] if config.is_ip(host) else []))
        if not ips:
            raise DistillError(f"[boxes.{name}] needs `ips`, the address(es) the ranks "
                               f"reach it at (its ssh host {host!r} is a name)")
        entry = {"ssh": LOCAL_SSH if name == local else str(b["ssh"]), "ips": ips}
        if backend is Backend.JACCL:
            devices = b.get("rdma") or {}
            missing = [p for p in names if p != name and not devices.get(p)]
            if missing:
                raise DistillError(f"[boxes.{name}] rdma names no device for "
                                   f"{', '.join(missing)} (JACCL needs one per peer)")
            entry["rdma"] = [None if p == name else devices[p] for p in names]
        out.append(entry)
    return out


def rank_env(name: str, box: Mapping, local: str | None) -> dict[str, str]:
    """The environment box `name`'s rank runs under: config.BOX_ENV = name
    and config.CONFIG_ENV = the box's own `config` (this machine, when it
    names none: the file this process reads; a remote box always names one,
    `check_clones`)."""
    own = box.get("config") or (str(config.config_file()) if name == local else None)
    return {config.BOX_ENV: name, **({config.CONFIG_ENV: str(own)} if own else {})}


def rank_src(name: str, box: Mapping, local: str | None) -> str:
    """The src directory box `name`'s rank imports vqlab from: this
    checkout's here, the box's `repo` clone's elsewhere."""
    return str(_layout.SRC if name == local else Path(box["repo"]) / "src")


def check_clones(names: Sequence[str], boxes: Mapping[str, dict], local: str | None) -> None:
    """Refuse a remote box that does not name what its rank runs from
    (config.RUN_KEYS: `repo`, `python`, `config`), or whose `repo` clone (on
    shared storage, as a queue box's) this machine cannot read or is not at
    this repo's HEAD; and, when any box is remote, uncommitted tracked changes
    here (this rank would run them, the remote ranks run HEAD)."""
    for name in names:
        if name == local:
            continue
        missing = config.missing_keys(boxes[name])
        if missing:
            raise DistillError(f"[boxes.{name}] names no {', '.join(missing)}: its rank runs "
                               "its vqlab clone with its python under its config")
        try:
            clone_at_head(Path(boxes[name]["repo"]))
        except CloneError as e:
            raise DistillError(f"{name}: {e}; fast-forward it (`vqlab queue run --on {name}` "
                               "does)") from e
    if any(name != local for name in names) and dirty():
        raise DistillError("this checkout has uncommitted changes; the remote ranks run HEAD: "
                           "commit or stash first (or launch from a `vqlab pin` worktree)")


def interpreter(names: Sequence[str], boxes: Mapping[str, dict]) -> str:
    """The python every rank runs: the boxes' one `python`, else this
    process's (refused when the boxes name different ones)."""
    named = {boxes[n].get("python") for n in names} - {None}
    if len(named) > 1:
        raise DistillError(f"--boxes {','.join(names)} name different `python`s; "
                           f"mlx.launch starts every rank with one")
    return named.pop() if named else sys.executable


def mlx_launch() -> str:
    """mlx.launch beside this interpreter, else on PATH."""
    beside = Path(sys.executable).with_name("mlx.launch")
    found = str(beside) if beside.exists() else shutil.which("mlx.launch")
    if not found:
        raise DistillError("mlx.launch is not installed beside this interpreter "
                           "or on PATH")
    return found


def write_hostfile(names: Sequence[str], entries: list[dict], backend: Backend) -> Path:
    """The hostfile under the scratch root, named for its boxes and backend."""
    path = config.scratch() / HOSTFILE_DIR / f"{'-'.join(names)}.{backend}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"backend": str(backend), "hosts": entries}, indent=1))
    return path


def launch_argv(hostfile: Path, backend: Backend, python: str, cwd: Path,
                train_args: Sequence[str]) -> list[str]:
    """The mlx.launch command starting `fit distill train` on every host
    through BOOT, each rank told its hostfile."""
    return [mlx_launch(), "--backend", str(backend), "--hostfile", str(hostfile),
            "--python", python, "--cwd", str(cwd), "--env", f"{HOSTFILE_ENV}={hostfile}", "--",
            "-c", BOOT, "train", *train_args]


def flag_value(train_args: Sequence[str], flag: str) -> str | None:
    """`flag`'s value in the train args (`--flag V` or `--flag=V`), or None."""
    for i, arg in enumerate(train_args):
        if arg == flag and i + 1 < len(train_args):
            return train_args[i + 1]
        if arg.startswith(flag + "="):
            return arg[len(flag) + 1:]
    return None


def out_dir(train_args: Sequence[str]) -> str:
    """The run's --out in the train args (every rank writes its stage under
    it; the launch reads the stages' records for its exit)."""
    out = flag_value(train_args, "--out")
    if out is None:
        raise DistillError("give the train args --out RUN")
    return out


def command(names: Sequence[str], train_args: Sequence[str],
            backend: Backend = Backend.RING) -> list[str]:
    """Write the hostfile for the boxes `names` (rank order = stage order)
    -> the mlx.launch command that starts the run from this directory. The
    train args may start with `train` itself (the command adds it, so
    `-- train --out ...` and `-- --out ...` start the same run). Refuses
    train args without --pipeline-cut or --out, a remote box's clone at
    another commit, and a dirty checkout when any box is remote."""
    if train_args[:1] == ["train"]:
        train_args = train_args[1:]
    if flag_value(train_args, "--pipeline-cut") is None:
        raise DistillError("give the train args --pipeline-cut N[,N...] or auto")
    out_dir(train_args)
    boxes, local = config.boxes(), config.this_box()
    entries = hosts(names, boxes, backend, local=local)     # refuses an unknown box first
    check_clones(names, boxes, local)
    entries = [{**h, RANK_ENV_KEY: rank_env(n, boxes[n], local),
                RANK_SRC_KEY: rank_src(n, boxes[n], local)}
               for n, h in zip(names, entries, strict=True)]
    return launch_argv(write_hostfile(names, entries, backend), backend,
                       interpreter(names, boxes), Path.cwd(), train_args)
