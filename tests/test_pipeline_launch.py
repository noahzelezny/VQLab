"""fit/pipeline_launch.py: the hostfile from [boxes] (fake config values
only) for the ring and JACCL backends, the interpreter every rank runs, and
the mlx.launch command, each rank's own environment and the clones the
remote ranks import."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vqlab import _layout, config
from vqlab.fit import pipeline_launch as L
from vqlab.fit.vq_train import DistillError
from vqlab.queue.files import CloneError

BOXES = {"first": {"ssh": "user@192.0.2.10", "python": "/env/bin/python",
                   "rdma": {"second": "rdma_en2", "third": "rdma_en3"}},
         "second": {"ssh": "user@second-box", "ips": ["192.0.2.11"],
                    "python": "/env/bin/python", "rdma": {"first": "rdma_en4"},
                    "repo": "/shared/second-clone", "config": "/shared/second.toml"},
         "third": {"ssh": "user@192.0.2.13", "rdma": {"first": "rdma_en5"}},
         "nameonly": {"ssh": "user@third-box"},
         "otherpy": {"ssh": "user@192.0.2.12", "python": "/other/bin/python"}}


def test_hosts_take_ips_or_an_address_ssh_host_in_stage_order():
    assert L.hosts(["second", "first"], BOXES) == [
        {"ssh": "user@second-box", "ips": ["192.0.2.11"]},
        {"ssh": "user@192.0.2.10", "ips": ["192.0.2.10"]}]


def test_jaccl_hosts_carry_each_boxs_device_to_every_rank():
    """rdma[j] is the device a host reaches rank j through (None: itself),
    looked up by the peer's box NAME, so stage order is free."""
    entries = L.hosts(["second", "first"], BOXES, L.Backend.JACCL)
    assert [h["rdma"] for h in entries] == [[None, "rdma_en4"], ["rdma_en2", None]]


@pytest.mark.parametrize(("names", "backend", "match"), [
    (["first"], L.Backend.RING, "two or more"),
    (["first", "missing"], L.Backend.RING, "no \\[boxes.missing\\] ssh"),
    (["first", "nameonly"], L.Backend.RING, "needs `ips`"),
    (["first", "otherpy"], L.Backend.JACCL,
     "first\\] rdma names no device for otherpy"),
    (["first", "second", "third"], L.Backend.JACCL,
     "second\\] rdma names no device for third")])
def test_hosts_refuse_what_cannot_connect(names, backend, match):
    with pytest.raises(DistillError, match=match):
        L.hosts(names, BOXES, backend)


@pytest.mark.parametrize("backend", list(L.Backend))
def test_the_local_box_starts_without_ssh_and_keeps_its_addresses(backend):
    """mlx.launch runs a host locally only when its ssh is 127.0.0.1; the
    backends connect over ips/rdma, so those stay the box's own."""
    remote, here = L.hosts(["second", "first"], BOXES, backend)
    local, again = L.hosts(["second", "first"], BOXES, backend, local="first")
    assert remote == local
    assert again == {**here, "ssh": L.LOCAL_SSH}
    assert again["ips"] == ["192.0.2.10"]
    # this machine outside the run (or the home box, None): every rank over ssh
    assert L.hosts(["second", "first"], BOXES, backend, local="third") == [remote, here]
    assert L.hosts(["second", "first"], BOXES, backend, local=None) == [remote, here]


def test_every_rank_runs_one_interpreter():
    assert L.interpreter(["first", "second"], BOXES) == "/env/bin/python"
    assert L.interpreter(["nameonly", "nameonly"], BOXES) == sys.executable
    with pytest.raises(DistillError, match="different `python`s"):
        L.interpreter(["first", "otherpy"], BOXES)


@pytest.mark.parametrize("backend", list(L.Backend))
def test_command_writes_the_hostfile_and_starts_train(tmp_path, monkeypatch, backend):
    monkeypatch.setattr(config, "boxes", lambda: BOXES)
    monkeypatch.setattr(config, "scratch", lambda: tmp_path)
    monkeypatch.setattr(L, "mlx_launch", lambda: "mlx.launch")
    monkeypatch.setattr(config, "this_box", lambda: "first")
    monkeypatch.setattr(config, "config_file", lambda: tmp_path / "here.toml")
    checked = []
    monkeypatch.setattr(L, "check_clones", lambda *a: checked.append(a))
    train = ["--out", "o", "--pipeline-cut", "auto"]
    argv = L.command(["first", "second"], train, backend)
    assert checked == [(["first", "second"], BOXES, "first")]
    hostfile = tmp_path / L.HOSTFILE_DIR / f"first-second.{backend}.json"
    hosts = L.hosts(["first", "second"], BOXES, backend, local="first")
    assert json.loads(hostfile.read_text()) == {"backend": str(backend), "hosts": [
        {**hosts[0], L.RANK_ENV_KEY: {config.BOX_ENV: "first",
                                      config.CONFIG_ENV: str(tmp_path / "here.toml")},
         L.RANK_SRC_KEY: str(_layout.SRC)},
        {**hosts[1], L.RANK_ENV_KEY: {config.BOX_ENV: "second",
                                      config.CONFIG_ENV: "/shared/second.toml"},
         L.RANK_SRC_KEY: "/shared/second-clone/src"}]}
    assert json.loads(hostfile.read_text())["hosts"][0]["ssh"] == L.LOCAL_SSH
    assert argv[:5] == ["mlx.launch", "--backend", str(backend),
                        "--hostfile", str(hostfile)]
    assert argv[argv.index("--python") + 1] == "/env/bin/python"
    assert argv[argv.index("--env") + 1] == f"{L.HOSTFILE_ENV}={hostfile}"
    assert argv[argv.index("--") + 1:] == ["-c", L.BOOT, "train", *train]
    spelled = L.command(["first", "second"], ["train", *train], backend)
    assert spelled == argv                  # `-- train --out ...` starts the same run
    with pytest.raises(DistillError, match="--pipeline-cut"):
        L.command(["first", "second"], ["--out", "o"], backend)
    with pytest.raises(DistillError, match="--out"):
        L.command(["first", "second"], ["--pipeline-cut=auto"], backend)
    with pytest.raises(DistillError, match="missing"):
        L.command(["first", "missing"], train, backend)
    assert len(checked) == 2                # refused before any clone was checked


def test_flag_values_read_both_spellings():
    args = ["--out=the run", "--pipeline-cut", "auto", "--micro-rows"]
    assert L.out_dir(args) == "the run"
    assert L.flag_value(args, "--pipeline-cut") == "auto"
    assert L.flag_value(args, "--micro-rows") is None        # no value follows
    with pytest.raises(DistillError, match="--out"):
        L.out_dir(["--pipeline-cut", "1"])


def test_each_rank_gets_its_own_box_config_and_clone(monkeypatch):
    """A box's own `config` wins; this machine falls back to the file this
    process reads (a remote box names one: check_clones). A remote rank
    imports its clone's src, this machine this checkout's."""
    monkeypatch.setattr(config, "config_file", lambda: Path("/fake/here.toml"))
    here = "/fake/here.toml"
    assert L.rank_env("second", BOXES["second"], local="first") == {
        config.BOX_ENV: "second", config.CONFIG_ENV: "/shared/second.toml"}
    assert L.rank_env("first", BOXES["first"], local="first") == {
        config.BOX_ENV: "first", config.CONFIG_ENV: here}
    assert L.rank_src("second", BOXES["second"], local="first") == "/shared/second-clone/src"
    assert L.rank_src("first", BOXES["first"], local="first") == str(_layout.SRC)


def test_boot_applies_the_ranks_entry_before_vqlab_is_imported(tmp_path):
    """BOOT under `python -I` (stdlib only, no PYTHONPATH): it reads its
    entry by MLX_RANK, sets its environment and import path, and runs the
    distill module from THAT src with the train args, so a remote rank runs
    its own clone under its own config."""
    src = tmp_path / "clone" / "src"
    (src / "vqlab" / "fit").mkdir(parents=True)
    (src / "vqlab" / "__init__.py").write_text("")
    (src / "vqlab" / "fit" / "__init__.py").write_text("")
    (src / "vqlab" / "fit" / "distill.py").write_text(
        "import json, os, sys\n"
        "import vqlab\n"
        "print(json.dumps({'argv': sys.argv[1:], 'box': os.environ.get('VQLAB_BOX'),\n"
        "                  'config': os.environ.get('VQLAB_CONFIG'), 'name': __name__,\n"
        "                  'vqlab': vqlab.__file__}))\n")
    hostfile = tmp_path / "h.json"
    hostfile.write_text(json.dumps({"hosts": [
        {"ssh": L.LOCAL_SSH, L.RANK_ENV_KEY: {config.BOX_ENV: "first"},
         L.RANK_SRC_KEY: "/nowhere"},
        {"ssh": "user@second-box", L.RANK_ENV_KEY: {config.BOX_ENV: "second",
                                                     config.CONFIG_ENV: "/shared/second.toml"},
         L.RANK_SRC_KEY: str(src)}]}))
    env = {"PATH": os.environ.get("PATH", ""), L.HOSTFILE_ENV: str(hostfile), "MLX_RANK": "1",
           config.BOX_ENV: "unset"}
    out = subprocess.run([sys.executable, "-I", "-c", L.BOOT, "train", "--out", "o"],
                         env=env, capture_output=True, text=True, check=True, cwd=tmp_path)
    assert json.loads(out.stdout) == {
        "argv": ["train", "--out", "o"], "box": "second", "config": "/shared/second.toml",
        "name": "__main__", "vqlab": str(src / "vqlab" / "__init__.py")}
    missing = subprocess.run([sys.executable, "-I", "-c", L.BOOT, "train"],
                             env={**env, "MLX_RANK": "0"}, capture_output=True, text=True,
                             check=False, cwd=tmp_path)
    assert missing.returncode != 0                    # never the box's installed vqlab
    assert "rank 0: no vqlab src at /nowhere" in missing.stderr


def test_remote_clones_must_name_what_they_run_and_run_this_commit(monkeypatch):
    seen = []

    def at_head(clone):
        seen.append(str(clone))
        if str(clone) != "/shared/second-clone":
            raise CloneError(f"{clone} is at beef00")
    monkeypatch.setattr(L, "clone_at_head", at_head)
    monkeypatch.setattr(L, "dirty", lambda: "")
    L.check_clones(["first", "second"], BOXES, "first")
    assert seen == ["/shared/second-clone"]                  # this machine is not checked
    moved = {**BOXES, "second": {**BOXES["second"], "repo": "/shared/old-clone"}}
    with pytest.raises(DistillError, match="second: /shared/old-clone is at beef00"):
        L.check_clones(["first", "second"], moved, "first")
    for missing in ("repo", "python", "config"):
        box = {k: v for k, v in BOXES["second"].items() if k != missing}
        with pytest.raises(DistillError, match=f"\\[boxes.second\\] names no {missing}"):
            L.check_clones(["first", "second"], {**BOXES, "second": box}, "first")
    with pytest.raises(DistillError, match="names no repo, config"):
        L.check_clones(["first", "second"], BOXES, "second")


def test_a_dirty_checkout_is_refused_only_when_a_rank_is_remote(monkeypatch):
    """The remote ranks run HEAD; this rank would run the working tree."""
    monkeypatch.setattr(L, "clone_at_head", lambda clone: "c0ffee")
    monkeypatch.setattr(L, "dirty", lambda: " M src/vqlab/x.py")
    L.check_clones(["first"], BOXES, "first")                # all local: nothing differs
    with pytest.raises(DistillError, match="uncommitted changes; the remote ranks run HEAD"):
        L.check_clones(["first", "second"], BOXES, "first")
