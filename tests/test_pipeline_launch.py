"""fit/pipeline_launch.py: the hostfile from [boxes] (fake config values
only) for the ring and JACCL backends, the interpreter every rank runs, and
the mlx.launch command, each rank's own environment and the clones the
remote ranks import."""
import json
import sys

import pytest

from vqlab import config
from vqlab.fit import pipeline_launch as L
from vqlab.fit.vq_train import DistillError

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
    monkeypatch.setattr(L, "git", lambda *a, **k: "c0ffee")
    checked = []
    monkeypatch.setattr(L, "check_clones", lambda *a: checked.append(a))
    train = ["--out", "o", "--pipeline-cut", "auto"]
    argv = L.command(["first", "second"], train, backend)
    assert checked == [(["first", "second"], BOXES, "first", "c0ffee")]
    hostfile = tmp_path / L.HOSTFILE_DIR / f"first-second.{backend}.json"
    hosts = L.hosts(["first", "second"], BOXES, backend, local="first")
    assert json.loads(hostfile.read_text()) == {"backend": str(backend), "hosts": [
        {**hosts[0], L.RANK_ENV_KEY: {"VQLAB_BOX": "first",
                                      "VQLAB_CONFIG": str(tmp_path / "here.toml")}},
        {**hosts[1], L.RANK_ENV_KEY: {"VQLAB_BOX": "second",
                                      "VQLAB_CONFIG": "/shared/second.toml"}}]}
    assert json.loads(hostfile.read_text())["hosts"][0]["ssh"] == L.LOCAL_SSH
    assert argv[:5] == ["mlx.launch", "--backend", str(backend),
                        "--hostfile", str(hostfile)]
    assert argv[argv.index("--python") + 1] == "/env/bin/python"
    assert argv[argv.index("--env") + 1] == f"{L.HOSTFILE_ENV}={hostfile}"
    assert argv[argv.index("--") + 1:] == ["-m", "vqlab.fit.distill", "train", *train]
    spelled = L.command(["first", "second"], ["train", *train], backend)
    assert spelled == argv                  # `-- train --out ...` starts the same run
    with pytest.raises(DistillError, match="--pipeline-cut"):
        L.command(["first", "second"], ["--out", "o"], backend)
    with pytest.raises(DistillError, match="--out"):
        L.command(["first", "second"], ["--pipeline-cut=auto"], backend)


def test_flag_values_read_both_spellings():
    args = ["--out=the run", "--pipeline-cut", "auto", "--micro-rows"]
    assert L.out_dir(args) == "the run"
    assert L.flag_value(args, "--pipeline-cut") == "auto"
    assert L.flag_value(args, "--micro-rows") is None        # no value follows
    with pytest.raises(DistillError, match="--out"):
        L.out_dir(["--pipeline-cut", "1"])


def test_each_rank_gets_its_own_box_and_config():
    """A box's own `config` wins; this machine falls back to the file this
    process reads; a remote box naming none keeps its own default."""
    here = str(config.config_file())
    assert L.rank_env("second", BOXES["second"], local="first") == {
        "VQLAB_BOX": "second", "VQLAB_CONFIG": "/shared/second.toml"}
    assert L.rank_env("first", BOXES["first"], local="first") == {
        "VQLAB_BOX": "first", "VQLAB_CONFIG": here}
    assert L.rank_env("third", BOXES["third"], local="first") == {"VQLAB_BOX": "third"}


def test_a_rank_applies_its_own_host_entry(tmp_path, monkeypatch):
    hostfile = tmp_path / "h.json"
    hostfile.write_text(json.dumps({"hosts": [
        {"ssh": L.LOCAL_SSH, L.RANK_ENV_KEY: {"VQLAB_BOX": "first"}},
        {"ssh": "user@second-box", L.RANK_ENV_KEY: {"VQLAB_BOX": "second",
                                                     "VQLAB_CONFIG": "/shared/second.toml"}}]}))
    monkeypatch.delenv("VQLAB_CONFIG", raising=False)
    monkeypatch.setenv("VQLAB_BOX", "unset")
    monkeypatch.setenv(L.HOSTFILE_ENV, str(hostfile))
    monkeypatch.setenv("MLX_RANK", "1")
    L.apply_rank_env()
    assert (L.os.environ["VQLAB_BOX"], L.os.environ["VQLAB_CONFIG"]) == (
        "second", "/shared/second.toml")


def test_outside_a_launch_the_environment_is_untouched(monkeypatch):
    monkeypatch.delenv(L.HOSTFILE_ENV, raising=False)
    monkeypatch.setenv("VQLAB_BOX", "mine")
    L.apply_rank_env()
    assert L.os.environ["VQLAB_BOX"] == "mine"


def test_remote_clones_must_run_this_commit(tmp_path, monkeypatch):
    clone = tmp_path / "second-clone"
    clone.mkdir()
    boxes = {**BOXES, "second": {**BOXES["second"], "repo": str(clone)}}
    at = {str(clone): "c0ffee"}
    monkeypatch.setattr(L, "git", lambda *a, cwd: at[cwd])
    L.check_clones(["first", "second"], boxes, "first", "c0ffee")
    with pytest.raises(DistillError, match="second's clone .* is at"):
        L.check_clones(["first", "second"], boxes, "first", "beef00")
    with pytest.raises(DistillError, match="not reachable"):
        L.check_clones(["first", "second"], BOXES, "first", "c0ffee")
    with pytest.raises(DistillError, match=r"\[boxes.first\] needs `repo`"):
        L.check_clones(["first", "second"], BOXES, "second", "c0ffee")
