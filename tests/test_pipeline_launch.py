"""fit/pipeline_launch.py: the hostfile from [boxes] (fake config values
only) for the ring and JACCL backends, the interpreter every rank runs, and
the mlx.launch command."""
import json
import sys

import pytest

from vqlab import config
from vqlab.fit import pipeline_launch as L
from vqlab.fit.vq_train import DistillError

BOXES = {"first": {"ssh": "user@192.0.2.10", "python": "/env/bin/python",
                   "rdma": {"second": "rdma_en2", "third": "rdma_en3"}},
         "second": {"ssh": "user@second-box", "ips": ["192.0.2.11"],
                    "python": "/env/bin/python", "rdma": {"first": "rdma_en4"}},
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
    assert [h["rdma"] for h in L.hosts(["second", "first"], BOXES, L.Backend.JACCL)] == [
        [None, "rdma_en4"], ["rdma_en2", None]]


@pytest.mark.parametrize(("names", "backend", "match"), [
    (["first"], L.Backend.RING, "two or more"),
    (["first", "missing"], L.Backend.RING, "no \\[boxes.missing\\] ssh"),
    (["first", "nameonly"], L.Backend.RING, "needs `ips`"),
    (["first", "otherpy"], L.Backend.JACCL, "first\\] rdma names no device for otherpy"),
    (["first", "second", "third"], L.Backend.JACCL, "second\\] rdma names no device for third")])
def test_hosts_refuse_what_cannot_connect(names, backend, match):
    with pytest.raises(DistillError, match=match):
        L.hosts(names, BOXES, backend)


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
    argv = L.command(["first", "second"], ["--out", "o", "--pipeline-cut", "auto"], backend)
    hostfile = tmp_path / L.HOSTFILE_DIR / f"first-second.{backend}.json"
    assert json.loads(hostfile.read_text()) == {
        "backend": str(backend), "hosts": L.hosts(["first", "second"], BOXES, backend)}
    assert argv[:5] == ["mlx.launch", "--backend", str(backend), "--hostfile", str(hostfile)]
    assert argv[argv.index("--python") + 1] == "/env/bin/python"
    assert argv[argv.index("--") + 1:] == ["-m", "vqlab.fit.distill", "train", "--out", "o",
                                           "--pipeline-cut", "auto"]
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
