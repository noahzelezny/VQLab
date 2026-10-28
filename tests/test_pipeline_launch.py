"""fit/pipeline_launch.py: the ring hostfile from [boxes] (fake config
values only), the interpreter every rank runs, and the mlx.launch command."""
import json
import sys

import pytest

from vqlab import config
from vqlab.fit import pipeline_launch as L
from vqlab.fit.vq_train import DistillError

BOXES = {"first": {"ssh": "user@192.0.2.10", "python": "/env/bin/python"},
         "second": {"ssh": "user@second-box", "ips": ["192.0.2.11"],
                    "python": "/env/bin/python"},
         "nameonly": {"ssh": "user@third-box"},
         "otherpy": {"ssh": "user@192.0.2.12", "python": "/other/bin/python"}}


def test_ring_hosts_take_ips_or_an_address_ssh_host_in_stage_order():
    assert L.ring_hosts(["second", "first"], BOXES) == [
        {"ssh": "user@second-box", "ips": ["192.0.2.11"]},
        {"ssh": "user@192.0.2.10", "ips": ["192.0.2.10"]}]


@pytest.mark.parametrize(("names", "match"), [
    (["first"], "two or more"), (["first", "missing"], "no \\[boxes.missing\\] ssh"),
    (["first", "nameonly"], "needs `ips`")])
def test_ring_hosts_refuse_what_cannot_ring(names, match):
    with pytest.raises(DistillError, match=match):
        L.ring_hosts(names, BOXES)


def test_every_rank_runs_one_interpreter():
    assert L.interpreter(["first", "second"], BOXES) == "/env/bin/python"
    assert L.interpreter(["nameonly", "nameonly"], BOXES) == sys.executable
    with pytest.raises(DistillError, match="different `python`s"):
        L.interpreter(["first", "otherpy"], BOXES)


def test_command_writes_the_hostfile_and_starts_train(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "boxes", lambda: BOXES)
    monkeypatch.setattr(config, "scratch", lambda: tmp_path)
    monkeypatch.setattr(L, "mlx_launch", lambda: "mlx.launch")
    argv = L.command(["first", "second"], ["--out", "o", "--pipeline-cut", "auto"])
    hostfile = tmp_path / L.HOSTFILE_DIR / "first-second.json"
    assert json.loads(hostfile.read_text()) == {
        "backend": "ring", "hosts": L.ring_hosts(["first", "second"], BOXES)}
    assert argv[:5] == ["mlx.launch", "--backend", "ring", "--hostfile", str(hostfile)]
    assert argv[argv.index("--python") + 1] == "/env/bin/python"
    assert argv[argv.index("--") + 1:] == ["-m", "vqlab.fit.distill", "train", "--out", "o",
                                           "--pipeline-cut", "auto"]
    with pytest.raises(DistillError, match="--pipeline-cut"):
        L.command(["first", "second"], ["--out", "o"])
