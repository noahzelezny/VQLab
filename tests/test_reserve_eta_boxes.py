"""Box reservations, queue ETAs, the --on remote path check, and the
[boxes.NAME] teachers override (CPU; ssh is mocked, nothing leaves the box)."""
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
import time

import pytest

from vqlab import _layout  # noqa: F401
from vqlab import config as C
sys.path.insert(0, str(_layout.SRC / "vqlab" / "agents"))
from vqlab.agents.mcp import server as ms
from vqlab.ops import box as ops_box
from vqlab.queue import eta as queue_eta
from vqlab.queue import reserve as R
from vqlab.queue import remote as rq
from vqlab.queue import report
from vqlab.queue import runner
from vqlab.util import fs


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """A config with a boxb box (teachers override) and scratch under tmp."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    f = tmp_path / "config.toml"
    f.write_text(f'[paths]\nscratch = "{scratch}"\nteachers = "{tmp_path}/store-teachers"\n'
                 f'[boxes.boxb]\nssh = "u@boxb"\nrepo = "{tmp_path}/clone"\npython = "/py"\n'
                 f'config = "{tmp_path}/boxb.toml"\nqueue_dir = "{tmp_path}/q-boxb"\n'
                 f'teachers = "{tmp_path}/boxb-local-teachers"\n')
    for k in ("VQLAB_BOX", "VQLAB_TEACHERS_DIR", "VQLAB_RESERVATIONS", "VQLAB_SCRATCH", "VQLAB_WHO"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VQLAB_CONFIG", str(f))
    monkeypatch.setattr(C, "HOME", tmp_path / "home")
    C._file_paths.cache_clear()
    C._file_table.cache_clear()
    yield tmp_path
    C._file_paths.cache_clear()
    C._file_table.cache_clear()


# ------------------------------------------------------------ reservations
def test_parse_until():
    now = dt.datetime(2026, 10, 3, 12, 0, tzinfo=dt.timezone.utc)
    assert R.parse_until("+2h30m", now) == now + dt.timedelta(hours=2.5)
    assert R.parse_until("+1d", now) == now + dt.timedelta(days=1)
    assert R.parse_until("2026-10-04T01:00:00+00:00", now).hour == 1
    t = R.parse_until("00:01", now)
    assert now < t <= now + dt.timedelta(days=1)
    with pytest.raises(ValueError):
        R.parse_until("+3x", now)


def test_reserve_list_release_and_refusal(cfg, monkeypatch, capsys):
    monkeypatch.setenv("VQLAB_WHO", "alice")
    R.main(["boxb", "--for", "knurlogic", "--until", "+2h", "--note", "vision bench"])
    store = cfg / "scratch" / R.FILE
    assert store.exists(), "reservations go to the shared scratch root"
    assert R.get("boxb")["for"] == "knurlogic"
    why = R.refusal("boxb")
    assert why and "knurlogic" in why and "--override-reservation" in why
    assert R.refusal("boxb", override=True) is None
    monkeypatch.setenv("VQLAB_WHO", "knurlogic")
    assert R.refusal("boxb") is None                    # your own reservation
    monkeypatch.setenv("VQLAB_WHO", "alice")
    with pytest.raises(SystemExit):                     # someone else's: --force needed
        R.reserve("boxb", "alice", "+1h")
    R.main(["--list"])
    assert "reserved for knurlogic" in capsys.readouterr().out
    R.main(["--release", "boxb"])
    assert R.get("boxb") is None


def test_expired_reservation_is_ignored(cfg, monkeypatch):
    past = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)).isoformat()
    (cfg / "scratch" / R.FILE).write_text(json.dumps(
        {"reservations": [{"box": "boxb", "for": "x", "until": past}]}))
    assert R.active() == [] and R.refusal("boxb") is None


def test_fallback_when_scratch_unreachable(cfg, monkeypatch, capsys):
    monkeypatch.setenv("VQLAB_RESERVATIONS", str(cfg / "unmounted" / R.FILE))
    r = R.reserve("here", "alice", "+1h")
    assert r["store"] == str(R.local_path())
    assert "visible ONLY" in capsys.readouterr().err
    assert R.active()[0]["local_only"]


def test_gpu_state_lists_reservations(cfg, monkeypatch):
    R.reserve("boxb", "knurlogic", "+1h")
    monkeypatch.setattr(ops_box, "_box_state", lambda n, b: {"stub": True})
    monkeypatch.setattr(ops_box, "_exo_instances", lambda: [])
    out = ms.t_gpu_state()
    assert [r["box"] for r in out["reservations"]] == ["boxb"]
    assert "knurlogic" in out["reservations"][0]["text"]


def test_queue_run_refuses_reserved_box(cfg, monkeypatch):
    monkeypatch.setenv("VQLAB_WHO", "alice")
    monkeypatch.setenv("VQLAB_BOX", "boxb")            # "here" is boxb
    R.reserve("here", "knurlogic", "+1h")
    called = []
    monkeypatch.setattr(runner, "create", lambda *a, **k: called.append(a))
    with pytest.raises(SystemExit) as e:
        runner.main(["run", str(cfg / "q.json")])
    assert "knurlogic" in str(e.value) and not called
    monkeypatch.delenv("VQLAB_BOX")
    with pytest.raises(SystemExit) as e:                # and --on boxb from the home box
        runner.main(["run", str(cfg / "q.json"), "--on", "boxb"])
    assert "knurlogic" in str(e.value)


def test_override_is_recorded(cfg, monkeypatch):
    monkeypatch.setenv("VQLAB_WHO", "alice")
    monkeypatch.setenv("VQLAB_BOX", "boxb")
    R.reserve("here", "knurlogic", "+1h")
    qdir = cfg / "qd"
    qdir.mkdir()
    (qdir / "state.json").write_text(json.dumps({"steps": []}))
    (qdir / "queue.json").write_text(json.dumps({"steps": []}))
    monkeypatch.setattr(runner, "create", lambda *a, **k: qdir)
    monkeypatch.setattr(runner, "run", lambda *a, **k: 0)
    assert runner.main(["run", str(cfg / "q.json"), "--override-reservation"]) == 0
    s = json.loads((qdir / "state.json").read_text())
    assert s["reservation_override"]["for"] == "knurlogic"
    assert s["reservation_override"]["overridden_by"] == "alice"


# ------------------------------------------------------------ remote path check
def _fake_ssh(results, seen=None):
    def run(argv, **kw):
        if seen is not None:
            seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, json.dumps(results) + "\n", "")
    return run


def test_remote_check_eio_and_unmounted(monkeypatch, tmp_path):
    root = tmp_path / "mnt"
    monkeypatch.setattr(fs, "MOUNT_ROOTS", (str(root),))
    a, b_vol = root / "VolA", root / "VolB"
    b = {"ssh": "u@boxb", "python": "/py"}
    seen = []
    monkeypatch.setattr(rq.subprocess, "run", _fake_ssh([
        {"path": f"{a}/a", "exists": True, "listed": True,
         "readable": False, "errno": "EIO"},
        {"path": f"{a}/b", "exists": True, "readable": False, "errno": "EIO"},
        {"path": f"{b_vol}/t", "exists": False, "ancestor": str(root)},
        {"path": f"{a}/x/missing", "exists": False, "ancestor": f"{a}/x"},
        {"path": f"{a}/ok", "exists": True, "readable": True}], seen))
    probs = rq.remote_check("boxb", b, [f"{a}/a"])
    assert probs == [
        f"on boxb: {a} is listed but unreadable (EIO): remount VolA on boxb",
        f"on boxb: {b_vol} is not mounted ({b_vol}/t does not exist): mount VolB on boxb",
        f"on boxb: {a}/x/missing does not exist"]
    assert seen[0][:2] == ["ssh", "-o"] and seen[0][-2] == "u@boxb"


def test_remote_probe_script_reads_a_file(tmp_path):
    """The probe that runs on the remote, run here: it READS one file."""
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f.bin").write_bytes(b"x" * 100)
    r = subprocess.run([sys.executable, "-c", rq._REMOTE_PROBE,
                        json.dumps([str(tmp_path / "d"), str(tmp_path / "nope")])],
                       capture_output=True, text=True, check=True)
    a, b = json.loads(r.stdout)
    assert a["readable"] and a["read"].endswith("f.bin")
    assert not b["exists"] and b["ancestor"] == str(tmp_path)


def test_run_on_refuses_before_launch(cfg, monkeypatch):
    q = cfg / "q.json"
    q.write_text(json.dumps({"steps": [{"name": "fit", "cmd": "fit-moe", "preflight": {"skip": "x"},
                                        "args": ["--src", "<teachers>/DS4", "--out", str(cfg / "o" / "x")]}]}))
    seen = []

    def fake(argv, **kw):
        seen.append(argv)
        paths = json.loads(shlex.split(argv[-1])[-1])
        return subprocess.CompletedProcess(argv, 0, json.dumps(
            [{"path": p, "exists": True, "readable": False, "errno": "EIO"} for p in paths]), "")
    monkeypatch.setattr(rq.subprocess, "run", fake)
    monkeypatch.setattr(rq.subprocess, "call", lambda *a, **k: pytest.fail("launched"))
    paths = rq.remote_paths(json.loads(q.read_text()), q, C.boxes()["boxb"], "boxb")
    assert str(cfg / "boxb-local-teachers" / "DS4") in paths   # the box's teachers override
    with pytest.raises(SystemExit) as e:
        rq.run_on("boxb", q)
    assert "unreadable (EIO)" in str(e.value) and "nothing launched" in str(e.value)



def test_remote_paths_skip_inputs_an_earlier_step_writes(cfg):
    out = str(cfg / "o" / "build")
    q = {"steps": [{"name": "build", "cmd": "geo-build", "args": ["--out", out]},
                   {"name": "pin", "cmd": "pin", "args": [out, "--out", str(cfg / "o" / "pin")]},
                   {"name": "ls", "cmd": "kl-ladder", "args": ["--rung", f"r={out}/sub"]}]}
    paths = rq.remote_paths(q, cfg / "q.json", C.boxes()["boxb"], "boxb")
    assert out not in paths and f"{out}/sub" not in paths
    assert str(cfg) in paths                  # the outputs' nearest existing ancestor
    q["after"] = ["/shared/q/1-a", "night-a"]           # a name is not a path
    paths = rq.remote_paths(q, cfg / "q.json", C.boxes()["boxb"], "boxb")
    assert "/shared/q/1-a" in paths and "night-a" not in paths


def test_status_on_reads_the_status_line_queue_wait_prints_there(cfg, monkeypatch):
    seen, out = [], {}
    monkeypatch.setattr(rq._config, "box_for_host", lambda host: "boxb" if host == "hb" else None)
    monkeypatch.setattr(rq.subprocess, "run", lambda argv, **kw: seen.append(argv) or
                        subprocess.CompletedProcess(argv, out["rc"], out["stdout"], out["stderr"]))

    def ask(rc, stdout="", stderr=""):
        out.update(rc=rc, stdout=stdout, stderr=stderr)
        return rq.status_on("hb", "/shared/q/1-a")
    assert ask(4, "2026-11-13T00:00  1-a: died (0/1 passed)\n") == ("died", None)
    # not through vqlab.cli: a check every few minutes must not fill the peer's run log
    assert seen[0][-2] == "u@boxb" and "-m vqlab.queue.runner wait /shared/q/1-a" in seen[0][-1]
    assert ask(2, "t  1-a: running (0/1 passed)\ntimed out after 0.001 s\n") == ("running", None)
    st, why = ask(2, "", "usage: vqlab queue ... error: unrecognized arguments")
    assert st is None and why.startswith("status check failed on hb (exit 2): usage")
    assert ask(255, "", "ssh: connect: no route") == (None, "cannot reach hb over ssh u@boxb")
    assert ask(1, "", "Traceback ...")[1].startswith("status check failed on hb (exit 1)")
    assert rq.status_on("unknown", "/shared/q/1-a")[0] is None


def test_stop_reaches_a_queue_launched_on_another_box(cfg, monkeypatch, capsys):
    d = cfg / "q-boxb" / "night"
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps({"status": "running", "pid": 7, "host": "boxb",
                                              "qdir": "/shared/q-boxb/night", "steps": []}))
    sent = []
    monkeypatch.setattr(rq.subprocess, "call", lambda argv: sent.append(argv) or 0)
    monkeypatch.setattr(runner.os, "kill", lambda *a: pytest.fail("signalled a local pid"))
    assert runner.main(["stop", str(d)]) == 0
    (argv,) = sent
    assert argv[:-1] == ["ssh", "-o", "ConnectTimeout=10", "u@boxb"]
    assert f"cd {cfg}/clone && " in argv[-1] and f"VQLAB_CONFIG={cfg}/boxb.toml" in argv[-1]
    assert argv[-1].endswith("-m vqlab.cli queue stop /shared/q-boxb/night")
    (d / "state.json").write_text(json.dumps({"status": "running", "pid": 7,
                                              "host": "nobox", "steps": []}))
    assert runner.main(["stop", str(d)]) == 1 and len(sent) == 1
    assert "no [boxes.NAME]" in capsys.readouterr().out


def _readable_ssh(argv, **kw):
    paths = json.loads(shlex.split(argv[-1])[-1])
    return subprocess.CompletedProcess(argv, 0, json.dumps(
        [{"path": p, "exists": True, "readable": True} for p in paths]), "")


def test_resume_on_another_box(cfg, monkeypatch, capsys):
    d = cfg / "q-boxb" / "night"
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps({
        "status": "stopped", "host": "boxb", "qdir": "/shared/q-boxb/night", "steps": []}))
    probed, sent = [], []
    monkeypatch.setattr(rq.subprocess, "run", lambda argv, **kw: probed.append(argv)
                        or _readable_ssh(argv))
    monkeypatch.setattr(rq, "_fast_forward", lambda clone: "abc1234567")
    monkeypatch.setattr(rq.subprocess, "call", lambda argv: sent.append(argv) or 0)
    monkeypatch.setattr(runner, "run", lambda *a, **k: pytest.fail("resumed here"))
    assert runner.main(["run", "--on", "boxb", "--resume", str(d), "--force"]) == 0
    assert "/shared/q-boxb/night" in json.loads(shlex.split(probed[0][-1])[-1])
    (argv,) = sent
    assert argv[:-1] == ["ssh", "-o", "ConnectTimeout=10", "u@boxb"]
    assert "VQLAB_BOX=boxb " in argv[-1] and f"VQLAB_CONFIG={cfg}/boxb.toml" in argv[-1]
    assert argv[-1].endswith("queue run --resume /shared/q-boxb/night --force "
                             "--lease-wait 1800 --detach")


def test_resume_on_a_missing_qdir_is_refused(cfg, monkeypatch):
    monkeypatch.setattr(rq.subprocess, "call", lambda *a, **k: pytest.fail("launched"))
    with pytest.raises(SystemExit, match="REFUSED, nothing launched"):
        runner.main(["run", "--on", "boxb", "--resume", str(cfg / "no-such-queue")])


def test_resume_on_refuses_a_reserved_box(cfg, monkeypatch):
    d = cfg / "q-boxb" / "night"
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps({"status": "stopped", "host": "boxb",
                                              "steps": []}))
    monkeypatch.setattr(rq.resv, "refusal", lambda name, _override: f"{name} is reserved")
    monkeypatch.setattr(rq.subprocess, "call", lambda *a, **k: pytest.fail("launched"))
    with pytest.raises(SystemExit, match="boxb is reserved"):
        runner.main(["run", "--on", "boxb", "--resume", str(d)])


def test_box_for_host_matches_name_or_hostname(cfg):
    assert C.box_for_host("BOXB") == "boxb" and C.box_for_host("elsewhere") is None
    assert C.box_for_host(None) is None


def test_two_boxes_answering_one_name_are_refused(cfg):
    """A role NAME equal to another box's host is ambiguous: refused, naming
    both, never the first; and an IP's first octet is not a short name."""
    with (cfg / "config.toml").open("a") as f:
        f.write('[boxes.alpha]\nssh = "u@host-a"\n[boxes.beta]\nssh = "u@alpha.lan"\n'
                '[boxes.ipa]\nssh = "u@192.0.2.2"\n[boxes.ipb]\nssh = "u@192.0.2.3"\n')
    C._file_table.cache_clear()
    with pytest.raises(SystemExit, match="alpha, beta"):
        C.box_for_host("alpha")
    with pytest.raises(SystemExit, match="more than one box"):
        C.box_models("u@alpha")
    assert C.box_for_host("192") is None
    assert C.box_for_host("192.0.2.3") == "ipb" and C.box_models("u@192.0.2.2") is None


def test_stop_by_the_hostname_the_remote_runner_recorded(cfg, monkeypatch):
    """A remote runner records its own short hostname, which need not be the
    box NAME; with no `hostname` key the box's `ssh` host still names it."""
    with (cfg / "config.toml").open("a") as f:
        f.write(f'[boxes.peer]\nssh = "u@box-b.local"\nrepo = "{cfg}/clone"\n'
                f'python = "/py"\nconfig = "{cfg}/peer.toml"\nqueue_dir = "{cfg}/q-peer"\n')
    C._file_table.cache_clear()
    assert C.box_for_host("Box-B") == "peer" and C.box_for_host("box") is None
    d = cfg / "q-peer" / "night"
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps({"status": "running", "pid": 7,
                                              "host": "box-b", "steps": []}))
    sent = []
    monkeypatch.setattr(rq.subprocess, "call", lambda argv: sent.append(argv) or 0)
    monkeypatch.setattr(runner.os, "kill", lambda *a: pytest.fail("signalled a local pid"))
    assert runner.main(["stop", str(d)]) == 0
    (argv,) = sent
    assert argv[-2] == "u@box-b.local" and "VQLAB_BOX=peer " in argv[-1]
    assert argv[-1].endswith(f"queue stop {d}")
    # and --on takes that hostname too
    monkeypatch.setattr(rq.subprocess, "run", lambda argv, **kw: _readable_ssh(argv))
    monkeypatch.setattr(rq, "_fast_forward", lambda clone: "abc1234567")
    assert runner.main(["run", "--on", "box-b", "--resume", str(d)]) == 0
    assert "VQLAB_BOX=peer " in sent[-1][-1] and f"--resume {d} " in sent[-1][-1]


def test_a_box_with_no_clone_cannot_run_queues_and_says_so(cfg, monkeypatch):
    # reachable for Knurlogic and the leak guard, but no vqlab clone there
    (cfg / "config.toml").write_text('[boxes.peer]\nssh = "u@peer"\nmodels = "/m"\n')
    C._file_paths.cache_clear()
    C._file_table.cache_clear()
    monkeypatch.setattr(ops_box.subprocess, "run", lambda *a, **k: pytest.fail("ssh"))
    assert "names no vqlab clone" in ops_box._box_state("peer", C.boxes()["peer"])["error"]
    with pytest.raises(SystemExit, match="cannot run queues"):
        rq.run_on("peer", cfg / "q.json")

# ------------------------------------------------------------ teachers override
def test_teachers_override_on_that_box(cfg, monkeypatch):
    assert C.teachers() == cfg / "store-teachers"
    monkeypatch.setenv("VQLAB_BOX", "boxb")
    assert C.teachers() == cfg / "boxb-local-teachers"
    assert C.expand("<teachers>/DS4") == f"{cfg}/boxb-local-teachers/DS4"
    assert C.expand("--src=<teachers>/DS4") == f"--src={cfg}/boxb-local-teachers/DS4"
    assert C.expand("a<teachers>/x") == "a<teachers>/x"
    monkeypatch.setenv("VQLAB_TEACHERS_DIR", "/env/wins")
    assert str(C.teachers()) == "/env/wins"


def test_config_show_documents_override(cfg, monkeypatch, capsys):
    from vqlab.agents import config_cmd
    monkeypatch.setenv("VQLAB_BOX", "boxb")
    config_cmd.show()
    out = capsys.readouterr().out
    assert "boxb-local-teachers" in out and "[boxes.boxb] teachers" in out


# ------------------------------------------------------------ ETA
def _queue(root, name, steps, recs, preflight=False, status="running"):
    d = root / name
    d.mkdir(parents=True)
    (d / "queue.json").write_text(json.dumps({"steps": steps}))
    (d / "state.json").write_text(json.dumps({"name": name, "status": status, "commit": "abc",
                                              "preflight": preflight, "steps": recs,
                                              "pid": os.getpid()}))
    return d


def test_eta_fit_moe_from_progress(tmp_path):
    st = {"name": "fit", "cmd": "fit-moe", "args": []}
    d = _queue(tmp_path, "q1", [st], [{"name": "fit", "status": "running",
                                       "started": "2026-10-03T00:00:00+00:00"}])
    sd = d / "steps" / "00-fit"
    sd.mkdir(parents=True)
    (sd / "stdout").write_text("    L24 up_proj    relerr 0.1447\n"
                               "[1/7] model-L024.safetensors  (451s)\n"
                               "[2/7] model-L025.safetensors  (900s)\n")
    now = (sd / "stdout").stat().st_mtime + 100
    e = queue_eta.queue_eta(d, tmp_path, now=now)
    assert e["steps"][0]["eta_s"] == 450 * 5 - 100
    assert "2/7 shards" in e["steps"][0]["basis"]
    assert e["eta_s"] == 2150


def test_eta_distill_train_from_its_step_lines(tmp_path):
    st = {"name": "train", "cmd": "distill", "args": ["train", "--steps", "602"]}
    d = _queue(tmp_path, "q1", [st], [{"name": "train", "status": "running",
                                       "started": "2026-10-03T00:00:00+00:00"}])
    sd = d / "steps" / "00-train"
    sd.mkdir(parents=True)
    (sd / "stdout").write_text(
        "[13:44:37] 602 target rows x 4096, 0 canary caches; teacher t\n"
        "[13:52:57] step 10/602 loss 0.03043 (50.02s/step, peak 42.4G)\n"
        "[14:01:17] step 20/602 loss 0.02911 lr 1e-05 latent moved 3.10% "
        "(50.00s/step wall, peak 42.4G)\n")
    now = (sd / "stdout").stat().st_mtime + 30
    e = queue_eta.queue_eta(d, tmp_path, now=now)
    assert e["steps"][0]["eta_s"] == round(50.0 * 582 - 30)
    assert e["steps"][0]["basis"] == "distill step 20/602 at 50.0 s/step"


def test_eta_kl_ladder_cells(tmp_path):
    st = {"name": "kl", "cmd": "kl-ladder",
          "args": ["--cache", "p=/a", "--cache", "c=/b", "--rung", "r1=/x", "--rung", "r2=/y"]}
    d = _queue(tmp_path, "q1", [st], [{"name": "kl", "status": "running",
                                       "started": "2026-10-03T00:00:00+00:00"}])
    sd = d / "steps" / "00-kl"
    sd.mkdir(parents=True)
    out = sd / "stdout"
    out.write_text("[kl-ladder] r1 x p\n    (resumed from saved record)\n    KL 1.0 +/- 0.1\n"
                   "[kl-ladder] r1 x c\n    KL 2.0 +/- 0.1\n[kl-ladder] r2 x p\n")
    born = getattr(os.stat(out), "st_birthtime", None)
    mtime = out.stat().st_mtime
    if born is None:
        pytest.skip("no st_birthtime here")
    os.utime(out, (mtime + 600, mtime + 600))           # one fresh cell took ~600 s
    e = queue_eta.step_eta(st, {"status": "running"}, sd, tmp_path, d, now=mtime + 700)
    per = (mtime + 600 - born) / 1
    assert e["eta_s"] == round(max(0, per * 2 - 100))
    assert "2/4 cells" in e["basis"]


def test_eta_from_history_and_unknown(tmp_path):
    st = {"name": "pack", "cmd": "pack", "args": ["--x", "1"]}
    for i, sec in enumerate((100, 300, 200)):
        _queue(tmp_path, f"old{i}", [st], [{"name": "pack", "status": "pass", "seconds": sec}],
               status="passed")
    _queue(tmp_path, "oldpf", [st], [{"name": "pack", "status": "pass", "seconds": 5}],
           preflight=True, status="passed")
    d = _queue(tmp_path, "now", [st, {"name": "other", "cmd": "smoke", "args": []}],
               [{"name": "pack", "status": "pending"}, {"name": "other", "status": "pending"}])
    e = queue_eta.queue_eta(d, tmp_path, now=time.time())
    assert e["steps"][0]["eta_s"] == 200 and "median of 3" in e["steps"][0]["basis"]
    assert e["steps"][1]["eta_s"] is None
    assert e["eta_s"] is None, "one unknown step makes the queue's ETA unknown, not a guess"
    assert queue_eta.fmt(None) == "ETA unknown"


def test_status_prints_eta(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VQLAB_QUEUE_DIR", str(tmp_path))
    # the state's pid is this test process: let it pass for the queue's runner
    monkeypatch.setattr(report, "pid_cmdline", lambda pid: "python -m vqlab.cli queue run q.json")
    st = {"name": "s", "cmd": "smoke", "args": []}
    d = _queue(tmp_path, "20261003-a", [st], [{"name": "s", "status": "pending"}])
    report.status(d)
    assert "ETA unknown" in capsys.readouterr().out
    q = ms.t_queue_status()
    assert q["queues"][0]["eta"] == "ETA unknown" and q["queues"][0]["eta_s"] is None


def test_box_models_resolves_peer_root(cfg):
    """check-release --cluster-peer reads a peer's models root from its
    [boxes.NAME] `models`; no built-in default."""
    assert C.box_models("u@boxb") is None                 # key unset: no guess
    f = cfg / "config.toml"
    f.write_text(f.read_text() + 'models = "/peer/models"\n')
    C._file_table.cache_clear()
    assert C.box_models("u@boxb") == "/peer/models"
    assert C.box_models("boxb") == "/peer/models"
    assert C.box_models("other@elsewhere") is None


def test_eta_distill_targets_from_its_selfgen_lines(tmp_path):
    st = {"name": "targets", "cmd": "distill", "args": ["targets"]}
    d = _queue(tmp_path, "q1", [st], [{"name": "targets", "status": "running",
                                       "started": "2026-10-03T00:00:00+00:00"}])
    sd = d / "steps" / "00-targets"
    sd.mkdir(parents=True)
    (sd / "stdout").write_text("[13:44:37]   generated 16/128 sequences, 65536 tokens, "
                               "64.0 tok/s\n")
    now = (sd / "stdout").stat().st_mtime + 24
    e = queue_eta.queue_eta(d, tmp_path, now=now)
    assert e["steps"][0]["eta_s"] == round(112 * 4096 / 64.0 - 24)
    assert e["steps"][0]["basis"] == "self-generated 16/128 sequences at 64.0 tok/s"

