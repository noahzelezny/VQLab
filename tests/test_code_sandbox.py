"""score/code_sandbox.py: pass, fail, timeout, and the allow-listed sandbox.

Every escape is aimed at a harmless target inside pytest's tmp_path, which
is outside the run's own temp dir (so the sandbox must refuse it)."""
import sys

import pytest

from vqlab.score import code_sandbox as S

needs_sandbox = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS")


def _blocked(r: S.RunResult) -> bool:
    return not r.passed and not r.timed_out and (
        "Operation not permitted" in r.stderr_tail or "Resource temporarily" in r.stderr_tail)


@needs_sandbox
def test_pass_and_fail():
    assert S.run_program("assert 1 + 1 == 2\n").passed
    bad = S.run_program("raise SystemExit(3)\n")
    assert (bad.passed, bad.returncode) == (False, 3)
    assert S.run_program("print('hi')\n").stdout == "hi\n"


@needs_sandbox
def test_stdin_reaches_the_program():
    big = "x" * (1 << 20)   # past a pipe buffer: fed across communicate's polls
    r = S.run_program("import sys\nprint(len(sys.stdin.read()))\n", stdin=big)
    assert r.passed and r.stdout == f"{len(big)}\n", r.stderr_tail
    assert S.run_program("import sys\nassert sys.stdin.read() == ''\n").passed


@needs_sandbox
def test_timeout_kills_the_group():
    r = S.run_program("while True:\n    pass\n", timeout_s=0.5)
    assert r.timed_out and not r.passed


@needs_sandbox
def test_isolated_env_and_cwd():
    r = S.run_program("import os, sys\n"
                      "assert 'HOME' not in os.environ\n"
                      "assert sys.flags.isolated\n"
                      "assert os.listdir('.') == ['program.py']\n"
                      "open('scratch.txt', 'w').write('ok')\n")
    assert r.passed, r.stderr_tail


@needs_sandbox
def test_writing_or_deleting_outside_the_run_dir_is_blocked(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    assert _blocked(S.run_program(f"open({str(victim)!r}, 'w').write('x')\n"))
    assert _blocked(S.run_program(f"import os\nos.remove({str(victim)!r})\n"))
    assert _blocked(S.run_program(f"open({str(tmp_path / 'new.txt')!r}, 'w')\n"))
    assert victim.read_text() == "keep" and not (tmp_path / "new.txt").exists()


@needs_sandbox
def test_reading_a_private_root_is_blocked(tmp_path, monkeypatch):
    root = tmp_path / "storage"
    root.mkdir()
    (root / "secret.txt").write_text("s")
    monkeypatch.setattr(S.config, "roots", lambda: [root])
    assert _blocked(S.run_program(f"open({str(root / 'secret.txt')!r}).read()\n"))
    assert _blocked(S.run_program(f"import os\nos.listdir({str(root)!r})\n"))


@needs_sandbox
def test_reading_outside_the_allow_list_is_blocked(tmp_path, monkeypatch):
    monkeypatch.setattr(S.config, "roots", list)   # not a private root either
    (tmp_path / "other.txt").write_text("s")
    assert _blocked(S.run_program(f"open({str(tmp_path / 'other.txt')!r}).read()\n"))
    assert _blocked(S.run_program(f"import os\nos.listdir({str(tmp_path)!r})\n"))


@needs_sandbox
def test_a_real_program_still_runs():
    src = ("import json, math, re, datetime, collections, numpy\n"
           "print(json.dumps([math.pi, re.sub('a', 'b', 'aa'), str(datetime.date(2020, 1, 1)),"
           " int(numpy.arange(4).sum())]))\n")
    r = S.run_program(src)
    assert r.passed, r.stderr_tail


@needs_sandbox
@pytest.mark.parametrize("limits", ["with nproc", "sandbox alone"])
def test_shell_and_fork_bomb_are_blocked(limits, monkeypatch):
    if limits == "sandbox alone":   # the profile denies them without RLIMIT_NPROC too
        monkeypatch.setattr(S, "LIMITS", tuple(x for x in S.LIMITS if x[0] != "RLIMIT_NPROC"))
    shell = "import subprocess\nsubprocess.run(['/bin/sh', '-c', 'echo hi'])\n"
    bomb = "import os\nwhile True:\n    os.fork()\n"
    assert _blocked(S.run_program(shell, timeout_s=3))
    assert _blocked(S.run_program(bomb, timeout_s=3))


@needs_sandbox
def test_the_network_is_denied():
    src = ("import socket\ns = socket.socket()\ns.settimeout(2)\n"
           "s.connect(('127.0.0.1', 9))\n")
    assert _blocked(S.run_program(src))


def test_refused_without_sandbox_exec(monkeypatch):
    monkeypatch.setattr(S.sys, "platform", "linux")
    with pytest.raises(S.SandboxUnavailable):
        S.run_program("pass\n")


@needs_sandbox
def test_memory_over_the_ceiling_kills_the_group(monkeypatch):
    monkeypatch.setattr(S, "MEMORY_LIMIT_BYTES", 64 << 20)   # 64 MiB test ceiling
    r = S.run_program("import time\nx = b\"x\" * (200 << 20)\ntime.sleep(5)\n")
    assert r.memory_killed and not r.passed and not r.timed_out
    assert not S.run_program("x = bytearray(1 << 20)\n").memory_killed
