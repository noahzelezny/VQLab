"""score/code_sandbox.py: pass, fail, timeout and isolation of one program."""
from vqlab.score import code_sandbox as S


def test_pass_and_fail():
    assert S.run_program("assert 1 + 1 == 2\n").passed
    bad = S.run_program("raise SystemExit(3)\n")
    assert (bad.passed, bad.returncode) == (False, 3)


def test_timeout():
    r = S.run_program("while True:\n    pass\n", timeout_s=0.5)
    assert r.timed_out and not r.passed


def test_isolated_env_and_cwd():
    r = S.run_program("import os, sys\n"
                      "assert 'HOME' not in os.environ\n"
                      f"assert os.environ['https_proxy'] == {S.DEAD_PROXY!r}\n"
                      "assert sys.flags.isolated\n"
                      "assert os.listdir('.') == ['program.py']\n")
    assert r.passed, r.stderr_tail


def test_the_network_is_denied_where_sandbox_exec_exists():
    import shutil

    import pytest
    if not shutil.which("sandbox-exec"):
        pytest.skip("no sandbox-exec here")
    src = ("import socket\ns = socket.socket()\ns.settimeout(2)\n"
           "s.connect(('127.0.0.1', 9))\n")
    r = S.run_program(src)
    assert not r.passed and "Operation not permitted" in r.stderr_tail
