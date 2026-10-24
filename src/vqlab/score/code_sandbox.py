"""Run model-written Python in a throwaway, limited subprocess.

`score gen-evals` executes each HumanEval+ completion with its tests here:
a separate `python -I` (isolated mode: no user site, no PYTHON* env, the
script's directory not on sys.path) in a fresh temp dir, with a wall-clock
timeout, and, where the OS honours them, `resource` limits on CPU time,
address space, file size and open files. The environment is emptied apart
from proxy variables pointing at a dead address, which stops well-behaved
HTTP clients. Where macOS's `sandbox-exec` exists the program also runs
under a profile denying all network access; elsewhere there is no network
namespace, so a program opening raw sockets can still reach the network.
Use it on code you would read, not on hostile code.
"""
from __future__ import annotations

import contextlib
import resource
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

TIMEOUT_S = 10.0              # HumanEval+'s slowest canonical tests run well under 1 s
CPU_LIMIT_S = 10              # RLIMIT_CPU: matches the wall-clock timeout
MEMORY_LIMIT_BYTES = 2 << 30  # RLIMIT_AS, 2 GiB (ignored where the OS refuses it)
FILE_LIMIT_BYTES = 16 << 20   # RLIMIT_FSIZE, 16 MiB
OPEN_FILES = 64               # RLIMIT_NOFILE
DEAD_PROXY = "http://127.0.0.1:9"   # the discard port: nothing answers there
NO_NETWORK = "(version 1)(allow default)(deny network*)"   # a sandbox-exec profile
SANDBOX_ENV = {"PYTHONHASHSEED": "0", "http_proxy": DEAD_PROXY, "https_proxy": DEAD_PROXY,
               "HTTP_PROXY": DEAD_PROXY, "HTTPS_PROXY": DEAD_PROXY, "no_proxy": ""}


@dataclass(frozen=True)
class RunResult:
    """How one program ended: passed = exit 0 within the timeout."""
    passed: bool
    timed_out: bool
    returncode: int | None
    stderr_tail: str


def _limit() -> None:
    """Runs in the child before exec: each limit applied if the OS allows it
    (macOS refuses RLIMIT_AS for most values)."""
    for which, value in ((resource.RLIMIT_CPU, CPU_LIMIT_S),
                         (resource.RLIMIT_AS, MEMORY_LIMIT_BYTES),
                         (resource.RLIMIT_FSIZE, FILE_LIMIT_BYTES),
                         (resource.RLIMIT_NOFILE, OPEN_FILES)):
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(which, (value, value))


def _jail() -> list[str]:
    """The command prefix that denies the program the network, where one exists."""
    exe = shutil.which("sandbox-exec")
    return [exe, "-p", NO_NETWORK] if exe else []


def run_program(source: str, timeout_s: float = TIMEOUT_S) -> RunResult:
    """Execute `source` as a script in the sandbox described above."""
    with tempfile.TemporaryDirectory(prefix="vqlab-sandbox-") as tmp:
        script = Path(tmp) / "program.py"
        script.write_text(source)
        try:
            done = subprocess.run([*_jail(), sys.executable, "-I", str(script)], cwd=tmp,
                                  env=SANDBOX_ENV, stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=timeout_s,
                                  preexec_fn=_limit, check=False)
        except subprocess.TimeoutExpired:
            return RunResult(False, True, None, "")
    return RunResult(done.returncode == 0, False, done.returncode, done.stderr[-500:])
