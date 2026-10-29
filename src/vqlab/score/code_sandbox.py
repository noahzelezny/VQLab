"""Run model-written Python in a throwaway, allow-listed subprocess.

`score gen-evals` executes each HumanEval+ completion with its tests, and
each LiveCodeBench test of a solution (its input on stdin), here.
The program runs as `python -I` (isolated mode: no user site, no PYTHON*
env, the script's directory not on sys.path) in a fresh temp dir, in its
own process group (killed whole on timeout), with an emptied environment,
and under a macOS `sandbox-exec` profile that denies everything except:

  * exec of the interpreter itself (no shell, no other binary) and no fork;
  * reading only the interpreter's own prefix, base prefix and sysconfig
    install paths, the per-run temp dir, and the system's read-only
    libraries and data (SYSTEM_READS), plus the metadata of their parent
    directories; the user's home and the configured storage roots
    (vqlab.config.roots) are denied again on top, except the interpreter's
    own paths (a venv may live under home);
  * writing only inside the per-run temp dir (and /dev/null);
  * sysctl reads (the interpreter asks for the CPU count and page size).

The network is denied with everything else. The program first lowers its
own `resource` limits (CPU time, address space, file size, open files,
processes) before running, so nothing it does can raise them back. macOS
ignores RLIMIT_AS, so the parent also polls the group's resident set
(MEMORY_POLL_S) and kills it over MEMORY_LIMIT_BYTES (a memory-killed result).

Where `sandbox-exec` does not exist (any OS but macOS) code evals are
REFUSED (SandboxUnavailable): there is no equivalent here, and running a
model's code unsandboxed is not a fallback.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from vqlab import config

TIMEOUT_S = 10.0              # HumanEval+'s slowest canonical tests run well under 1 s
CPU_LIMIT_S = 10              # RLIMIT_CPU: matches the wall-clock timeout
MEMORY_LIMIT_BYTES = 2 << 30  # RLIMIT_AS and the RSS poll's ceiling, 2 GiB
MEMORY_POLL_S = 0.1           # between RSS polls: a 2 GiB list takes ~1 s to build
FILE_LIMIT_BYTES = 16 << 20   # RLIMIT_FSIZE, 16 MiB
OPEN_FILES = 64               # RLIMIT_NOFILE
PROCESSES = 1                 # RLIMIT_NPROC: per user, so 1 = no new process at all
# What the interpreter, its dylibs and the C library read at start-up.
SYSTEM_READS = ("/usr/lib", "/usr/share", "/System", "/private/etc", "/dev",
                "/private/var/db/timezone")
ROOT_LINKS = ("/etc", "/var", "/tmp")   # libc opens /etc/localtime etc. through these
OUTPUT_TAIL = 500             # stderr characters kept on a RunResult
SANDBOX_ENV = {"PYTHONHASHSEED": "0"}

# The child lowers its own limits, then runs the program as __main__.
BOOT = """\
import contextlib, resource, runpy, sys
for which, value in {limits!r}:
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(getattr(resource, which), (value, value))
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
LIMITS = (("RLIMIT_CPU", CPU_LIMIT_S), ("RLIMIT_AS", MEMORY_LIMIT_BYTES),
          ("RLIMIT_FSIZE", FILE_LIMIT_BYTES), ("RLIMIT_NOFILE", OPEN_FILES),
          ("RLIMIT_NPROC", PROCESSES))


class SandboxUnavailable(RuntimeError):
    """This OS has no sandbox code evals may run under."""


@dataclass(frozen=True)
class RunResult:
    """How one program ended: passed = exit 0 within the timeout and the
    memory ceiling."""
    passed: bool
    timed_out: bool
    returncode: int | None
    stderr_tail: str
    stdout: str = ""
    memory_killed: bool = False


def sandbox_exec() -> str:
    """The sandbox-exec binary, or SandboxUnavailable."""
    exe = shutil.which("sandbox-exec") if sys.platform == "darwin" else None
    if not exe:
        raise SandboxUnavailable("code evals need macOS sandbox-exec; refusing to run "
                                 "model-written code unsandboxed")
    return exe


def _real(paths: Iterable[str | Path]) -> list[str]:
    """Each existing path resolved (the sandbox matches real paths), deduplicated."""
    out: list[str] = []
    for p in paths:
        if p and Path(p).exists() and (r := str(Path(p).resolve())) not in out:
            out.append(r)
    return out


def symlinks(paths: Iterable[str | Path]) -> list[str]:
    """Every symlink crossed resolving each path (a venv's python -> the
    base interpreter -> its Cellar copy): the sandbox checks each hop."""
    found: list[str] = []
    todo = [Path(p) for p in paths]
    while todo:
        cur = Path("/")
        for part in todo.pop().parts[1:]:
            nxt = cur / part
            if nxt.is_symlink():
                if str(nxt) not in found:
                    found.append(str(nxt))
                    todo.append(cur / nxt.readlink())
                nxt = nxt.resolve()
            cur = nxt
    return found


def interpreter_paths() -> list[str]:
    """What the interpreter reads to start: its prefixes and install paths."""
    return _real([sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix,
                  *sysconfig.get_paths().values(), Path(sys.executable).parent])


def interpreter_executables() -> list[str]:
    """The interpreter as invoked and as resolved (a venv's python is a link),
    plus a framework build's Python.app stub, which it re-execs."""
    stub = Path(sys.base_prefix) / "Resources/Python.app/Contents/MacOS/Python"
    return list(dict.fromkeys([sys.executable, *_real([sys.executable, stub])]))


def private_roots() -> list[str]:
    """Where the program may not read: home and the configured storage roots."""
    return _real([Path.home(), *config.roots()])


def _quoted(paths: Iterable[str], kind: str) -> str:
    return " ".join(f'({kind} "{p}")' for p in paths)


def _ancestors(paths: Iterable[str]) -> list[str]:
    return sorted({str(a) for p in paths for a in Path(p).parents})


def profile(tmp: Path) -> str:
    """The sandbox-exec profile for one run whose temp dir is `tmp`."""
    tmp_real = str(tmp.resolve())
    readable = [*interpreter_paths(), *interpreter_executables(), tmp_real]
    links = symlinks([*interpreter_executables(), *ROOT_LINKS])
    return "\n".join([
        "(version 1)",
        "(deny default)",
        f"(allow process-exec {_quoted(interpreter_executables(), 'literal')})",
        f"(allow file-read* {_quoted(_real(SYSTEM_READS), 'subpath')})",
        f"(deny file-read* {_quoted(private_roots(), 'subpath')})",
        f"(allow file-read* {_quoted(readable, 'subpath')})",
        f'(allow file-read* {_quoted(links, "literal")} (literal "/"))',
        f"(allow file-read-metadata {_quoted(_ancestors(readable), 'literal')})",
        f'(allow file-write* (subpath "{tmp_real}") (literal "/dev/null"))',
        "(allow sysctl-read)",
    ])


def _command(tmp: Path, script: Path) -> list[str]:
    return [sandbox_exec(), "-p", profile(tmp), sys.executable, "-I",
            "-c", BOOT.format(limits=LIMITS), str(script)]


def run_program(source: str, timeout_s: float | None = None,
                stdin: str | None = None) -> RunResult:
    """Execute `source` as a script in the sandbox described above, `stdin`
    (when given) as its standard input."""
    timeout_s = TIMEOUT_S if timeout_s is None else timeout_s
    with tempfile.TemporaryDirectory(prefix="vqlab-sandbox-") as tmp:
        script = Path(tmp) / "program.py"
        script.write_text(source)
        proc = subprocess.Popen(_command(Path(tmp), script), cwd=tmp, env=SANDBOX_ENV,
                                stdin=subprocess.DEVNULL if stdin is None else subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=True)
        deadline = time.monotonic() + timeout_s
        feed = stdin   # sent by the first communicate; a retry may not resend it
        while True:
            try:
                out, err = proc.communicate(feed, timeout=min(MEMORY_POLL_S, timeout_s))
                break
            except subprocess.TimeoutExpired:
                feed = None
                if group_rss_bytes(proc.pid) > MEMORY_LIMIT_BYTES:
                    _kill_group(proc)
                    return RunResult(False, False, None, "", memory_killed=True)
                if time.monotonic() >= deadline:
                    _kill_group(proc)
                    return RunResult(False, True, None, "")
    return RunResult(proc.returncode == 0, False, proc.returncode, err[-OUTPUT_TAIL:], out)


def group_rss_bytes(pgid: int) -> int:
    """Resident bytes of every process in group `pgid` (0 once it is gone)."""
    ps = subprocess.run(["ps", "-o", "rss=", "-g", str(pgid)], capture_output=True,
                        text=True, check=False)
    return sum(int(kib) for kib in ps.stdout.split()) * 1024


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL the program's whole process group, then reap it."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.communicate()
