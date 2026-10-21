"""The operator's alert command: run when a long step pauses or fails.

The command is the `[alerts] command` of vqlab.config (unset: nothing
happens). It gets the step's name and a short report as its two last
arguments, at most `TIMEOUT_S` to run, and its failures are swallowed: an
alert must never be the reason a queue stops.
"""
from __future__ import annotations

import logging
import subprocess

from vqlab import config
from vqlab.core.box import memory

TIMEOUT_S = 30
_log = logging.getLogger(__name__)


def report(reason: str) -> str:
    """`reason` and the processes holding the most memory, one per line."""
    return "\n".join([reason, *(f"  {h}" for h in memory.top_holders())])


def alert(step: str, reason: str) -> bool:
    """Run the alert command for `step` -> whether one ran and exited 0."""
    cmd = config.alert_command()
    if not cmd:
        return False
    try:
        return subprocess.run([*cmd, step, report(reason)], timeout=TIMEOUT_S,
                              stdin=subprocess.DEVNULL, capture_output=True,
                              check=False).returncode == 0
    except (OSError, subprocess.SubprocessError) as e:
        _log.warning("alert command failed: %s", e)
        return False
