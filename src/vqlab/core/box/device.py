"""MLX's default device, set for a block and restored after it.

WHY. `mx.set_default_device` is process-wide: a command's `--device cpu`, or a
selftest fixture that wants deterministic CPU scatter-adds, left every later
caller in the same process (a test suite, an in-process selftest) on the CPU.
Setting it here always hands the previous device back.
"""
from __future__ import annotations

import contextlib
from collections.abc import Iterator

DEVICES = ("gpu", "cpu")


@contextlib.contextmanager
def default_device(name: str) -> Iterator[None]:
    """Run the block on the CPU when `name` is "cpu" ("gpu" keeps MLX's
    own default), the previous default restored however the block ends."""
    import mlx.core as mx
    if name not in DEVICES:
        raise ValueError(f"unknown MLX device {name!r} (one of {', '.join(DEVICES)})")
    previous = mx.default_device()
    if name == "cpu":
        mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)
