"""Integer sets written as ranges: "0-3,7" -> [0, 1, 2, 3, 7]."""
from __future__ import annotations


def parse_ranges(spec: str) -> list[int]:
    """Comma-separated ints and inclusive `lo-hi` ranges, sorted, each once.
    Raises ValueError on anything else (an empty spec is the empty set)."""
    out: set[int] = set()
    for part in filter(None, (p.strip() for p in spec.split(","))):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return sorted(out)
