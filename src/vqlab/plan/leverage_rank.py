"""The layer-leverage ranking rule, mlx-free: the JUMP in traj_rel.

One home for it: layer-leverage's headline (`top_jump`) and alloc-sweep's
order (`rank_layers`) both read a leverage record through here, so they
cannot order layers differently. Never local_rel: isolation damage is
anti-signal for allocation (F95).
"""


def jumps(record: dict | list) -> dict[int, float]:
    """{layer: traj_rel[k] - traj_rel[k-1]} for a leverage record (or a bare
    row list, as old maps were written), rows taken in LAYER order whatever
    the file's order. The first ranked layer is measured against the
    record's start_rel, the drift it received (the embedding's, or 0 after a
    shared prologue; 0.0 for a record that predates it), so embedding drift
    is not charged to it. A map that ranks no layer is refused: an empty
    order would let alloc-sweep score identical empty geomaps for hours."""
    rows = record["layers"] if isinstance(record, dict) and "layers" in record else record
    if isinstance(rows, dict) or not rows:
        raise SystemExit("FAIL: leverage map ranks no layers (no per-layer rows; "
                         "pass the --out record of layer-leverage, not its summary)")
    prev = record.get("start_rel", 0.0) if isinstance(record, dict) else 0.0
    out = {}
    for row in sorted(rows, key=lambda r: r["layer"]):
        out[row["layer"]] = row["traj_rel"] - prev
        prev = row["traj_rel"]
    return out


def ranked(jump: dict[int, float]) -> list[int]:
    """Layers by jump, largest first."""
    return [layer for layer, _ in sorted(jump.items(), key=lambda kv: -kv[1])]
