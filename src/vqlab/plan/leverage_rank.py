"""The layer-leverage ranking rule, mlx-free: the JUMP in traj_rel.

One home for it: layer-leverage's headline (`top_jump`) and alloc-sweep's
order (`rank_layers`) both read a leverage record through here, so they
cannot order layers differently. Never local_rel: isolation damage is
anti-signal for allocation (F95).
"""


def jumps(record: dict | list) -> dict[int, float]:
    """{layer: traj_rel[k] - traj_rel[k-1]} for a leverage record (or a bare
    row list, as old maps were written). The first ranked layer is measured
    against the record's start_rel, the drift it received (the embedding's,
    or 0 after a shared prologue; 0.0 for a record that predates it), so
    embedding drift is not charged to it."""
    rows = record.get("layers", []) if isinstance(record, dict) else record
    prev = record.get("start_rel", 0.0) if isinstance(record, dict) else 0.0
    out = {}
    for row in rows:
        out[row["layer"]] = row["traj_rel"] - prev
        prev = row["traj_rel"]
    return out


def ranked(jump: dict[int, float]) -> list[int]:
    """Layers by jump, largest first."""
    return [layer for layer, _ in sorted(jump.items(), key=lambda kv: -kv[1])]
