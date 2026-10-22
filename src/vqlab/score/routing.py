"""Record or force a top-k MoE router's expert choices, opt-in, per layer.

The instrument behind `vqlab route-probe`: does a quantized student lose its
KL by picking DIFFERENT experts than its teacher? `install` swaps the class of
every top-k sparse-MoE block in a loaded model for a subclass whose call runs
the ARCH'S OWN __call__ unchanged, with the two routing ops it makes
(`mx.argpartition`, then `mx.take_along_axis` on the router probabilities)
answered by a `Probe`:

  record  the ops run as written; their results (top-k indices, router
          probabilities at them) are kept per layer and position and saved.
          The block's output is untouched.
  replay  argpartition returns RECORDED indices; take_along_axis gathers the
          model's own probabilities at them (weights="own": its gate weights,
          renormalized over the forced set by the arch's own code) or returns
          the RECORDED probabilities (weights="recorded").

Nothing is copied from the arch, so every renormalize / cast / combine stays
the runtime's own; the swap is done by the scorer only when asked, and a
model without the probe runs exactly as before. Replaying a model's OWN
record must reproduce its normal output bit for bit -- the self-check
`route-probe` runs before it believes any other arm.

The routing ops are reached through the arch module's global `mx`, which is
swapped for a delegating proxy only for the duration of one block call. Each
call must make exactly one argpartition and one take_along_axis; anything
else (an arch that routes differently) refuses rather than guess.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import mlx.core as mx
import numpy as np

_LAYER = re.compile(r"layers\.(\d+)\.")


class Mode(StrEnum):
    RECORD = "record"
    REPLAY = "replay"


class Weights(StrEnum):
    OWN = "own"              # forced indices, the model's own gate weights over them
    RECORDED = "recorded"    # forced indices and the recorded probabilities


@dataclass
class Probe:
    """Per-layer routing state for one scoring pass (batch 1, positions in
    call order -- the streamed scorer walks each layer's chunks in order)."""
    mode: Mode
    weights: Weights = Weights.OWN
    routes: dict[int, tuple[mx.array, mx.array]] = field(default_factory=dict)
    offset: dict[int, int] = field(default_factory=dict)
    kept: dict[int, list[tuple[mx.array, mx.array]]] = field(default_factory=dict)

    def rows(self, layer: int, n: int) -> tuple[mx.array, mx.array]:
        """The recorded (indices, probabilities) for this layer's next n positions."""
        if layer not in self.routes:
            raise SystemExit(f"route probe: no recorded routing for MoE layer {layer}")
        s0 = self.offset.get(layer, 0)
        inds, probs = self.routes[layer]
        if s0 + n > inds.shape[0]:
            raise SystemExit(f"route probe: layer {layer} asked for positions "
                             f"{s0}..{s0 + n} of a {inds.shape[0]}-position record")
        return inds[s0:s0 + n], probs[s0:s0 + n]

    def keep(self, layer: int, inds: mx.array, probs: mx.array) -> None:
        mx.eval(inds, probs)
        self.kept.setdefault(layer, []).append((inds, probs))

    def advance(self, layer: int, n: int) -> None:
        self.offset[layer] = self.offset.get(layer, 0) + n

    def save(self, path: str | Path, meta: dict[str, str]) -> None:
        """Write the record: `inds.<layer>` [S,k] and `probs.<layer>` [S,k]."""
        arrays = {}
        for layer, parts in sorted(self.kept.items()):
            arrays[f"inds.{layer}"] = mx.concatenate([p[0] for p in parts], axis=0)
            arrays[f"probs.{layer}"] = mx.concatenate([p[1] for p in parts], axis=0)
        mx.save_safetensors(str(path), arrays, metadata=meta)

    def check_consumed(self) -> None:
        """Replay must have used every recorded position of every layer."""
        for layer, (inds, _) in self.routes.items():
            if self.offset.get(layer, 0) != inds.shape[0]:
                raise SystemExit(f"route probe: layer {layer} replayed "
                                 f"{self.offset.get(layer, 0)} of {inds.shape[0]} "
                                 "positions")


def load_routes(path: str | Path) -> dict[int, tuple[mx.array, mx.array]]:
    """A saved record, as {layer: (indices [S,k], probabilities [S,k])}."""
    raw = mx.load(str(path))
    layers = sorted(int(k.split(".")[1]) for k in raw if k.startswith("inds."))
    return {i: (raw[f"inds.{i}"], raw[f"probs.{i}"]) for i in layers}


class _RoutingOps:
    """The arch module's `mx` for one block call: everything delegates to the
    real module except the two routing ops, which the probe answers."""

    def __init__(self, probe: Probe, layer: int, n: int):
        self._probe, self._layer, self._n = probe, layer, n
        self.inds: mx.array | None = None
        self.gathered: mx.array | None = None
        self.calls = {"argpartition": 0, "take_along_axis": 0}

    def __getattr__(self, name: str):
        return getattr(mx, name)

    def argpartition(self, a: mx.array, kth: int, axis: int = -1) -> mx.array:
        self.calls["argpartition"] += 1
        if self._probe.mode is Mode.RECORD:
            return mx.argpartition(a, kth=kth, axis=axis)
        inds = self._probe.rows(self._layer, self._n)[0]
        # the arch slices [..., -k:]; a k-wide array survives that unchanged
        return inds.reshape(*a.shape[:-1], inds.shape[-1])

    def take_along_axis(self, a: mx.array, indices: mx.array, axis: int) -> mx.array:
        self.calls["take_along_axis"] += 1
        self.inds = indices
        if self._probe.mode is Mode.REPLAY and self._probe.weights is Weights.RECORDED:
            probs = self._probe.rows(self._layer, self._n)[1]
            self.gathered = probs.reshape(indices.shape).astype(a.dtype)
        else:
            self.gathered = mx.take_along_axis(a, indices, axis=axis)
        return self.gathered


def _probed_class(cls: type, probe: Probe) -> type:
    module = sys.modules[cls.__module__]
    original = cls.__call__

    def __call__(self, x: mx.array) -> mx.array:
        if x.shape[0] != 1:
            raise SystemExit("route probe: batch 1 only")
        n = x.shape[1]
        ops = _RoutingOps(probe, self.route_probe_layer, n)
        real = module.mx
        module.mx = ops
        try:
            y = original(self, x)
        finally:
            module.mx = real
        if ops.calls != {"argpartition": 1, "take_along_axis": 1}:
            raise SystemExit(f"route probe: {cls.__module__}.{cls.__name__} made "
                             f"routing calls {ops.calls}; expected one of each")
        if probe.mode is Mode.RECORD:
            k = ops.inds.shape[-1]
            probe.keep(self.route_probe_layer, ops.inds.reshape(n, k),
                       ops.gathered.reshape(n, k))
        probe.advance(self.route_probe_layer, n)
        return y

    return type(f"RouteProbed{cls.__name__}", (cls,), {"__call__": __call__})


def install(model, probe: Probe) -> int:
    """Swap every top-k sparse-MoE block of `model` for its probed subclass;
    returns how many. Refuses a model with none (nothing would be measured)."""
    made: dict[type, type] = {}
    n = 0
    for name, mod in model.named_modules():
        cls = type(mod)
        if not (cls.__name__.endswith("SparseMoeBlock") and hasattr(mod, "top_k")
                and hasattr(mod, "gate")):
            continue
        if getattr(mod, "sharding_group", None) is not None:
            raise SystemExit("route probe: a sharded MoE block is not supported")
        m = _LAYER.search(name + ".")
        if m is None:
            raise SystemExit(f"route probe: cannot read a layer index from {name!r}")
        mod.route_probe_layer = int(m.group(1))
        mod.__class__ = made.setdefault(cls, _probed_class(cls, probe))
        n += 1
    if n == 0:
        raise SystemExit("route probe: no top-k sparse-MoE block in this model")
    return n


def disagreement(path_a: str | Path, path_b: str | Path) -> dict[int, float]:
    """Per layer, the fraction of positions whose top-k expert SETS differ
    between two records (order inside the set ignored)."""
    a, b = load_routes(path_a), load_routes(path_b)
    if a.keys() != b.keys():
        raise SystemExit(f"route probe: records cover different layers "
                         f"({sorted(a)} vs {sorted(b)})")
    out = {}
    for layer in sorted(a):
        x, y = np.array(a[layer][0]), np.array(b[layer][0])
        if x.shape != y.shape:
            raise SystemExit(f"route probe: layer {layer} records differ in shape "
                             f"{x.shape} vs {y.shape}")
        out[layer] = float(np.mean(np.any(np.sort(x, axis=-1) != np.sort(y, axis=-1), axis=-1)))
    return out
