"""An artifact's index total_size checked against its shards' tensor bytes,
its whole-model bits per weight and the name check, and `size_report`, the
one dict `vqlab size --json` and `api.artifact_size` both return.

The library half of `vqlab size` (the command is ship/size.py). It sits in
core so `check-release` (gate) can read the same numbers the same way.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import re
from typing import NamedTuple

from vqlab.util.fs import GIB

# a packed affine / VQ code word: its shape is not the weight's
PACKED_DTYPES = ("U32",)
# safetensors dtypes of weights (F16, F32, F8_E4M3, BF16...); integer buffers are not
FLOAT_DTYPE_PREFIXES = ("F", "BF")
# a rung's name carries its rate to one decimal (maintainer, 2026-11-13), so a
# computed figure within half a step of it IS the name
NAME_BPW_TOLERANCE = 0.05
_NAME_BPW = re.compile(r"(\d+(?:\.\d+)?)bpw")


def index_total_size(path) -> tuple:
    """(have, want, state) for the index's metadata.total_size against the
    shards' tensor bytes. state is "ok", "missing" or "stale by +x.xx GiB".
    Shared by `size --check-index` and `check-release`, so both gates read
    the same number the same way."""
    from vqlab.core.artifacts.artifact import Artifact, tensor_bytes
    art = Artifact.open(path)
    doc = json.loads((pathlib.Path(path) / "model.safetensors.index.json").read_text())
    have = (doc.get("metadata") or {}).get("total_size")
    want = tensor_bytes(art.dir, art.shards)
    state = "ok" if have == want else ("missing" if have is None else
                                       f"stale by {(have - want) / GIB:+.2f} GiB")
    return have, want, state


class TextBpw(NamedTuple):
    """The text model's stored bytes over its weights (`text_bpw`): the
    whole model, and the VQ-coded surface alone."""
    text_bytes: int
    text_params: int
    vq_bytes: int
    vq_params: int

    @property
    def bpw(self) -> float:
        """Whole-model bits per weight: what a rung's name carries."""
        return 8 * self.text_bytes / self.text_params if self.text_params else 0.0

    @property
    def vq_bpw(self) -> float:
        """Bits per weight of the VQ-coded tensors alone (codes, codebooks, scales)."""
        return 8 * self.vq_bytes / self.vq_params if self.vq_params else 0.0


def text_bpw(path) -> TextBpw:
    """Whole-model text bits per weight, from the artifact's own headers:
    every text tensor's stored bytes x 8 over every text weight (tower and
    MTP head excluded: `tensor_class`; GLM's MTP layer is spelled as an
    ordinary layer and cannot be told apart by name, so it IS counted).
    A weight is counted at its ORIGINAL shape whatever stores it: an affine
    module (affine, mxfp4) by its scales x group size, a VQ linear by its
    config entry's (experts, out, in) -- so a skip-zero rung's dropped dead
    rows still count -- and a VQ table (PLE n-gram shards, a dense
    vq_embed) by its `vq_tables` shape. Refinement stages (`vq_stages`) add
    bytes to their base module's VQ surface and no weights. Any other float
    tensor counts by its own shape; integer buffers (routing tables, PLE
    offsets) are bytes but no weights. ValueError for what it cannot count
    honestly: VQ tensors (or a packed word) no config entry explains, or a
    VQ entry its own tensors contradict."""
    from vqlab.core.artifacts.artifact import VQ_LEAVES, Artifact, tensor_class
    art = Artifact.open(path)
    head = {k: v for s in art.shards for k, v in art.header(s).items()
            if k in art.index and tensor_class(k) == "text"}

    def nbytes(keys) -> int:
        return sum(head[k]["data_offsets"][1] - head[k]["data_offsets"][0] for k in keys)
    tables, stages = art.vq_tables, art.stage_modules
    params = vq_bytes = vq_params = 0
    counted: set[str] = set()
    for m, names in art.modules.items():
        keys = [k for k in names if k in head]
        lin = art.linear(m) if keys else None
        if lin is not None and lin.kind != "plain":
            if lin.kind == "vq":
                by_input = art.vq_entries[m].get("by_input")     # one stored row an input
                _check_rows(art, m, lin.shape[0], lin.shape[2 if by_input else 1])
            experts, out, in_d = lin.shape
            # a non-text sibling (Vision-Exp's gate.bias_vl) is the tower's
            n, stored = max(experts, 1) * out * in_d, [k for k in lin.stored if k in head]
        elif keys and m in tables:
            _check_rows(art, m, 1, tables[m][0])
            n, stored = math.prod(tables[m]), keys
        elif keys and m in stages:
            n, stored = 0, keys
        else:
            continue
        params += n
        counted.update(stored)
        if lin is None or lin.kind == "vq":
            vq_params += n
            vq_bytes += nbytes(stored)
    for k in sorted(head.keys() - counted):
        dtype = head[k]["dtype"]
        if k.rsplit(".", 1)[-1] in VQ_LEAVES or dtype in PACKED_DTYPES:
            raise ValueError(f"{k}: a {dtype} {'VQ' if dtype not in PACKED_DTYPES else 'packed'} "
                             "tensor with no VQ or quantization entry; its weight count "
                             "is unknown")
        if dtype.startswith(FLOAT_DTYPE_PREFIXES):
            params += math.prod(head[k]["shape"])
    return TextBpw(nbytes(head), params, vq_bytes, vq_params)


def _check_rows(art, module: str, experts: int, out: int) -> None:
    """ValueError when a VQ entry's (experts, out) -- a table's (1, rows) --
    disagrees with what its tensors store: `vq_scales` [.., out, groups]
    (leading dim the experts), or a skip-zero module's `sz_shape` [experts,
    out, ...] (its stored rows are only the live ones, so its scales cannot
    say)."""
    if (sz := f"{module}.sz_shape") in art.index:
        got = tuple(art.int_tensor(sz)[:2])
    elif (sc := art.shapes.get(f"{module}.vq_scales")) is not None:
        got = (sc[0] if len(sc) == 3 else 1, sc[-2])
    else:
        return
    if got != (max(experts, 1), out):
        raise ValueError(f"{module}: config entry says {max(experts, 1)} x {out} rows, "
                         f"its tensors store {got[0]} x {got[1]}")


def name_bpw(name: str) -> float | None:
    """The rate a rung's directory name carries (`...-VQ-3.2bpw`), None if none."""
    m = _NAME_BPW.findall(pathlib.Path(name).name)
    return float(m[-1]) if m else None


def name_check(path) -> tuple[float | None, float, str]:
    """(named, computed, state) for an artifact's directory name (`.` and `..`
    normalised, a symlinked pin keeps its own name) against its whole-model
    bpw: state "ok", "off by +x.xx" or
    "no bpw in name"."""
    named, got = name_bpw(os.path.normpath(pathlib.Path(path).absolute())), text_bpw(path).bpw
    if named is None:
        return None, got, "no bpw in name"
    delta = got - named
    return named, got, ("ok" if abs(delta) < NAME_BPW_TOLERANCE else f"off by {delta:+.2f}")


def size_report(path) -> dict:
    """What `vqlab size --json` and `api.artifact_size` both return: `sizes`
    (text / tower / MTP / download) with their running totals, the index
    check (None for an unindexed artifact), and the whole-model and
    VQ-surface bpw -- or `bpw_error` saying why they cannot be counted."""
    from vqlab.core.artifacts.artifact import sizes
    s = dict(sizes(path))
    s["mtp_total"] = s["mtp"] + s["mtp_sidecar"]
    s["text_plus_tower"] = s["text"] + s["tower"]
    s["text_plus_tower_plus_mtp"] = s["text"] + s["tower"] + s["mtp_total"]
    try:
        have, want, state = index_total_size(path)
        s["index"] = {"total_size": have, "tensor_bytes": want, "state": state}
    except (OSError, ValueError, KeyError):
        s["index"] = None          # an unindexed (single-shard) artifact
    try:
        r = text_bpw(path)
    except (ValueError, KeyError) as e:
        s["bpw_error"] = str(e)
    else:
        s.update(text_params=r.text_params, whole_model_bpw=round(r.bpw, 4),
                 vq_params=r.vq_params, vq_bpw=round(r.vq_bpw, 4))
    return s
