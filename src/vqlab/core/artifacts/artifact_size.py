"""An artifact's index total_size checked against its shards' tensor bytes,
and its whole-model bits per weight.

The library half of `vqlab size` (the command is ship/size.py). It sits in
core so `check-release` (gate) can read the same numbers the same way.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
from typing import NamedTuple

from vqlab.util.fs import GIB

# a packed affine / VQ code word: its shape is not the weight's
PACKED_DTYPES = ("U32",)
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
    MTP head excluded: `tensor_class`). A weight is counted at its ORIGINAL
    shape whatever stores it: an affine module by its scales x group size,
    a VQ linear by its config entry's (experts, out, in) -- so a skip-zero
    rung's dropped dead rows still count -- and a VQ table (PLE n-gram
    shards, a dense vq_embed) by its `vq_tables` shape; anything else by its
    own shape. A packed tensor none of those explains raises ValueError
    rather than being billed as one weight per word."""
    from vqlab.core.artifacts.artifact import Artifact, tensor_class
    art = Artifact.open(path)
    head = {k: v for s in art.shards for k, v in art.header(s).items()
            if k in art.index and tensor_class(k) == "text"}

    def nbytes(keys) -> int:
        return sum(head[k]["data_offsets"][1] - head[k]["data_offsets"][0] for k in keys)
    tables = art.vq_tables
    params = vq_bytes = vq_params = 0
    counted: set[str] = set()
    for m, names in art.modules.items():
        keys = [k for k in names if k in head]
        lin = art.linear(m) if keys else None
        if lin is not None and lin.kind != "plain":
            experts, out, in_d = lin.shape
            n, stored = max(experts, 1) * out * in_d, lin.stored
        elif keys and m in tables:
            n, stored = math.prod(tables[m]), keys
        else:
            continue
        params += n
        counted.update(stored)
        if lin is None or lin.kind == "vq":
            vq_params += n
            vq_bytes += nbytes(stored)
    for k in head.keys() - counted:
        if head[k]["dtype"] in PACKED_DTYPES:
            raise ValueError(f"{k}: a packed {head[k]['dtype']} tensor with no quantization "
                             "or VQ entry; its weight count is unknown")
        params += math.prod(head[k]["shape"])
    return TextBpw(nbytes(head), params, vq_bytes, vq_params)


def name_bpw(name: str) -> float | None:
    """The rate a rung's directory name carries (`...-VQ-3.2bpw`), None if none."""
    m = _NAME_BPW.findall(pathlib.Path(name).name)
    return float(m[-1]) if m else None


def name_check(path) -> tuple[float | None, float, str]:
    """(named, computed, state) for an artifact's directory name against its
    whole-model bpw: state "ok", "off by +x.xx" or "no bpw in name"."""
    named, got = name_bpw(str(path)), text_bpw(path).bpw
    if named is None:
        return None, got, "no bpw in name"
    delta = got - named
    return named, got, ("ok" if abs(delta) < NAME_BPW_TOLERANCE else f"off by {delta:+.2f}")
