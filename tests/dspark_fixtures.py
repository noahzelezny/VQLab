"""Shared tiny fixtures for the fit/dspark tests: a random qwen3_5_moe trunk
(tests/tiny_models), its artifact dir, an init sidecar, and a token dataset
written in fit/dspark_data's layout. One home, so no test imports another."""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np
from tiny_models import tiny_artifact, tiny_factory

from vqlab.fit import dspark_data as data
from vqlab.fit import dspark_drafter as dd

VOCAB = 96              # tiny_models.TINY
NOISE = VOCAB - 1
BLOCK = 4
TARGETS = (0, 1)        # both layers of the 2-layer trunk (the last one via the final norm)
RANK = 4
INTER = 24
WINDOW = 4


class Tiny(NamedTuple):
    trunk: dd.Trunk
    artifact: Path
    init: Path


def tiny(root: Path, window: int = WINDOW, targets: tuple[int, ...] = TARGETS,
         stages: int = 2, target_norm: bool = False) -> Tiny:
    """The trunk (frozen, CPU) + its artifact dir + a seeded init sidecar."""
    mx.set_default_device(mx.cpu)
    cfg, build, weights = tiny_factory(True)
    art = root / "trunk"
    if not art.exists():
        tiny_artifact(art, cfg, weights)
    model = build()
    model.freeze()
    name = f"init-{window}-{len(targets)}-{stages}{'-tn' if target_norm else ''}.safetensors"
    init = dd.init_sidecar(art, root / name, 1234, BLOCK, targets, window, NOISE, RANK, INTER,
                           stages, target_norm)
    return Tiny(dd.Trunk.of(model), art, init)


def drafter(t: Tiny) -> dd.Drafter:
    d = dd.from_sidecar(t.trunk, t.init)
    dd.warm_start(d, None)
    return d


def dataset(d: Path, rows: list[tuple[str, int, int]], seed: int = 0) -> Path:
    """A dspark_data dir of random rows: (run_id, request length, completion length)."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    toks, spans, recs, pos = [], [], [], 0
    for i, (run, req, comp) in enumerate(rows):
        n = req + comp
        toks.append(rng.integers(0, NOISE, n).astype(np.int32))
        spans.append(np.r_[np.zeros(req, np.int8), np.full(comp, 1 + i % 2, np.int8)])
        recs.append({"run_id": run, "model": "m", "split": data.TRAIN if i % 3 else data.VALID,
                     "start": pos, "length": n, "completion": [req, n], "kinds": {}})
        pos += n
    np.save(d / data.TOKENS, np.concatenate(toks))
    np.save(d / data.SPANS, np.concatenate(spans))
    (d / data.ROWS).write_text("".join(json.dumps(r) + "\n" for r in recs))
    return d
