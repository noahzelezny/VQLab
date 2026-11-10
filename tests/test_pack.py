"""build/pack.py: a staged artifact packs its base and keeps its stages.

The tiny staged qwen3_5_moe's base codes are unpacked d4-K16 (4 bits, a
packable width); its refinement stages' codes are always packed already
(refine_write) and are no VQ module of their own. CPU only."""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from vqlab.build import pack
from vqlab.core.artifacts import staged_bundle
from vqlab.core.artifacts.artifact import Artifact
from vqlab.fit.refine_write import is_stage_key
from vqlab.util.fs import read_json


def test_packable_never_names_a_stage(staged_artifact):
    mods = pack._packable(Artifact.open(staged_artifact))
    assert mods and not any(is_stage_key(f"{m}.codes") for m in mods)


def test_pack_keeps_a_staged_artifact_staged(staged_artifact, tmp_path, cpu):
    out = tmp_path / "packed"
    assert pack.main(["--src", str(staged_artifact), "--out", str(out),
                      "--vision-config-from", ""]) == 0
    src, got = Artifact.open(staged_artifact), Artifact.open(out)
    cfg, before = read_json(out / "config.json"), read_json(staged_artifact / "config.json")
    assert cfg["vq_stages"] == before["vq_stages"]
    assert set(cfg["vq_modules"]) == set(before["vq_modules"])
    assert all(e["pack_bits"] == 4 for e in cfg["vq_modules"].values())
    assert staged_bundle.split((out / "model.py").read_text())[1]
    stages = [k for k in src.index if is_stage_key(k)]
    assert stages and set(stages) <= set(got.index)
    for k in stages:                                  # stage tensors pass through
        a = mx.load(str(staged_artifact / src.index[k]))[k]
        b = mx.load(str(out / got.index[k]))[k]
        assert a.dtype == b.dtype and np.array_equal(np.array(a), np.array(b)), k
