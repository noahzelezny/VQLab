"""fit/refine_mask.py: a pin of a subset of refinement-stage units, and one
composed from two writes over one base, on the tiny qwen3_5_moe of
test_refine_write. A mask must BE a fresh write of its subset: same
config, model.py, index keys and stage bytes; every shard a symlink."""
from __future__ import annotations

import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from test_refine_write import LAYERS, _base, _loaded, _teacher

from vqlab.core.artifacts.artifact import Artifact
from vqlab.fit import refine_mask, refine_write
from vqlab.util.fs import read_json, write_json


def _write(base: Path, teacher: Path, out: Path, layers: str, stages: int, *extra: str) -> Path:
    assert refine_write.main(["--artifact", str(base), "--target", str(teacher),
                              "--out", str(out), "--layers", layers, "--stages", str(stages),
                              "--expert-chunk", "2", *extra]) == 0
    return out


@pytest.fixture(scope="module")
def storage(tmp_path_factory):
    """This module's configured storage: one scratch root for every write
    and pin (the commands refuse an --out outside it)."""
    root = tmp_path_factory.mktemp("mask")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VQLAB_SCRATCH", str(root))
        yield root


@pytest.fixture(scope="module")
def writes(storage):
    root = storage
    base, teacher = _base(root, False), _teacher(root)
    return {"root": root, "base": base, "teacher": teacher,
            "full": _write(base, teacher, root / "full", f"0-{LAYERS - 1}", 2),
            "l0s1": _write(base, teacher, root / "l0s1", "0", 1)}


def _mask(root: Path, name: str, *argv: str) -> Path:
    out = root / name
    assert refine_mask.main([*argv, "--out", str(out)]) == 0
    return out


def _tensors(d: Path) -> dict[str, np.ndarray]:
    a = Artifact(d)
    return {k: np.array(mx.load(str(d / f))[k]) for k, f in a.index.items()}


def _same_artifact(got: Path, want: Path, linked: bool = True) -> None:
    """Config, model.py, every tensor; (linked) every shard of `got` a symlink."""
    assert read_json(got / "config.json") == read_json(want / "config.json")
    assert (got / "model.py").read_text() == (want / "model.py").read_text()
    g, w = _tensors(got), _tensors(want)
    assert g.keys() == w.keys()
    for k in g:
        assert g[k].dtype == w[k].dtype and np.array_equal(g[k], w[k]), k
    if linked:
        assert all((got / f).is_symlink() for f in set(Artifact(got).index.values()))


def test_mask_is_a_fresh_write_of_the_subset(writes):
    pin = _mask(writes["root"], "pin-l0s1", "--source", str(writes["full"]),
                "--layers", "0", "--stages", "1")
    _same_artifact(pin, writes["l0s1"])
    idx = Artifact(pin).index
    for k, f in idx.items():                          # stage shards are full's own files
        if ".stage" in k:
            assert Path(os.path.realpath(pin / f)).parent == writes["full"].resolve()
    rec = read_json(pin / "vqlab_provenance.json")["method"]
    keys = [k for k in idx if ".stage" in k]
    assert rec["stage_bytes"] == Artifact(writes["l0s1"]).stored_bytes(keys) > 0
    assert rec["total_bytes"] == Artifact(writes["l0s1"]).stored_bytes(idx)


def test_mask_of_every_unit_is_the_source(writes):
    pin = _mask(writes["root"], "pin-all", "--source", str(writes["full"]),
                "--layers", f"0-{LAYERS - 1}", "--stages", "2")
    _same_artifact(pin, writes["full"])


def _with_row_alphas(src: Path, out: Path) -> Path:
    """`src` as a stage-alpha row export lays it out: every unit's book shard
    also holds its stage's row alpha, every staged module marked `row_alpha`."""
    a = Artifact(src)
    out.mkdir()
    for f in src.iterdir():
        if f.name.startswith("model-refine-books-") or f.name in (
                "config.json", "model.safetensors.index.json"):
            continue
        (out / f.name).symlink_to(f.resolve())
    idx = dict(a.index)
    for shard in sorted({v for k, v in a.index.items() if k.endswith(".codebook")
                         and refine_write.is_stage_key(k)}):
        tens = dict(mx.load(str(src / shard)))
        m, rest = next(iter(tens)).rsplit(".stage", 1)
        rkey = refine_write.stage_key(m, int(rest.split(".")[0]), refine_write.ROW_ALPHA)
        tens[rkey] = mx.ones((2, 3), dtype=mx.float32)
        mx.save_safetensors(str(out / shard), tens, metadata={"format": "mlx"})
        idx[rkey] = shard
    write_json(out / "model.safetensors.index.json", {"metadata": {}, "weight_map": idx})
    cfg = read_json(src / "config.json")
    for entry in cfg["vq_stages"]["modules"].values():
        entry["row_alpha"] = True
    write_json(out / "config.json", cfg)
    return out


def test_mask_keeps_only_kept_units_row_alphas(writes):
    """A trained (row-alpha) source masks like any other: the kept units'
    row alphas come along, the dropped units' do not, nothing is legacy."""
    src = _with_row_alphas(writes["full"], writes["root"] / "full-ra")
    pin = _mask(writes["root"], "pin-ra-l0s1", "--source", str(src),
                "--layers", "0", "--stages", "1")
    ra = sorted(k for k in Artifact(pin).index if k.endswith("." + refine_write.ROW_ALPHA))
    staged = read_json(pin / "config.json")["vq_stages"]["modules"]
    assert ra == sorted(refine_write.stage_key(m, 0, refine_write.ROW_ALPHA) for m in staged)
    assert all(e["row_alpha"] for e in staged.values())


def test_compose_two_writes_over_one_base(writes):
    """Stage 1 of layer 0 from one write, stages 1-2 of layer 1 from another
    = the same units masked out of the full write."""
    root = writes["root"]
    plan = root / "plan.json"
    plan.write_text(json.dumps([{"layers": "0", "stages": 1, "source": 0},
                                {"layers": "1", "stages": [1, 2], "source": 1}]))
    pin = _mask(root, "pin-composed", "--source", str(writes["l0s1"]),
                "--source", str(writes["full"]), "--plan", str(plan))
    flags = _mask(root, "pin-flags", "--source", str(writes["full"]),
                  "--layers", "0", "--stages", "1", "--layers", "1", "--stages", "2")
    _same_artifact(pin, flags)
    idx = Artifact(pin).index
    for k, f in idx.items():
        if ".stage" in k:
            want = writes["l0s1"] if ".layers.0." in k else writes["full"]
            assert Path(os.path.realpath(pin / f)).parent == want.resolve()
    mods = read_json(pin / "config.json")["vq_stages"]["modules"]
    assert {n: m["stages"] for n, m in mods.items()} == {
        n: 1 if ".layers.0." in n else 2 for n in mods}


@pytest.mark.parametrize("argv, match", [
    (["--layers", "0", "--stages", "3"], "fitted 2"),
    (["--layers", "0", "--stages", "1", "--layers", "0-1", "--stages", "1"], "named twice"),
    (["--layers", "7", "--stages", "1"], "has no stages"),
    (["--layers", "0", "--stages", "0"], ">= 1"),
    (["--layers", "0"], "one --stages"),
])
def test_refuses_bad_units(writes, argv, match):
    with pytest.raises(SystemExit, match=match):
        refine_mask.main(["--source", str(writes["full"]), *argv,
                          "--out", str(writes["root"] / "never")])
    assert not (writes["root"] / "never").exists()


def test_refuses_a_stage_without_the_stages_before_it(tmp_path, writes):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"layers": "0", "stages": [2]}]))
    with pytest.raises(SystemExit, match=r"without stage\(s\) \[1\]"):
        refine_mask.main(["--source", str(writes["full"]), "--plan", str(plan),
                          "--out", str(writes["root"] / "never")])


def test_refuses_an_out_outside_the_configured_storage(tmp_path, writes):
    with pytest.raises(SystemExit, match="outside the configured storage"):
        refine_mask.main(["--source", str(writes["full"]), "--layers", "0", "--stages", "1",
                          "--out", str(tmp_path / "never")])


def test_refuses_a_source_whose_model_py_is_stale(writes):
    """A source whose model.py does not end with the current vq_stage.py
    (rebundled before a runtime change) is refused, nothing written."""
    root = writes["root"]
    stale = _mask(root, "stale", "--source", str(writes["full"]),
                  "--layers", f"0-{LAYERS - 1}", "--stages", "2")
    text = (stale / "model.py").read_text()
    (stale / "model.py").write_text(text.replace("acc = acc + ", "acc = acc - "))
    with pytest.raises(SystemExit, match="rebundle it first"):
        refine_mask.main(["--source", str(stale), "--layers", "0", "--stages", "1",
                          "--out", str(root / "never")])
    assert not (root / "never").exists()


def test_refuses_sources_that_disagree(writes):
    """Another base (other real shards), another codebook seed, an unstaged
    source: none composes with the full write."""
    root = writes["root"]
    other_base = _base(root / "other", False)
    other = _write(other_base, writes["teacher"], root / "other-write", "0", 1)
    seed7 = _write(writes["base"], writes["teacher"], root / "seed7", "0", 1, "--seed", "7")
    for src, match in ((other, "not stages of one base"), (seed7, "codebook d4k16 differs"),
                       (writes["base"], "no vq_stages")):
        with pytest.raises(SystemExit, match=match):
            refine_mask.main(["--source", str(writes["full"]), "--source", str(src),
                              "--layers", "1", "--stages", "1", "--layers", "0",
                              "--stages", "1", "--from", "0", "--from", "1",
                              "--out", str(root / "never")])


def test_a_legacy_module_shard_is_refused_or_copied(writes):
    """A write of an earlier layout (both stages of a module, codes and
    codebooks, in one shard): masking it to stage 1 refuses, --copy-legacy
    writes it."""
    root = writes["root"]
    legacy = _mask(root, "legacy", "--source", str(writes["full"]),
                   "--layers", f"0-{LAYERS - 1}", "--stages", "2")
    idx = Artifact(legacy).index
    n = min(read_json(legacy / "config.json")["vq_stages"]["modules"])
    both = {k: mx.load(str(legacy / idx[k]))[k] for s in range(2)
            for k in refine_write.unit_keys(n, s)}
    for k in both:
        (legacy / idx[k]).unlink(missing_ok=True)
    mx.save_safetensors(str(legacy / "model-refine-stages-legacy.safetensors"), both)
    write_json(legacy / "model.safetensors.index.json", {"metadata": {}, "weight_map": {
        **idx, **dict.fromkeys(both, "model-refine-stages-legacy.safetensors")}})
    argv = ["--source", str(legacy), "--layers", "0", "--stages", "1"]
    with pytest.raises(SystemExit, match="--copy-legacy"):
        refine_mask.main([*argv, "--out", str(root / "never")])
    pin = _mask(root, "pin-legacy", *argv, "--copy-legacy")
    _same_artifact(pin, writes["l0s1"], linked=False)


@pytest.mark.gpu
def test_masked_pin_serves_what_the_fresh_write_serves(writes):
    pin = _mask(writes["root"], "pin-serve", "--source", str(writes["full"]),
                "--layers", "0", "--stages", "1")
    ids = mx.array([[1, 2, 3, 4, 5]])
    assert np.array_equal(np.array(_loaded(pin)(ids)), np.array(_loaded(writes["l0s1"])(ids)))
