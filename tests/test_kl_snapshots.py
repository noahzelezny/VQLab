"""score/kl_snapshots.py: a tiny distill run's snapshots exported (and
reused), handed to ONE kl-ladder call (faked: it is the GPU step), and
paired against the base's arrays into one step x corpus table."""
import json

import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import save_file

from vqlab.fit import distill_train, vq_train
from vqlab.fit.targets import Targets
from vqlab.score import kl_snapshots as KS
from vqlab.selftest import synthetic_model as sm
from vqlab.util.fs import write_json

BUILD = {"mlx": "0.31.2", "mlx_lm": "0.31.3", "arch_sha256": "aa", "scorer_variant": None}
CORPORA = ["code", "prose"]


@pytest.fixture(autouse=True)
def _cpu():
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


def _run(tmp_path):
    """A finished 4-step run with snapshots at 2 and 4, and its base."""
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    base = sm.save_tiny_artifact(student, tmp_path / "base")
    rows = np.random.default_rng(1).integers(0, sm.DISTILL_VOCAB, (4, 32)).astype(np.int32)
    cache = sm.tiny_targets(teacher, rows, tmp_path / "targets")
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    cfg = distill_train.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=4, lr=1e-2,
                                    batch_size=2, ckpt_every=4, snapshot_every=2)
    run = tmp_path / "run"
    run.mkdir()
    distill_train.train(student, Targets.load(cache), run, cfg, [], lambda *_a: None)
    write_json(run / distill_train.RUN_JSON, distill_train.run_record(
        base, cache, [], cfg, distill_train.masters(student)[1]))
    return run


def _arrays(d, name, kl, cache):
    """A per-position array per corpus with a pairable sidecar."""
    d.mkdir(exist_ok=True)
    for c in CORPORA:
        f = d / f"{name}__{c}.safetensors"
        save_file({"kl_millinats": np.array(kl, np.float32)}, str(f))
        (d / (f.name + ".json")).write_text(json.dumps({
            "kl_positions": len(kl), "numerics": BUILD,
            "kl_cache": {"dir": str(cache), "tokens_sha256": "t",
                         "teacher_head_sha256": "h", "teacher_bytes": 1}}))


def test_snapshots_export_once_score_in_one_ladder_and_pair_against_the_base(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    run = _run(tmp_path)
    assert KS.kept_steps(run) == [2, 4]
    cache = tmp_path / "corpus-cache"
    cache.mkdir()
    save_file({"tokens": np.array([[5, 6, 7, 5, 6, 9, 7]], np.int32)},
              str(cache / "tokens.safetensors"))
    _arrays(tmp_path / "base-pp", "base", [10.0] * 6, cache)
    calls = []

    def ladder(caches, rungs, per_pos, out):
        calls.append(dict(rungs))
        for name, d in rungs.items():
            assert (d / "model.safetensors").exists()
            _arrays(per_pos, name, [9.0, 9.0, 9.0, 5.0, 9.0, 9.0], cache)
    monkeypatch.setattr(KS, "run_ladder", ladder)
    argv = ["--run", str(run), "--cache", f"code={cache}", "--cache", f"prose={cache}",
            "--ref-per-pos", f"{tmp_path / 'base-pp'}:base", "--split", "copy"]
    assert KS.main(argv) == 0
    assert list(calls[0]) == ["step2", "step4"]
    out = capsys.readouterr().out
    assert "-16.67%" in out and "-50.00%" in out and "-10.00%" in out   # whole, copy, first
    exported = KS.export_dir(run, 2) / "model.safetensors"
    stamp = exported.stat().st_mtime_ns
    assert KS.main(argv) == 0                                     # exports reused
    assert exported.stat().st_mtime_ns == stamp
    assert (run / KS.PER_POS / "base__code.safetensors").is_symlink()


def test_a_run_without_snapshots_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="kept no snapshots"):
        KS.main(["--run", str(tmp_path), "--cache", "code=c", "--ref-per-pos", "d:base"])
