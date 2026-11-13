"""score/kl_snapshots.py: a tiny distill run's snapshots exported (and
reused), handed to ONE kl-ladder call (faked: it is the GPU step), and
paired against the base's arrays into one step x corpus table."""
import json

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


pytestmark = pytest.mark.usefixtures("cpu")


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


def _caches(tmp_path):
    cache = tmp_path / "corpus-cache"
    cache.mkdir()
    save_file({"tokens": np.array([[5, 6, 7, 5, 6, 9, 7]], np.int32)},
              str(cache / "tokens.safetensors"))
    _arrays(tmp_path / "base-pp", "base", [10.0] * 6, cache)
    return cache


def _fake_ladder(monkeypatch, cache):
    calls = []

    def ladder(caches, rungs, per_pos, out, tuned, force_memory=False, allow_unvalidated=False):
        calls.append((dict(rungs), dict(tuned)))
        out.write_text("{}")                     # kl-ladder's --out
        for name in rungs:
            _arrays(per_pos, name, [9.0, 9.0, 9.0, 5.0, 9.0, 9.0], cache)
    monkeypatch.setattr(KS, "run_ladder", ladder)
    return calls


def _argv(run, cache, tmp_path, *more):
    return ["--run", str(run), "--cache", f"code={cache}", "--cache", f"prose={cache}",
            "--ref-per-pos", f"{tmp_path / 'base-pp'}:base", *more]


def test_snapshots_score_in_place_in_one_ladder_and_pair_against_the_base(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    run = _run(tmp_path)
    assert KS.kept_steps(run) == [2, 4]
    # a pipelined run keeps its snapshots in its stage sub-runs (the same steps in each)
    pipe = tmp_path / "pipe" / distill_train.STAGES_DIR
    for name in ("0-1", "1-2"):
        (pipe / name / distill_train.SNAPSHOT_DIR).mkdir(parents=True)
        (pipe / name / distill_train.SNAPSHOT_DIR / "step_000003.safetensors").touch()
    assert KS.kept_steps(tmp_path / "pipe") == [3]
    cache = _caches(tmp_path)
    calls = _fake_ladder(monkeypatch, cache)
    assert KS.main(_argv(run, cache, tmp_path, "--split", "copy")) == 0
    rungs, tuned = calls[0]
    assert list(rungs) == ["step2", "step4"]
    assert set(rungs.values()) == {tmp_path / "base"}          # the base, no export
    assert tuned == {"step2": f"{run.resolve()}:2", "step4": f"{run.resolve()}:4"}
    assert not (run / KS.EXPORTS).exists()
    out = capsys.readouterr().out
    assert "-16.67%" in out and "-50.00%" in out and "-10.00%" in out   # whole, copy, first
    assert (run / KS.PER_POS / "base__code.safetensors").is_symlink()
    kept = json.loads((run / KS.PAIRS_JSON).read_text())
    assert kept["rows"]["2"]["code"]["pct"] == pytest.approx(-16.67, abs=0.01)
    assert kept["reference"]["name"] == "base" and kept["writes"]["exports"] == 0
    assert kept["ladder_out"] == str(run / KS.LADDER_JSON)
    assert {"measured", "numerics", "code"} <= set(kept)


def test_export_is_opt_in_reused_and_scored_from_the_export(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    run = _run(tmp_path)
    cache = _caches(tmp_path)
    calls = _fake_ladder(monkeypatch, cache)
    assert KS.main(_argv(run, cache, tmp_path, "--export", "2")) == 0
    rungs, tuned = calls[0]
    assert rungs["step2"] == KS.export_dir(run, 2) and list(tuned) == ["step4"]
    exported = KS.export_dir(run, 2) / "model.safetensors"
    stamp = exported.stat().st_mtime_ns
    assert KS.main(_argv(run, cache, tmp_path, "--export", "2")) == 0   # reused
    assert exported.stat().st_mtime_ns == stamp


def test_a_v1_stamped_run_still_exports(tmp_path, monkeypatch):
    """A run.json written before the v2 fingerprint names the same bytes."""
    from vqlab.records import provenance
    from vqlab.util.fs import read_json
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    run = _run(tmp_path)
    rec = read_json(run / distill_train.RUN_JSON)
    rec["artifact_fingerprint"] = provenance.shard_fingerprint(tmp_path / "base", version=1)
    write_json(run / distill_train.RUN_JSON, rec)
    cache = _caches(tmp_path)
    _fake_ladder(monkeypatch, cache)
    assert KS.main(_argv(run, cache, tmp_path, "--export", "2")) == 0
    assert (KS.export_dir(run, 2) / "model.safetensors").exists()


def test_exports_over_the_write_budget_are_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    run = _run(tmp_path)
    cache = _caches(tmp_path)
    calls = _fake_ladder(monkeypatch, cache)
    with pytest.raises(SystemExit, match=r"REFUSED: .*2 export\(s\).*allow-heavy-writes"):
        KS.main(_argv(run, cache, tmp_path, "--export", "2,4", "--max-write-gb", "0"))
    assert not calls and not (run / KS.EXPORTS).exists()
    assert KS.main(_argv(run, cache, tmp_path, "--export", "2,4", "--max-write-gb", "0",
                         "--allow-heavy-writes")) == 0


def test_a_run_that_cannot_score_in_place_exports_every_step_under_the_guard(tmp_path):
    run = _run(tmp_path)
    rec = json.loads((run / distill_train.RUN_JSON).read_text())
    rec["config"]["groups"] = [*rec["config"]["groups"], vq_train.Group.VQ_LATENT.value]
    write_json(run / distill_train.RUN_JSON, rec)
    assert KS.exports_needed(rec, [2, 4], set()) == [2, 4]
    each = KS.distill_export.export_write_bytes(run)
    assert each == (tmp_path / "base" / "model.safetensors").stat().st_size   # the one shard
    got = KS.check_export_writes(run, [2, 4], 1e6, False)
    assert got["total_bytes"] == 2 * each and got["exports"] == 2


def test_a_run_without_snapshots_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="kept no snapshots"):
        KS.main(["--run", str(tmp_path), "--cache", "code=c", "--ref-per-pos", "d:base"])


def test_a_paused_ladder_exits_paused_and_a_failed_one_fails(monkeypatch, tmp_path):
    import subprocess
    for rc, want in ((KS.memory.PAUSED_EXIT, KS.memory.PAUSED_EXIT),
                     (1, "FAIL: kl-ladder exited 1")):
        monkeypatch.setattr(subprocess, "run",
                            lambda cmd, check, rc=rc: subprocess.CompletedProcess(cmd, rc))
        with pytest.raises(SystemExit) as e:
            KS.run_ladder(["c=d"], {"step2": tmp_path}, tmp_path, tmp_path / "o.json", {})
        assert e.value.code == want


def test_base_scores_the_in_place_steps_on_a_pin(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    run = _run(tmp_path)
    pin = tmp_path / "pin"
    pin.mkdir()
    for f in (tmp_path / "base").iterdir():
        (pin / f.name).symlink_to(f.resolve())
    cache = _caches(tmp_path)
    calls = _fake_ladder(monkeypatch, cache)
    assert KS.main(_argv(run, cache, tmp_path, "--base", str(pin))) == 0
    assert set(calls[0][0].values()) == {pin}


def test_base_is_also_what_an_export_reads(tmp_path, monkeypatch):
    import shutil
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    run = _run(tmp_path)
    pin = tmp_path / "pin"
    shutil.copytree(tmp_path / "base", pin)
    cache = _caches(tmp_path)
    calls = _fake_ladder(monkeypatch, cache)
    shutil.rmtree(tmp_path / "base")             # only the copy holds the bytes now
    assert KS.main(_argv(run, cache, tmp_path, "--base", str(pin), "--export", "2")) == 0
    assert calls[0][0] == {"step2": KS.export_dir(run, 2), "step4": pin}
    assert (KS.export_dir(run, 2) / "model.safetensors").exists()


def test_an_export_step_that_is_not_scored_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    run = _run(tmp_path)
    cache = _caches(tmp_path)
    _fake_ladder(monkeypatch, cache)
    with pytest.raises(SystemExit, match="--export 3 not among the steps scored"):
        KS.main(_argv(run, cache, tmp_path, "--steps", "2", "--export", "3"))


def test_a_changed_base_is_refused_before_the_ladder(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    run = _run(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    save_file({"w": np.zeros(4, np.float32)}, str(other / "model.safetensors"))
    cache = _caches(tmp_path)
    calls = _fake_ladder(monkeypatch, cache)
    with pytest.raises(SystemExit, match=r"REFUSED: .* does not hold the bytes"):
        KS.main(_argv(run, cache, tmp_path, "--base", str(other)))
    assert calls == []


def test_an_unvalidated_pair_is_tagged_in_the_snapshot_table():
    r = {"pct": -1.0, "t": -3.0, "unvalidated": True}
    out = KS.format_table({2: {"prose": r}}, "base", ["prose"], ["s2 x prose"])
    assert out.startswith("UNVALIDATED SCORER") and "[U]" in out.splitlines()[-1]
