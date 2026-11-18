"""fit/distill_train.py: data order, the tempered loss, storage casts, the
state file and loss log, the checkpointer's refusals, tuned_params, and the
end-to-end train / resume / export round trip on a tiny llama."""
import dataclasses
import json

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.core.box import memory
from vqlab.fit import distill_train as T
from vqlab.fit import vq_train
from vqlab.fit.targets import Targets
from vqlab.fit.vq_train import DistillError
from vqlab.records import provenance
from vqlab.selftest import distill_checks
from vqlab.selftest import synthetic_model as sm
from vqlab.util.fs import GIB
from vqlab.util.hashing import sha256_file

pytestmark = pytest.mark.usefixtures("cpu")


def test_batch_rows_is_a_pure_function_of_seed_and_step():
    a = [T.batch_rows(10, 3, 1234, s).tolist() for s in range(10)]
    assert a == [T.batch_rows(10, 3, 1234, s).tolist() for s in range(10)]
    epoch0 = [r for b in a[:3] for r in b] + a[3][:1]
    assert sorted(epoch0) == list(range(10))           # each row once per epoch
    assert a != [T.batch_rows(10, 3, 99, s).tolist() for s in range(10)]


def test_microbatches_split_rows_and_accumulate_weights_them():
    batch = (*(mx.arange(5).reshape(5, 1) for _ in range(3)), None)
    parts = T.microbatches(batch, 2)
    assert [p[0].shape[0] for p in parts] == [3, 2]
    assert len(T.microbatches(batch, 9)) == 5
    acc = {}
    T.accumulate(acc, {"a": mx.array(2.0)}, 0.25)
    T.accumulate(acc, {"a": mx.array(4.0)}, 0.75)
    assert acc["a"].item() == 3.5


def test_objective_weights_positions_and_shares_weight_microbatches():
    rng = np.random.default_rng(1)
    logits = mx.array(rng.normal(size=(2, 4, 12)).astype(np.float32))
    idx = mx.array(np.tile(np.arange(5, dtype=np.int32), (2, 4, 1)))
    lp = mx.array(np.log(np.full((2, 4, 5), 0.19)).astype(np.float16))
    w = mx.array([[1, 1, 0, 0], [0, 0, 0, 1]], dtype=mx.float32)
    for loss in T.Loss:
        obj = T.Objective(1.0, loss)
        kept = mx.stack([logits[0, 0], logits[0, 1], logits[1, 3]])[None]
        kidx, klp = idx[:, :3], lp[:, :3]
        assert float(obj(logits, idx, lp, w)) == pytest.approx(float(obj(kept, kidx, klp)),
                                                               rel=1e-6)
    batch = (mx.zeros((2, 4)), idx, lp, w)
    micro = T.microbatches(batch, 2)
    assert T.shares(micro) == [2 / 3, 1 / 3]
    assert T.shares(T.microbatches((*batch[:3], None), 2)) == [0.5, 0.5]
    assert T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, loss="rest").objective.loss \
        is T.Loss.REST


def test_storage_cast_clamps_fp16():
    p = {"a": mx.array([1e6, -1e6, 0.5]), "b": mx.array([1.0])}
    out = T.storage_cast(p, {"a": mx.float16, "b": mx.bfloat16})
    assert np.isfinite(np.array(out["a"].astype(mx.float32))).all()
    assert out["b"].dtype == mx.bfloat16


def test_state_round_trip_and_old_loss_list_migrates(tmp_path):
    assert T.State.read(tmp_path) is None
    old = {"step": 2, "loss": [[1, 0.5], [2, 0.25]], "canary": [], "best_step": 0,
           "done": False}
    (tmp_path / T.STATE).write_text(json.dumps(old))
    st = T.State.read(tmp_path)
    assert st.step == 2 and st.last_loss == 0.25
    assert T.losses(tmp_path) == [(1, 0.5), (2, 0.25)]
    st.write(tmp_path)
    assert "loss" not in json.loads((tmp_path / T.STATE).read_text())


def test_adam_step_matches_the_optimizer_and_make_adam_initializes():
    p = {"w": mx.array([1.0, 2.0])}
    g = {"w": mx.array([0.5, -0.5])}
    out = T.adam_step(p, g, T.make_adam(1e-2, p))
    assert out["w"].shape == (2,) and not mx.array_equal(out["w"], p["w"]).item()
    assert out["w"][0] < p["w"][0] and out["w"][1] > p["w"][1]


def test_first_adam_step_is_lr_per_element():
    """Bias-corrected Adam (mlx-lm DWQ's): a first step moves each element by
    lr. Uncorrected it moved ~3.2x lr, which on affine scales took
    Qwen3.6-35B-A3B's canary from 343 to 3366 mnats in one step."""
    p = {"w": mx.array([1.0, 2.0, 3.0])}
    g = {"w": mx.array([0.5, -2.0, 1e-6])}
    out = T.adam_step(p, g, T.make_adam(1e-2, p))
    assert mx.allclose(mx.abs(out["w"] - p["w"]), mx.full((3,), 1e-2), rtol=1e-2).item()


def test_affine_lr_scales_only_the_affine_group():
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS | {vq_train.Group.AFFINE},
                        lr=1e-2, affine_lr=1e-4)
    keys = ["m.layers.0.self_attn.q_proj.scales", "m.layers.0.self_attn.q_proj.biases",
            "m.layers.0.mlp.experts.codebook", "m.layers.0.mlp.experts.vq_scales"]
    p = {k: mx.ones((2,)) for k in keys}
    out = T.adam_step(p, {k: mx.ones((2,)) for k in keys}, cfg.adam(p), cfg.lr_scale(p))
    step = {k: float(mx.max(mx.abs(out[k] - p[k])).item()) for k in keys}
    assert step[keys[0]] == pytest.approx(1e-4, rel=1e-2) == step[keys[1]]
    assert step[keys[2]] == pytest.approx(1e-2, rel=1e-2) == step[keys[3]]
    assert T.TrainConfig(groups=vq_train.DEFAULT_GROUPS).lr_scale(keys) == {}



def test_codebook_lr_scales_only_the_codebook_groups():
    """--codebook-lr sets the shared and the per-expert codebooks' lr;
    scales keep --lr, and an unset codebook lr is not recorded."""
    groups = frozenset({vq_train.Group.CODEBOOKS_PER_EXPERT, vq_train.Group.SCALES})
    cfg = T.TrainConfig(groups=groups, lr=1e-6, codebook_lr=1e-5)
    keys = ["m.layers.0.mlp.experts.expert_codebooks", "m.layers.0.attn.q.codebook",
            "m.layers.0.mlp.experts.vq_scales"]
    ten = pytest.approx(10)
    assert cfg.lr_scale(keys) == {keys[0]: ten, keys[1]: ten}
    assert "codebook_lr" not in T.TrainConfig(groups=vq_train.DEFAULT_GROUPS).as_json()

def test_attn_lr_overrides_affine_lr_for_attention_only():
    """--attn-lr sets the attention scales' lr under --affine-lr; the MLP's
    keep --affine-lr, and an unset attn lr is not recorded."""
    groups = frozenset({vq_train.Group.AFFINE_ATTN, vq_train.Group.AFFINE_MLP})
    cfg = T.TrainConfig(groups=groups, lr=1e-5, affine_lr=1e-6, attn_lr=2e-7)
    attn, mlp = "m.layers.3.self_attn.q_proj.scales", "m.layers.3.mlp.shared_expert.up_proj.scales"
    got = cfg.lr_scale([attn, mlp])
    assert got == {attn: pytest.approx(0.02), mlp: pytest.approx(0.1)}
    assert "attn_lr" not in T.TrainConfig(groups=vq_train.DEFAULT_GROUPS).as_json()


def test_lora_lr_scales_only_the_adapters_and_is_recorded_only_when_set():
    groups = frozenset({vq_train.Group.LORA_ATTN, vq_train.Group.NORMS})
    cfg = T.TrainConfig(groups=groups, lr=1e-5, lora_rank=8, lora_alpha=16.0, lora_lr=1e-4)
    a, b = "m.layers.0.self_attn.q_proj.lora_a", "m.layers.0.self_attn.q_proj.lora_b"
    norm = "m.layers.0.input_layernorm.weight"
    assert cfg.lr_scale([a, b, norm]) == {a: pytest.approx(10), b: pytest.approx(10)}
    assert cfg.as_json()["lora_rank"] == 8
    assert "lora_rank" not in T.TrainConfig(groups=vq_train.DEFAULT_GROUPS).as_json()


def test_stage_alpha_lr_scales_only_the_stage_factors_and_is_recorded_only_when_set():
    groups = frozenset({vq_train.Group.STAGE_ALPHA})
    cfg = T.TrainConfig(groups=groups, lr=1e-5, stage_alpha_lr=1e-3)
    f = f"m.layers.0.mlp.switch_mlp.up_proj.{vq_train.STAGE_ALPHA}"
    assert cfg.lr_scale([f, "m.layers.0.input_layernorm.weight"]) == {f: pytest.approx(100)}
    assert cfg.as_json()["stage_alpha_lr"] == 1e-3
    assert "stage_alpha_lr" not in T.TrainConfig(groups=groups).as_json()


def test_bias_correction_is_recorded_so_a_plain_adam_run_does_not_resume_under_it():
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS)
    assert cfg.as_json()["bias_correction"] is True
    assert "affine_lr" not in cfg.as_json()


def test_train_resume_export_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    out = distill_checks.check_train_export(tmp_path)
    assert (out / "vqlab_provenance.json").exists()


def _student_and_targets(tmp_path, rows=4, seq=64):
    rng = np.random.default_rng(5)
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    tokens = rng.integers(0, sm.DISTILL_VOCAB, (rows, seq)).astype(np.int32)
    return student, Targets.load(sm.tiny_targets(teacher, tokens, tmp_path / "targets"))


def test_snapshots_keep_the_params_and_tuned_params_finds_them(tmp_path):
    student, tg = _student_and_targets(tmp_path)
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=4, lr=1e-3, batch_size=2,
                        ckpt_every=4, eval_every=4, canary_stop=False, snapshot_every=2)
    run = tmp_path / "run"
    run.mkdir()
    T.train(student, tg, run, cfg, [], lambda *_a: None)
    assert sorted(p.name for p in (run / T.SNAPSHOT_DIR).iterdir()) == \
        ["step_000002.safetensors", "step_000004.safetensors"]
    last, final = mx.load(str(T.snapshot(run, 4))), T.tuned_params(run, 0)
    assert all(mx.array_equal(last[k], final[k]).item() for k in final)
    early = T.tuned_params(run, 2)
    assert any(not mx.array_equal(early[k], final[k]).item() for k in final)
    assert T.tuned_params(run, 4, T.WholeCheckpointer(run)).keys() == final.keys()
    with pytest.raises(DistillError, match="kept no params"):
        T.tuned_params(run, 3, T.WholeCheckpointer(run))


def test_no_canary_by_default_even_when_canaries_are_given(tmp_path):
    student, tg = _student_and_targets(tmp_path)
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=2, lr=1e-3)
    assert cfg.eval_every == 0
    run = tmp_path / "run"
    run.mkdir()
    st = T.train(student, tg, run, cfg, [tg], lambda *_a: None)
    assert st.step == 2 and st.canary == [] and not (run / T.BEST).exists()


def test_tuned_params_refuses_an_unfinished_run(tmp_path):
    with pytest.raises(DistillError, match="not finished"):
        T.tuned_params(tmp_path, 0)


def test_stage_costs_apportion_the_in_memory_estimate():
    """The layers, head and boundary sum to the in-memory step's seeded
    estimate plus the boundary; a layer costs its own weights' share."""
    weights = {-1: 100 * GIB, 0: 10 * GIB, 1: 30 * GIB}
    c = T.stage_costs(weights, 4096, 1.0, extra=GIB, trained=2 * GIB, boundary=7)
    whole = T.memory_estimate(140 * GIB, 4096, "", extra=GIB, trained=2 * GIB)
    assert abs(sum(c.layers) + c.head - whole) <= 3          # int rounding per term
    fixed = T.ESTIMATE_COEFFS[""][0]
    assert abs(c.layers[1] - c.layers[0] - 20 * GIB * fixed) <= 1
    assert c.stage(0, 1, last=False) == c.layers[0] + 7
    assert c.stage(1, 2, last=True) == c.layers[1] + c.head + 7
    # a batch's hiddens kept plus one microbatch's cotangent, bf16
    assert T.pipeline_boundary_bytes(64, rows=4, seq=10, micro_rows=1) == (4 + 1) * 10 * 64 * 2
    assert T.pipeline_boundary_bytes(64, rows=2, seq=10, micro_rows=8) == (2 + 2) * 10 * 64 * 2


def test_tuned_params_unions_a_pipelined_runs_stages(tmp_path):
    """A pipelined run's params are its stage sub-runs' together (each holds
    only its own layers'), the stages read in layer order; one unfinished
    stage refuses the whole run."""
    for name, key in (("10-20", "model.layers.10.w"), ("0-10", "model.layers.0.w")):
        sub = tmp_path / T.STAGES_DIR / name
        sub.mkdir(parents=True)
        T.save_tensors(sub / T.FINAL, {key: mx.ones(2)})
        T.State(step=3, done=True).write(sub)
    assert [d.name for d in T.stage_runs(tmp_path)] == ["0-10", "10-20"]
    assert sorted(T.tuned_params(tmp_path, 0)) == ["model.layers.0.w", "model.layers.10.w"]
    T.State(step=2).write(tmp_path / T.STAGES_DIR / "10-20")
    with pytest.raises(DistillError, match="not finished"):
        T.tuned_params(tmp_path, 0)
    assert T.stage_runs(tmp_path / "plain") == [tmp_path / "plain"]
    # the initial values and the state read the same way: the stages' union,
    # the first stage's state (every stage logs the same steps)
    for name, key in (("10-20", "model.layers.10.w"), ("0-10", "model.layers.0.w")):
        T.save_tensors(tmp_path / T.STAGES_DIR / name / T.INIT, {key: mx.zeros(2)})
    assert [f.parent.name for f in T.init_files(tmp_path)] == ["0-10", "10-20"]
    assert sorted(T.initial_params(tmp_path)) == ["model.layers.0.w", "model.layers.10.w"]
    assert T.run_state(tmp_path).step == 3 and T.run_state(tmp_path / "plain").step == 0
    assert T.init_files(tmp_path / "plain") == [tmp_path / "plain" / T.INIT]


def test_resume_refuses_a_state_checkpoint_mismatch(tmp_path):
    student, tg = _student_and_targets(tmp_path)
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=2, lr=1e-3, ckpt_every=1,
                        eval_every=5, canary_stop=False)
    run = tmp_path / "run"
    run.mkdir()
    T.train(student, tg, run, cfg, [], lambda *_a: None)
    (run / T.CKPT_DIR / "step_000002.safetensors").unlink()
    with pytest.raises(DistillError, match=r"its checkpoint .* is gone"):
        T.train(student, tg, run, cfg, [], lambda *_a: None)


def test_unfreeze_refuses_when_nothing_matches():
    with pytest.raises(DistillError, match="no parameter"):
        vq_train.unfreeze(sm.tiny_lm(), vq_train.DEFAULT_GROUPS)


def test_run_record_names_inputs_and_dtypes(tmp_path):
    student, _ = _student_and_targets(tmp_path)
    base = sm.save_tiny_artifact(student, tmp_path / "base")
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS)
    rec = T.run_record(base, tmp_path / "targets", [], cfg, T.masters(student)[1])
    assert rec["schema"] == T.RUN_SCHEMA
    assert rec["config"]["groups"] == ["codebooks", "scales"]
    assert set(rec["trainable"]) == set(rec["dtypes"])
    assert rec["dtypes"][rec["trainable"][0]] == "float16"
    T.check_exportable(base, T.flat_trainable(student), rec["trainable"])
    with pytest.raises(DistillError, match="not artifact tensors"):
        T.check_exportable(base, {}, ["nowhere.codebook"])


def test_resume_relogs_losses_a_lost_checkpoint_left_behind(tmp_path):
    student, tg = _student_and_targets(tmp_path)
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, steps=3, lr=1e-3, ckpt_every=2,
                        eval_every=5, canary_stop=False)
    run = tmp_path / "run"
    run.mkdir()
    T.train(student, tg, run, cfg, [], lambda *_a: None)
    whole = T.losses(run)
    # the step-3 checkpoint is lost; its logged loss must not be counted twice
    (run / T.CKPT_DIR / "step_000003.safetensors").unlink()
    T.State(step=2).write(run)
    T.train(student, tg, run, cfg, [], lambda *_a: None)
    assert [s for s, _ in T.losses(run)] == [1, 2, 3] and len(whole) == 3


def _cfg(steps, **over):
    return T.TrainConfig(**{"groups": vq_train.DEFAULT_GROUPS, "steps": steps, "lr": 1e-3,
                            "ckpt_every": 1, "eval_every": 50, "canary_stop": False, **over})


def test_crash_between_checkpoint_and_commit_resumes_and_prunes_the_orphan(tmp_path):
    """The step-3 checkpoint landed but state.json still says 2 (killed
    between the writes): resume from 2, drop the orphan, equal a whole run."""
    student, tg = _student_and_targets(tmp_path)
    whole, run = tmp_path / "whole", tmp_path / "run"
    whole.mkdir()
    run.mkdir()
    init = T.masters(student)[0]
    T.train(student, tg, whole, _cfg(4), [], lambda *_a: None)
    T.apply_params(student, init, T.masters(student)[1])
    T.train(student, tg, run, _cfg(3), [], lambda *_a: None)
    T.State(step=2).write(run)
    orphan = run / T.CKPT_DIR / "step_000003.safetensors"
    assert orphan.exists() and T.WholeCheckpointer(run).params_at(3) is None
    (run / T.CKPT_DIR / "step_000002.partial.safetensors").write_bytes(b"torn")
    T.apply_params(student, init, T.masters(student)[1])
    st = T.train(student, tg, run, _cfg(4), [], lambda *_a: None)
    assert st.step == 4 and not list(run.rglob("*.partial.safetensors"))
    a, b = mx.load(str(whole / T.FINAL)), mx.load(str(run / T.FINAL))
    assert all(mx.array_equal(a[k], b[k]).item() for k in a)


def test_config_records_late_fields_only_when_set():
    base = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS).as_json()
    assert not {"stream", "cpu_stream_load", "device"} & set(base)
    rec = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, cpu_stream_load=True,
                        device="cpu").as_json()
    assert rec["cpu_stream_load"] is True and rec["device"] == "cpu"


def test_a_mismatched_run_record_is_refused(tmp_path):
    student, _ = _student_and_targets(tmp_path)
    base = sm.save_tiny_artifact(student, tmp_path / "base")
    dtypes = T.masters(student)[1]
    rec = T.run_record(base, tmp_path / "targets", [], _cfg(4), dtypes)
    run = tmp_path / "run"
    assert T.check_run_record(run, rec) is False
    run.mkdir()
    (run / T.RUN_JSON).write_text(json.dumps(rec))
    assert T.check_run_record(run, rec) is True
    other = T.run_record(base, tmp_path / "targets", [], _cfg(4, seed=9), dtypes)
    with pytest.raises(DistillError, match="config differ"):
        T.check_run_record(run, other)
    lr = T.run_record(base, tmp_path / "targets", [], _cfg(4, stage_alpha_lr=1e-3), dtypes)
    with pytest.raises(DistillError, match="resume it with --stage-alpha-lr 0"):
        T.check_run_record(run, lr)               # a run recorded before the flag


def test_a_v1_stamped_run_resumes_and_stays_v1(tmp_path):
    from vqlab.records import provenance
    student, _ = _student_and_targets(tmp_path)
    base = sm.save_tiny_artifact(student, tmp_path / "base")
    rec = T.run_record(base, tmp_path / "targets", [], _cfg(4), T.masters(student)[1])
    v1 = provenance.shard_fingerprint(base, version=1)
    run = tmp_path / "run"
    run.mkdir()
    (run / T.RUN_JSON).write_text(json.dumps({**rec, "artifact_fingerprint": v1}))
    assert T.check_run_record(run, rec) is True
    now = json.loads((run / T.RUN_JSON).read_text())
    assert now["artifact_fingerprint"] == v1 and "restamped" not in now
    (run / T.RUN_JSON).write_text(json.dumps({**rec, "artifact_fingerprint": "0" * 16}))
    with pytest.raises(DistillError, match="artifact_fingerprint differ"):
        T.check_run_record(run, rec)


def test_a_watchdog_trip_checkpoints_and_the_rerun_resumes_whole(tmp_path):
    student, tg = _student_and_targets(tmp_path)
    init = T.masters(student)[0]
    whole, run = tmp_path / "whole", tmp_path / "run"
    whole.mkdir()
    run.mkdir()
    T.train(student, tg, whole, _cfg(4, ckpt_every=50), [], lambda *_a: None)
    calls = []

    def trip_at_third_step():
        calls.append(1)
        if len(calls) == 3:
            raise memory.MemoryPressure("test", holders=[])
    T.apply_params(student, init, T.masters(student)[1])
    with pytest.raises(memory.MemoryPressure):
        T.train(student, tg, run, _cfg(4, ckpt_every=50), [], lambda *_a: None,
                watchdog=trip_at_third_step, memory_record={"estimate_gib": 1.0})
    st = T.State.read(run)
    assert st.step == 2 and st.memory["estimate_gib"] == 1.0
    assert st.memory["step_peak_bytes"] >= 0
    T.apply_params(student, init, T.masters(student)[1])
    T.train(student, tg, run, _cfg(4, ckpt_every=50), [], lambda *_a: None)
    a, b = mx.load(str(whole / T.FINAL)), mx.load(str(run / T.FINAL))
    assert all(mx.array_equal(a[k], b[k]).item() for k in a)
    assert T.losses(run) == T.losses(whole)


def test_thermal_pauses_reach_the_state_and_survive_a_resume(tmp_path):
    student, tg = _student_and_targets(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    first = {"estimate_gib": 1.0, "thermal_pauses": []}
    calls = []

    def pause_then_trip():
        calls.append(1)
        if len(calls) == 2:
            first["thermal_pauses"].append({"what": "training", "seconds": 5.0})
        if len(calls) == 3:
            raise memory.MemoryPressure("test", holders=[])
    with pytest.raises(memory.MemoryPressure):
        T.train(student, tg, run, _cfg(4, ckpt_every=50), [], lambda *_a: None,
                watchdog=pause_then_trip, memory_record=first)
    pauses = T.State.read(run).memory["thermal_pauses"]
    assert pauses == [{"what": "training", "seconds": 5.0}]
    again = {"estimate_gib": 1.0, "thermal_pauses": []}
    T.train(student, tg, run, _cfg(4, ckpt_every=50), [], lambda *_a: None,
            memory_record=again)
    assert len(T.State.read(run).memory["thermal_pauses"]) == 1


def test_memory_estimate_reproduces_its_seeds_and_prefers_a_measurement():
    ref = int(17.9 * GIB)       # the 35B VQ the seeds were measured on
    assert T.memory_estimate(ref, 1024) / GIB == pytest.approx(29.0, abs=0.3)
    assert T.memory_estimate(ref, 4096) / GIB == pytest.approx(92.2, abs=0.3)
    assert T.memory_estimate(ref, 4096, "disk") < T.memory_estimate(ref, 4096, "resident")
    assert T.memory_estimate(ref, 4096, measured_peak=10 * GIB) == int(11 * GIB)


def test_the_resident_seed_reproduces_its_measured_rows_with_the_margin():
    """The 2026-10-25 refit: the VQ-3.4 35B (14.49 GiB of shards), resident,
    no flags, measured 27.25 / 41.30 / 58.37 GiB at 4096 / 8192 / 12288
    tokens; the seed with its T^2 attention term gives each, times the
    measured-peak margin."""
    cfg35 = {"hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
             "full_attention_interval": 4}
    res = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, stream="resident")
    w = int(14.49 * GIB)
    for tokens, measured in ((4096, 27.25), (8192, 41.30), (12288, 58.37)):
        est = T.memory_estimate(w, tokens, "resident",
                                extra=T.extra_bytes(res, cfg35, tokens, 248320))
        assert est / GIB == pytest.approx(measured * T.MEASURED_MARGIN, rel=3e-3)


def test_the_resident_seed_prices_the_dense_2b_above_its_measurement():
    """Qwen3.5-2B VQ-4.6 (1.69 GiB, 2048 x 24, 8 heads, the 35B's
    vocabulary), resident, measured 10.33 / 20.71 GiB at 4096 / 8192 on a
    128 GB box: the head's vocabulary term keeps the price above both."""
    cfg2b = {"hidden_size": 2048, "num_hidden_layers": 24, "num_attention_heads": 8,
             "full_attention_interval": 4}
    res = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, stream="resident")
    for tokens, measured in ((4096, 10.33), (8192, 20.71)):
        est = T.memory_estimate(int(1.69 * GIB), tokens, "resident",
                                shape=T.activation_scale(cfg2b), dense=True,
                                extra=T.extra_bytes(res, cfg2b, tokens, 248320)) / GIB
        # at or above the measurement before the margin, and not far above it
        assert measured <= est / T.MEASURED_MARGIN < 1.05 * measured


def test_memory_estimate_scales_activations_by_shape_not_bytes():
    """F215: the 8-bit 35B (35.8 GiB, the VQ one's shape) measured 52.8 GiB
    resident at 4096; the old bytes-scaled slope said 88.5. The estimate
    stays above the measurement and within 1.2x of it, and a half-width
    model's activation term halves."""
    cfg = {"text_config": {"hidden_size": 2048, "num_hidden_layers": 40,
                           "num_attention_heads": 16}}
    shape = T.activation_scale(cfg)
    res = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, stream="resident")
    est = T.memory_estimate(int(35.8 * GIB), 4096, "resident", shape=shape,
                            extra=T.extra_bytes(res, cfg, 4096, 248320)) / GIB
    assert shape == 1.0 and 52.8 < est < 1.2 * 52.8
    half = T.activation_scale({"hidden_size": 1024, "num_hidden_layers": 40})
    w = int(10 * GIB)

    def act(shape=1.0):
        return (T.memory_estimate(w, 4096, "resident", shape=shape)
                - T.memory_estimate(w, 0, "resident", shape=shape))
    assert act(half) * 2 == pytest.approx(act(), abs=4)


def test_the_fused_gates_count_a_moe_students_expert_pairs():
    gates = vq_train.FusedGates(rows=96, pairs=4096)
    assert gates.tokens() == 96 and gates.tokens(8) == 512
    assert gates.tokens(64) == 96                     # the dense gate is the wider
    assert T.parity_tokens(None, 16, 4096, gates.tokens(8)) == 513  # 513 x 8 > 4096
    assert T.experts_per_token({"num_hidden_layers": 2}) == 0


def _bundle_ns(**consts):
    """A bundle's spliced runtime globals: its own baked gate constants."""
    return {"VQ_FUSED_MAX_N": 512, "_LEGACY_FUSED_MAX_N": 4096, "_GEMMSEG_RTILE": 32,
            "_GEMMSEG_PIPE": False, "_GEMMSEG_ACCS": True, **consts}


def test_the_gate_reader_takes_a_bundles_own_constants():
    assert vq_train.fused_gates([_bundle_ns()]).pairs == 512     # ACCS: short cutoff
    assert vq_train.fused_gates([_bundle_ns(_GEMMSEG_ACCS=False)]).pairs == 4096
    assert vq_train.fused_gates([_bundle_ns(_GEMMSEG_PIPE=True)]).pairs == 4096
    assert vq_train.fused_gates([_bundle_ns()], flags=False).pairs == 4096
    older = {"_DENSE_FUSED_MAX_N_PACKED": 96, "_DENSE_FUSED_MAX_N_PLAIN": 12}
    assert vq_train.fused_gates([older]) == vq_train.FusedGates(96, 0)
    gate = {"_fused_max_n": lambda pb, d: {2: 72, 4: 32}.get(d, 96) if pb else 12,
            "_DENSE_FUSED_MAX_N_BY_D": {2: 72, 4: 32}}
    assert vq_train.fused_gates([gate]).rows == 96


def test_the_gate_reader_agrees_with_the_in_repo_runtime():
    """The reader against the runtime's own gates: every dense geometry's
    _fused_max_n, and vq_switch's dispatch at the reader's pair count."""
    from vqlab.runtime import vq_dense, vq_switch
    gates = vq_train.fused_gates([vars(vq_dense), vars(vq_switch)])
    widest = max(vq_dense._fused_max_n(pb, d) for pb in (0, 1)
                 for d in (0, *vq_dense._DENSE_FUSED_MAX_N_BY_D))
    assert gates.rows == widest
    switch, *_ = sm.tiny_vq_switch()

    class Fused(Exception):
        pass

    def fused(*_a, **_kw):
        raise Fused

    def dispatches_fused(pairs):
        x = mx.zeros((pairs, 1, 1, switch.input_dims), mx.float16)
        idx = mx.zeros((pairs, 1), mx.uint32)
        try:
            switch(x, idx)
        except Fused:
            return True
        except Exception:      # any later path is not the fused one
            return False
        return False
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vq_switch, "_fused", fused)
        mp.setattr(vq_switch, "_PREFILL_EXPAND", "")
        assert dispatches_fused(gates.pairs) and not dispatches_fused(gates.pairs + 1)


def test_the_parity_arm_follows_the_students_own_runtime(monkeypatch):
    """A bundle's VQLinear whose module bakes a wider dense gate: the gate
    is read from it, not from vqlab.runtime, and the recorded arm says so."""
    from vqlab.runtime import vq_dense
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    ns = {"_fused_max_n": lambda _pb, _d: 400, "_DENSE_FUSED_MAX_N_BY_D": {},
          "Base": vq_dense.VQLinear}
    exec("def call(self, x):\n    return Base.__call__(self, x)", ns)
    bundled = type("VQLinear", (vq_dense.VQLinear,), {"__call__": ns["call"]})
    for _, m in student.named_modules():
        if type(m) is vq_dense.VQLinear:
            m.__class__ = bundled
    tokens = np.zeros((1, 300), np.int32)
    rep = T.parity_gate(student, tokens, 16, 1e-2, 8, lambda *a: None)
    assert rep["tokens"] == 300 and rep["arm"] == vq_train.ARM_FUSED_DENSE
    ns["_fused_max_n"] = lambda _pb, _d: 200
    rep = T.parity_gate(student, tokens, 16, 1e-2, 8, lambda *a: None)
    assert rep["tokens"] == 201 and rep["arm"] == vq_train.ARM_GRAPH


def test_parity_gate_records_the_kl_beside_the_logit_diff():
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    tokens = np.zeros((2, 64), np.int32)
    rep = T.parity_gate(student, tokens, 8, 1e-2, 8, lambda *a: None)
    # the tiny student's unpacked VQLinears fuse up to 12 rows: raised to 13
    assert rep["tokens"] == 13 and rep["tol"] == 1e-2 and rep["top_k"] == 8
    assert rep["topk_kl_mnats"] == 0.0 and rep["max_rel_diff"] == 0.0
    assert rep["peak_bytes"] > 0               # parity's own, recorded apart
    assert rep["arm"] == vq_train.ARM_GRAPH and set(rep["arms"]) == {vq_train.ARM_GRAPH}
    short = T.parity_gate(student, tokens[:, :10], 8, 1e-2, 8, lambda *a: None)
    assert short["tokens"] == 10 and short["arm"] == vq_train.ARM_FUSED_DENSE
    assert T.parity_gate(student, tokens, 0, 1e-2, 8, lambda *a: None) == {"skipped": True}


def test_latent_lr_and_memory_cover_the_latents():
    """--latent-lr scales only the vq-latent weights; the memory estimate
    adds the latents' bytes."""
    groups = frozenset({vq_train.Group.VQ_LATENT, vq_train.Group.SCALES})
    cfg = T.TrainConfig(groups=groups, lr=1e-5, latent_lr=1e-4)
    keys = ["m.layers.0.mlp.up_proj.vq_latent", "m.layers.0.mlp.up_proj.vq_scales"]
    assert cfg.lr_scale(keys) == {keys[0]: pytest.approx(10)}
    with_latents = T.memory_estimate(GIB, 1024, latent_bytes=10)
    assert with_latents - T.memory_estimate(GIB, 1024) == 10


@pytest.mark.parametrize("every", [1, 2])
def test_latent_run_logs_its_code_switches_and_exports_codes(tmp_path, every):
    """A vq-latent run (from the reconstruction) re-assigns on its first
    step and every `every` steps, logging the switched fraction per
    re-assignment (0 on the first: the reconstruction names the base's
    codes); its final params carry codes (the latents' exportable form), not
    the latents."""
    rng = np.random.default_rng(5)
    teacher = sm.tiny_lm()
    student, names = sm.tiny_vq_student(teacher)
    vq_train.init_latents(student, vq_train.LatentInit.RECON)
    groups = frozenset({vq_train.Group.VQ_LATENT, vq_train.Group.SCALES})
    vq_train.unfreeze(student, groups)
    tokens = rng.integers(0, sm.DISTILL_VOCAB, (4, 64)).astype(np.int32)
    tg = Targets.load(sm.tiny_targets(teacher, tokens, tmp_path / "targets"))
    cfg = T.TrainConfig(groups=groups, steps=4, lr=1e-3, batch_size=2, ckpt_every=4,
                        reassign_every=every)
    run = tmp_path / "run"
    run.mkdir()
    T.train(student, tg, run, cfg, [], lambda *_a: None)
    log = [json.loads(ln) for ln in (run / T.CODE_LOG).read_text().splitlines()]
    assert [r["step"] for r in log] == list(range(1, 5, every))
    assert log[0]["changed_vs_base"] == 0
    final = T.tuned_params(run, 0)
    assert {k.rsplit(".", 1)[-1] for k in final} == {"codes", "vq_scales"}
    assert len(final) == 2 * len(names)
    moved = [json.loads(ln) for ln in (run / T.LOSS_LOG).read_text().splitlines()]
    assert [r["step"] for r in moved] == [1, 2, 3, 4]
    assert all(0 < r["latent_moved"] <= 1 for r in moved)     # fp32 latents all move


def test_stochastic_rounding_keeps_sub_ulp_updates_and_is_keyed():
    """A bf16 latent stepped 100 times by 1e-4 (an eighth of its ulp at 1.0)
    moves by ~0.01 under stochastic rounding and not at all under nearest;
    the rounding is a pure function of (seed, step, key)."""
    def walk(rounding):
        y = mx.ones((20000,), mx.bfloat16)
        for step in range(100):
            y = T.to_storage(y.astype(mx.float32) + 1e-4, mx.bfloat16, rounding,
                             T.rounding_key(1234, step, "k"))
        return y
    mean = walk("stochastic").astype(mx.float32).mean().item()
    assert mean == pytest.approx(1.01, abs=2e-3)
    assert mx.array_equal(walk("nearest"), mx.ones((20000,), mx.bfloat16)).item()
    x = mx.random.normal((64,))
    a, b = (T.to_storage(x, mx.bfloat16, "stochastic", T.rounding_key(1, 2, "k"))
            for _ in range(2))
    assert mx.array_equal(a, b).item()


@pytest.mark.parametrize("opt", ["sgd", "sign"])
def test_stateless_latent_opt_keeps_no_moments(opt):
    """--latent-opt sgd/sign: a latent moves by lr*g or lr*sign(g) at the
    latent lr, keeps its dtype, and Adam holds state only for the rest."""
    groups = frozenset({vq_train.Group.VQ_LATENT, vq_train.Group.SCALES})
    cfg = T.TrainConfig(groups=groups, lr=1e-3, latent_lr=0.5, latent_opt=opt,
                        latent_dtype="bf16", latent_rounding="nearest")
    lat, sc = "m.layers.0.mlp.up_proj.vq_latent", "m.layers.0.mlp.up_proj.vq_scales"
    params = {lat: mx.array([1.0, 1.0, 1.0], mx.bfloat16), sc: mx.ones((2,))}
    grads = {lat: mx.array([0.25, -2.0, 0.0], mx.bfloat16), sc: mx.ones((2,))}
    adam = cfg.adam(params)
    assert cfg.adam_keys(params) == [sc]
    new = T.optimizer_step(params, grads, adam, cfg, 1)
    want = [0.875, 2.0, 1.0] if opt == "sgd" else [0.5, 1.5, 1.0]
    assert new[lat].dtype == mx.bfloat16
    assert new[lat].astype(mx.float32).tolist() == want
    assert all(lat not in k for k in dict(tree_flatten(adam.state)))
    assert new[sc].dtype == mx.float32 and mx.all(new[sc] < 1).item()


def test_optimizer_step_tallies_the_latent_elements_that_moved():
    """A sign step of 1e-4 on bf16 latents near 1.0 (under half an ulp):
    nearest rounding moves none, stochastic some; the tally counts only
    latents."""
    groups = frozenset({vq_train.Group.VQ_LATENT, vq_train.Group.SCALES})
    lat, sc = "m.layers.0.mlp.up_proj.vq_latent", "m.layers.0.mlp.up_proj.vq_scales"
    params = {lat: mx.ones((4096,), mx.bfloat16), sc: mx.ones((2,))}
    grads = {lat: mx.ones((4096,), mx.bfloat16), sc: mx.ones((2,))}
    for rounding, lo, hi in (("nearest", 0, 0), ("stochastic", 1, 4095)):
        cfg = T.TrainConfig(groups=groups, lr=1e-4, latent_opt="sign", latent_dtype="bf16",
                            latent_rounding=rounding)
        moved = [0, 0]
        T.optimizer_step(params, grads, cfg.adam(params), cfg, 1, moved)
        assert moved[1] == 4096 and lo <= moved[0] <= hi
    assert T.moved_fraction([0, 0]) is None and T.moved_fraction([1, 4]) == 0.25


def test_check_latent_lr_refuses_a_vanishing_bf16_nearest_sign_update():
    """bf16 + nearest + sign at an lr under 2^-9 x median|latent| trains
    nothing: refused; sgd is warned; stochastic rounding, fp32, Adam or an
    lr above the floor pass."""
    groups = frozenset({vq_train.Group.VQ_LATENT})
    bad = T.TrainConfig(groups=groups, lr=1e-4, latent_opt="sign", latent_dtype="bf16",
                        latent_rounding="nearest")
    median = T.latent_median({"a": mx.full((3000,), 0.5, mx.bfloat16),
                              "b": -mx.full((10,), 4.0)})
    assert median == 0.5                       # floor 2^-10 ~ 9.8e-4 > 1e-4
    with pytest.raises(DistillError, match="rounds away"):
        T.check_latent_lr(bad, median, lambda *_a: None)
    said = []
    T.check_latent_lr(dataclasses.replace(bad, latent_opt="sgd"), median, said.append)
    assert len(said) == 1 and "WARNING" in said[0]
    for ok in (dataclasses.replace(bad, latent_rounding="stochastic"),
               dataclasses.replace(bad, latent_dtype="fp32"),
               dataclasses.replace(bad, latent_opt="adam"),
               dataclasses.replace(bad, latent_lr=1e-3)):
        T.check_latent_lr(ok, median, said.append)
    assert len(said) == 1


def test_latent_bytes_per_weight_by_mode():
    """bf16 + a stateless optimizer holds a latent and its codes; Adam adds
    two moments, in memory the gradient tree and Adam's fp32 output tree
    (and its fp32 view of a bf16 latent). fp32 + Adam in memory is the 2B's
    ~20 B/weight."""
    assert T.latent_bytes_per_weight("bf16", "sign", "resident") == 2.5
    assert T.latent_bytes_per_weight("bf16", "adam", "resident") == 6.5
    assert T.latent_bytes_per_weight("fp32", "adam", "") == 20.5
    assert T.latent_bytes_per_weight("bf16", "sign", "") == 4.5
    assert T.latent_bytes_per_weight("bf16", "adam", "") == 16.5
    assert T.latent_bytes_per_weight("fp32", "sgd", "") == 8.5
    # --mlp-chunk: chunked_mlp's fp32 running gradient sum beside a bf16 latent
    assert T.latent_bytes_per_weight("bf16", "sign", "resident", mlp_chunk=True) == 6.5


def test_extra_bytes_bill_the_rest_loss_and_the_kept_boundary_hiddens():
    """--loss rest adds 4 fp32 vocabulary arrays per live position (the
    batch in memory, one row streamed); a streamed run adds every row's
    bf16 hidden at every layer boundary; the tempered in-memory run, what
    the seeds measured, adds nothing."""
    model = {"text_config": {"hidden_size": 64, "num_hidden_layers": 3,
                             "num_attention_heads": 2}}
    rest = T.TrainConfig(groups=frozenset(), batch_size=2, loss="rest", temperature=1.0)
    assert T.extra_bytes(rest, model, 10, 100) == 4 * 2 * 10 * 100 * 4
    assert T.extra_bytes(dataclasses.replace(rest, loss="tempered"), model, 10, 100) == 0
    streamed = dataclasses.replace(rest, stream="resident")
    scores = int(T.STREAMED_SCORE_COPIES * 2 * 10 * 10 * 4)       # the measured T^2 term
    head = 2 * 2 * 10 * 100                                         # its logits + gradient
    assert (T.extra_bytes(streamed, model, 10, 100)
            == 4 * 10 * 100 * 4 + 2 * 3 * 10 * 64 * 2 + scores + head)
    assert T.memory_estimate(GIB, 1024, extra=7) - T.memory_estimate(GIB, 1024) == 7


def test_skipzero_expansion_prices_the_dearest_layers_plain_rows():
    """A skip-zero base's extra is its dearest layer's sz stacks expanded to
    every expert's rows (codes as stored, packed or not, plus fp16 scales);
    the same config without `vq_skipzero` adds nothing."""
    gu = {"experts": 8, "out": 16, "in": 256, "k": 16384, "dim": 8, "group": 64,
          "pack_bits": 14}
    down = {"experts": 8, "out": 256, "in": 16, "k": 256, "dim": 4, "group": 4,
            "pack_bits": 0}
    mods = {f"m.layers.{i}.mlp.switch_mlp.{p}": e for i in (0, 1)
            for p, e in (("gate_proj", gu), ("up_proj", gu), ("down_proj", down))}
    sz = {k: {"experts": v["experts"], "out": v["out"]} for k, v in mods.items()
          if ".layers.0." in k or k.endswith("gate_proj")}
    model = {"text_config": {"hidden_size": 64, "num_hidden_layers": 2,
                             "num_attention_heads": 2}, "vq_modules": mods}
    gu_row, down_row = 32 // 32 * 14 * 4 + 4 * 2, 4 + 4 * 2
    want = 8 * 16 * gu_row * 2 + 8 * 256 * down_row                # layer 0, all three
    assert T.skipzero_expansion_bytes({**model, "vq_skipzero": {"modules": sz}}) == want
    cfg = T.TrainConfig(groups=frozenset(), batch_size=1)
    assert T.extra_bytes(cfg, {**model, "vq_skipzero": {"modules": sz}}, 10, 100) \
        == T.extra_bytes(cfg, model, 10, 100) + want
    assert T.skipzero_expansion_bytes(model) == 0 == T.extra_bytes(cfg, model, 10, 100)


# the 35B's vq-latent at 2-bit d4-K256: ~32.2 G expert weights, 40 layers
Q35 = T.RunSizes(params=4 * 10**8, latent_weights=32_200_000_000,
                 code_bytes=32_200_000_000 // 4, code_count=32_200_000_000 // 4)


def test_write_guard_refuses_disk_paged_latents_on_the_35b():
    """Disk mode rewrites every page every step: the 35B's bf16 latents and
    Adam moments are ~200 GB a step, refused under the default budget;
    --allow-heavy-writes runs it, recorded."""
    groups = frozenset({vq_train.Group.VQ_LATENT, vq_train.Group.SCALES})
    cfg = T.TrainConfig(groups=groups, steps=1000, stream="disk", latent_dtype="bf16")
    est = T.write_estimate(cfg, Q35)
    assert est["checkpoints"] == 1000 and est["per_step_bytes"] > 190e9
    with pytest.raises(DistillError, match="allow-heavy-writes"):
        T.check_writes(est, T.MAX_WRITE_GB, False)
    rec = T.check_writes(est, T.MAX_WRITE_GB, True)
    assert rec["allow_heavy_writes"] and rec["max_write_gb"] == T.MAX_WRITE_GB


def test_write_guard_refuses_disk_paged_expert_lora_on_the_35b():
    """lora-experts at r16 on the 35B is ~1.28 G fp32 adapter params; with
    their Adam moments a checkpoint is ~15 GB, so disk mode checkpointing
    every 50 steps of 1000 is refused under the default budget; resident at
    one checkpoint per 200 steps is not."""
    groups = frozenset({vq_train.Group.LORA_EXPERTS})
    sizes = T.RunSizes(4 * 1_279_500_000, 0, 0, 0)
    disk = T.write_estimate(T.TrainConfig(groups=groups, stream="disk", lora_rank=16), sizes)
    assert disk["per_step_bytes"] > 15e9
    with pytest.raises(DistillError, match="allow-heavy-writes"):
        T.check_writes(disk, T.MAX_WRITE_GB, False)
    resident = T.write_estimate(T.TrainConfig(groups=groups, stream="resident", lora_rank=16,
                                              ckpt_every=200), sizes)
    T.check_writes(resident, T.MAX_WRITE_GB, False)


def test_disk_mode_without_latents_writes_only_at_checkpoints():
    """Disk mode holds a latent-free run's state in memory (DiskPages.hold):
    the 35B's attention LoRA over 300 steps checkpoints every 25 steps, 12
    checkpoints of ~0.3 GB, not 300 (77 GB, refused before the fix)."""
    groups = frozenset({vq_train.Group.LORA_ATTN})
    sizes = T.RunSizes(25_000_000, 0, 0, 0)
    cfg = T.TrainConfig(groups=groups, steps=300, stream="disk", ckpt_every=25)
    est = T.write_estimate(cfg, sizes)
    assert est["checkpoints"] == 12
    T.check_writes(est, T.MAX_WRITE_GB, False)


def test_disk_mode_pages_a_large_trained_state_every_step():
    """A latent-free run whose masters and moments exceed HOLD_MAX_BYTES is
    not held in memory: it pages every step, and the estimate says so."""
    big = T.HOLD_MAX_BYTES // 3 + 1
    assert T.pages_held(T.HOLD_MAX_BYTES // 3, 0)
    assert not T.pages_held(big, 0) and not T.pages_held(1, 1)
    cfg = T.TrainConfig(groups=frozenset({vq_train.Group.LORA_ATTN}), steps=300,
                        stream="disk", ckpt_every=25)
    assert T.write_estimate(cfg, T.RunSizes(big, 0, 0, 0))["checkpoints"] == 300

def test_write_guard_passes_an_in_memory_run_with_rare_checkpoints():
    """Resident bf16 + sign on the 35B checkpointed once (at the end) and
    snapshotted as codes every 200 steps writes one ~81 GB checkpoint (64 GB
    of latents, 16 GB of the codes they run) and six 8 GB code files: over
    50 GB, under a 150 GB budget; checkpointing every 50 steps is refused at
    that budget too."""
    groups = frozenset({vq_train.Group.VQ_LATENT, vq_train.Group.SCALES})
    cfg = T.TrainConfig(groups=groups, steps=1000, stream="resident", latent_dtype="bf16",
                        latent_opt="sign", ckpt_every=1000, snapshot_every=200)
    est = T.write_estimate(cfg, Q35)
    assert est["checkpoints"] == 1 and est["kept_files"] == 6
    assert est["checkpoint_bytes"] - 2 * Q35.code_count == 0.4e9 + 64.4e9 + 0.8e9
    assert 120e9 < est["total_bytes"] < 140e9
    T.check_writes(est, 150, False)
    often = T.write_estimate(dataclasses.replace(cfg, ckpt_every=50), Q35)
    with pytest.raises(DistillError):
        T.check_writes(often, 150, False)


def test_the_35b_in_memory_latent_estimate():
    """The 35B at 2-bit d4-K256 (~11 GiB: 8.05 GB of codes plus the 3.4bpw
    rung's 3.5 GiB of everything else), --stream resident, bf16 latents,
    sign: ~100 GB at 1024 tokens, ~121 GB at 4096: over a 96 GB box, under a
    128 GB one; half the layers (--latent-layers) fit the 96 GB box (~81 GB)."""
    art = 11 * GIB
    per_weight = T.latent_bytes_per_weight("bf16", "sign", "resident")
    def est(tokens, weights):
        return T.memory_estimate(art, tokens, "resident", latent_bytes=int(weights * per_weight))
    at_1k, at_4k, half = est(1024, 32.2e9), est(4096, 32.2e9), est(4096, 16.1e9)
    assert 96e9 < at_1k < at_4k < 125e9 and half < 85e9


def test_init_from_is_part_of_the_run_identity_both_ways(tmp_path):
    student, _ = _student_and_targets(tmp_path)
    base = sm.save_tiny_artifact(student, tmp_path / "base")
    dtypes = T.masters(student)[1]
    plain = T.run_record(base, tmp_path / "targets", [], _cfg(4), dtypes)
    seeded = T.run_record(base, tmp_path / "targets", [], _cfg(4), dtypes,
                          init_from={"run": "r", "step": 2})
    assert "init_from" not in plain and seeded["init_from"]["step"] == 2
    for held, given in ((plain, seeded), (seeded, plain)):
        run = tmp_path / f"run{len(held)}"
        run.mkdir()
        (run / T.RUN_JSON).write_text(json.dumps(held))
        assert T.check_run_record(run, held) is True
        with pytest.raises(DistillError, match="init_from differ"):
            T.check_run_record(run, given)


def test_initial_takes_a_start_and_keeps_it_for_a_resume(tmp_path):
    student, _ = _student_and_targets(tmp_path)
    base, _ = T.masters(student)
    k = min(base)
    start = {k: base[k] + 1}
    init, _ = T.initial(student, tmp_path, start)
    assert mx.array_equal(init[k], start[k]).item()
    assert all(mx.array_equal(init[j], base[j]).item() for j in base if j != k)
    again, _ = T.initial(student, tmp_path)
    assert mx.array_equal(again[k], start[k]).item()


# ---------------------------------------------------------- length buckets
def test_bucket_schedule_holds_tokens_per_step_and_is_a_pure_function_of_seed_and_step():
    s = T.BucketSchedule.plan([8, 16, 32], [10, 6, 3], 4)
    assert s.rows == (4, 2, 1) and s.steps == (3, 3, 3)
    a = [(b, r.tolist()) for b, r in (s.at(1234, k) for k in range(20))]
    assert a == [(b, r.tolist()) for b, r in (s.at(1234, k) for k in range(20))]
    assert a != [(b, r.tolist()) for b, r in (s.at(99, k) for k in range(20))]
    for b, rows in a:
        assert len(rows) == s.rows[b] and max(rows) < s.n_rows[b]


def test_bucket_schedule_gives_each_bucket_steps_in_proportion_to_its_token_mass():
    s = T.BucketSchedule.plan([8, 32], [40, 10], 4)        # mass 320 vs 320
    assert s.rows == (4, 1) and s.steps == (10, 10)
    epoch = [s.at(7, k)[0] for k in range(sum(s.steps))]
    assert epoch.count(0) == 10 and epoch.count(1) == 10
    # every row of every bucket is drawn exactly once in the epoch
    for b in (0, 1):
        drawn = [r for k in range(20) for r in s.at(7, k)[1].tolist() if s.at(7, k)[0] == b]
        assert sorted(drawn) == list(range(s.n_rows[b]))
    assert epoch != [s.at(7, k)[0] for k in range(20, 40)]  # a new order next epoch


def _bucketed_targets(tmp_path, sizes=(8, 16), rows=(4, 2)):
    from vqlab.fit import targets
    rng = np.random.default_rng(5)
    teacher = sm.tiny_lm()
    root = tmp_path / "targets"
    for s, n in zip(sizes, rows, strict=True):
        sm.tiny_targets(teacher, rng.integers(0, sm.DISTILL_VOCAB, (n, s)).astype(np.int32),
                        root / targets.bucket_dir(s))
    targets.write_manifest(root, {"teacher": "t"}, sizes, dict(zip(sizes, rows, strict=True)),
                           0, 0, {})
    return teacher, root


def test_a_bucketed_batch_is_rows_of_one_length_and_a_single_cache_is_unchanged(tmp_path):
    from vqlab.fit import targets
    _, root = _bucketed_targets(tmp_path)
    tg = targets.open_targets(root)
    sched = T.schedule(tg, 2)
    for step in range(8):
        (x, idx, lp, _), seq = T.step_batch(tg, sched, 2, 1234, step)
        assert x.shape[1] == idx.shape[1] == lp.shape[1] == seq
        assert x.shape[0] == {8: 2, 16: 1}[seq]
    single = targets.open_targets(root / targets.bucket_dir(8))
    assert T.schedule(single, 2) is None
    (x, *_), seq = T.step_batch(single, None, 2, 1234, 3)
    assert seq == 8 and np.array_equal(np.array(x), single.tokens[T.batch_rows(4, 2, 1234, 3)])


def test_step_shapes_price_every_bucket_and_the_longest_is_dearest(tmp_path):
    from vqlab.fit import targets
    _, root = _bucketed_targets(tmp_path, (8, 64), (4, 2))
    tg = targets.open_targets(root)
    shapes = T.step_shapes(tg, T.schedule(tg, 2), 2)
    assert shapes == [(8, 2), (64, 1)]
    # the step peak is recorded on the longest row, not the most padded tokens
    assert T.dearest_shape(shapes) == (64, 1)
    assert T.dearest_shape([(2048, 16), (4096, 8), (8192, 4), (18432, 1)]) == (18432, 1)
    est = [T.memory_estimate(GIB, seq * rows) for seq, rows in shapes]
    assert max(est) == est[-1] > est[0]
    streamed = [T.memory_estimate(GIB, seq, "resident") for seq, _ in shapes]
    assert max(streamed) == streamed[-1]
    one = targets.open_targets(root / targets.bucket_dir(8))
    assert T.step_shapes(one, None, 2) == [(8, 2)]


def test_a_bucketed_run_resumes_bit_exact_across_bucket_switches(tmp_path):
    from vqlab.fit import targets
    teacher, root = _bucketed_targets(tmp_path)
    tg = targets.open_targets(root)
    student, _ = sm.tiny_vq_student(teacher)
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    init = T.masters(student)[0]
    whole, run = tmp_path / "whole", tmp_path / "run"
    whole.mkdir()
    run.mkdir()
    T.train(student, tg, whole, _cfg(6, batch_size=2), [], lambda *_a: None)
    seqs = [json.loads(ln)["seq_len"] for ln in (whole / T.LOSS_LOG).read_text().splitlines()]
    assert set(seqs) == {8, 16}                     # the run switched buckets
    T.apply_params(student, init, T.masters(student)[1])
    T.train(student, tg, run, _cfg(3, batch_size=2), [], lambda *_a: None)
    T.apply_params(student, init, T.masters(student)[1])    # the resume must not need it
    st = T.train(student, tg, run, _cfg(6, batch_size=2), [], lambda *_a: None)
    assert st.step == 6
    a, b = mx.load(str(whole / T.FINAL)), mx.load(str(run / T.FINAL))
    assert all(mx.array_equal(a[k], b[k]).item() for k in a)
    assert T.losses(run) == T.losses(whole)


def test_a_bucketed_run_records_its_data_order_and_the_manifest(tmp_path):
    from vqlab.fit import targets
    teacher, root = _bucketed_targets(tmp_path)
    student, _ = sm.tiny_vq_student(teacher)
    base = sm.save_tiny_artifact(student, tmp_path / "base")
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, batch_size=2)
    sched = T.schedule(targets.open_targets(root), 2)
    rec = T.run_record(base, root, [], cfg, T.masters(student)[1], data=sched.as_json())
    assert rec["data"]["sizes"] == [8, 16] and rec["data"]["rows_per_step"] == [2, 1]
    assert rec["targets_meta_sha256"] == sha256_file(root / targets.BUCKETS)
    assert "data" not in T.run_record(base, root / targets.bucket_dir(8), [], cfg,
                                      T.masters(student)[1])


def test_a_bucketed_canary_is_one_pooled_canary_and_records_its_buckets(tmp_path):
    from vqlab.fit import targets
    _, root = _bucketed_targets(tmp_path, (8, 16), (3, 1))
    single = Targets.load(root / targets.bucket_dir(8))
    bucketed = targets.open_targets(root)

    class Fixed:                                    # a strategy scoring each cache by length
        def evaluate(self, caches, batch_size):
            return [float(c.seq_len) for c in caches]
    c = T.Canaries((single, bucketed), Fixed(), 2)
    pooled, parts = c.evaluate()
    # 3 x 8 positions at 8 and 1 x 16 at 16: (24 x 8 + 16 x 16) / 40
    assert pooled == [8.0, (24 * 8 + 16 * 16) / 40] and parts == [8.0, 8.0, 16.0]
    assert T.Canaries((single,), Fixed(), 2).evaluate() == [[8.0]]


def test_a_bucketed_valid_canary_gates_on_the_pool_through_a_run(tmp_path):
    from vqlab.fit import targets
    teacher, root = _bucketed_targets(tmp_path)
    student, _ = sm.tiny_vq_student(teacher)
    vq_train.unfreeze(student, vq_train.DEFAULT_GROUPS)
    run = tmp_path / "run"
    run.mkdir()
    st = T.train(student, targets.open_targets(root), run,
                 _cfg(2, batch_size=2, eval_every=2), [targets.open_targets(root)],
                 lambda *_a: None)
    step0, last = st.canary[0], st.canary[-1]
    assert len(step0[1]) == 1 and len(step0[2]) == 2       # one pooled canary, two buckets
    assert min(step0[2]) <= step0[1][0] <= max(step0[2])
    assert st.best_canary == min(sum(e[1]) for e in st.canary) and last[0] == 2


def test_a_bucketed_run_takes_its_first_step_on_the_longest_bucket():
    for seed in range(20):
        s = T.BucketSchedule.plan([8, 16, 32], [40, 6, 3], 4)
        assert s.at(seed, 0)[0] == 2
        epoch = [s.at(seed, k)[0] for k in range(sum(s.steps))]
        assert [epoch.count(b) for b in range(3)] == list(s.steps)


def test_the_attention_excess_prices_long_rows_quadratically():
    from vqlab.core.source import mem_estimate
    cfg35 = {"hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
             "full_attention_interval": 4}
    res = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, stream="resident", batch_size=8)
    # streamed: the measured T^2 term, one row's scores at ~1.5 fp32 copies
    assert T.attention_excess_bytes(res, cfg35, 4096) == int(1.505 * 16 * 4 * 4096 ** 2)
    per_row = int(1.505 * 16 * 4 * 18432 ** 2)
    assert T.attention_excess_bytes(res, cfg35, 18432) == per_row       # ~33 GB, one row
    mem = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, batch_size=2)
    assert T.attention_excess_bytes(mem, cfg35, 8192) == 2 * 3 * 16 * 4 * 7168 * 4096
    flat = dataclasses.replace(mem, grad_checkpoint=False)
    assert (T.attention_excess_bytes(flat, cfg35, 8192)
            == mem_estimate.full_attention_layers(cfg35) * T.attention_excess_bytes(
                mem, cfg35, 8192))
    assert T.extra_bytes(res, cfg35, 18432, 10) >= per_row
    # the guard's dearest shape is the long bucket, though it has fewer rows
    shapes = [(2048, 16), (18432, 1)]
    est = [T.memory_estimate(GIB, s, "resident",
                             extra=T.extra_bytes(dataclasses.replace(res, batch_size=r),
                                                 cfg35, s, 10)) for s, r in shapes]
    assert est[1] > est[0] + 40 * 10**9


def test_schedule_warnings_name_a_thin_long_bucket_and_a_wide_gap():
    assert T.schedule_warnings(T.BucketSchedule.plan([8, 16], [4, 4], 8)) == []
    w = T.schedule_warnings(T.BucketSchedule.plan([8, 32], [4, 4], 8))
    assert len(w) == 2 and "2 row(s)" in w[0] and "4.0x" in w[1]
    assert T.BucketSchedule.plan([8], [4], 2).as_json()["weighting"] == "conversation-uniform"


def test_a_canary_forward_is_priced_at_its_rows_and_length_beside_the_state():
    from vqlab.core.source import mem_estimate
    cfg = {"hidden_size": 8, "intermediate_size": 16}
    want = mem_estimate.topk_forward_bytes(GIB, 2, 64, 100, cfg) + 5
    assert T.canary_bytes(GIB, 2, 64, 100, cfg, 5) == want
    assert T.canary_batch(None, 3) == 3
    assert T.canary_batch({"rows_per_step": [4, 2, 1]}, 8) == 1     # a run record's
    assert T.canary_batch(T.BucketSchedule.plan([8, 32], [4, 4], 8), 8) == 2


def test_chunked_head_loss_is_the_weighted_mean_over_the_whole_row():
    mx.random.seed(2)
    W = mx.random.normal((8, 16))
    h = mx.random.normal((2, 11, 8))
    t_idx = mx.random.randint(0, 16, (2, 11, 4)).astype(mx.int32)
    t_lp = mx.log(mx.softmax(mx.random.normal((2, 11, 4)), axis=-1)).astype(mx.float16)
    w = (mx.random.uniform(shape=(2, 11)) > 0.4).astype(mx.float32)

    def head(v, hc):
        return hc @ v[0]
    cases = [(weights, T.Objective(2.0, chunk=4), T.Objective(2.0)) for weights in (None, w)]
    cases += [(weights, T.Objective(1.0, T.Loss.REST, 4), T.Objective(1.0, T.Loss.REST))
              for weights in (None, w)]
    for weights, obj, whole in cases:
        loss, (gw,), dh = T.chunked_head_loss(head, [W], h, t_idx, t_lp, weights, obj)
        ref, (rw, rdh) = mx.value_and_grad(
            lambda v, h, weights=weights, whole=whole: whole(head(v, h), t_idx, t_lp, weights),
            argnums=(0, 1))([W], h)
        # equal up to the order of the sums over chunks
        assert abs(float(loss.item()) - float(ref.item())) <= 1e-6 * abs(float(ref.item()))
        assert mx.allclose(gw, rw[0], rtol=1e-5, atol=1e-7).item()
        assert mx.allclose(dh, rdh, rtol=1e-5, atol=1e-7).item()
    assert T.Objective(chunk=4).chunked(5) and not T.Objective(chunk=4).chunked(4)
    assert not T.Objective().chunked(10**6)


def test_a_chunked_in_memory_step_with_an_anchor_matches_the_whole_step(tmp_path):
    student, tg = _student_and_targets(tmp_path, rows=2, seq=16)
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, anchor=0.5, loss_chunk=4)
    init, dtypes = T.masters(student)
    s = T.InMemory(student, cfg, init, dtypes)
    s.p = {k: v * 1.01 for k, v in s.p.items()}          # off the anchor's minimum
    batch = tg.batch(range(2))
    with s.graph():
        ref_loss, ref = s.grad_fn(tree_unflatten(list(s.p.items())), *batch)
        loss, grads = s._chunked_grads(*batch)
    ref = dict(tree_flatten(ref))
    assert abs(float(loss.item()) - float(ref_loss.item())) <= 1e-6 * float(ref_loss.item())
    assert all(mx.allclose(grads[k], ref[k], rtol=1e-4, atol=1e-6).item() for k in ref)


def test_a_chunked_head_takes_back_the_rows_logits_from_the_estimate():
    cfg35 = {"hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
             "full_attention_interval": 4}
    vocab = 248320
    whole = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, stream="resident")
    chunked = dataclasses.replace(whole, loss_chunk=2048)
    assert T.head_saving_bytes(whole, 18432, vocab) == 0
    assert T.head_saving_bytes(chunked, 2048, vocab) == 0          # one chunk: unchunked
    saved = T.head_saving_bytes(chunked, 18432, vocab)
    assert saved == 16384 * vocab * 2 * 2                           # ~16 GB at 18432
    assert T.head_saving_bytes(chunked, 18432, vocab, 4) == 2 * saved     # an fp32 model
    assert (T.extra_bytes(whole, cfg35, 18432, vocab)
            - T.extra_bytes(chunked, cfg35, 18432, vocab)) == saved
    rest = dataclasses.replace(chunked, loss="rest", temperature=1.0)
    assert (T.extra_bytes(dataclasses.replace(rest, loss_chunk=0), cfg35, 18432, vocab)
            - T.extra_bytes(rest, cfg35, 18432, vocab)
            == saved + T.rest_loss_bytes(16384, vocab))
    assert "loss_chunk" not in whole.as_json() and chunked.as_json()["loss_chunk"] == 2048


def test_chunked_attention_prices_one_query_chunk_against_the_seed_chord():
    from vqlab.core.source import mem_estimate
    cfg35 = {"hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
             "full_attention_interval": 4}
    res = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, stream="resident")
    b = 3 * 16 * 4
    chunked = dataclasses.replace(res, attn_chunk=2048)
    # streamed: one chunk's scores at the measured copies
    assert (T.attention_excess_bytes(chunked, cfg35, 18432)
            == int(T.CHUNKED_SCORE_COPIES * 16 * 4 * 2048 * 18432))
    assert T.attention_excess_bytes(res, cfg35, 18432) == int(1.505 * 16 * 4 * 18432 ** 2)
    assert T.attention_excess_bytes(dataclasses.replace(res, attn_chunk=32768), cfg35,
                                    18432) == T.attention_excess_bytes(res, cfg35, 18432)
    mem = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, batch_size=2, attn_chunk=1024)
    assert (T.attention_excess_bytes(mem, cfg35, 8192)
            == 2 * b * (8192 * 1024 - (5120 * 8192 - 1024 * 4096)))
    assert mem_estimate.attention_scores_bytes(cfg35, 1, 18432, queries=2048) == b * 2048 * 18432
    assert "attn_chunk" not in res.as_json() and chunked.as_json()["attn_chunk"] == 2048


def test_a_segmented_scan_takes_back_its_whole_row_intermediates_from_the_estimate(
        monkeypatch):
    from vqlab.core.source import mem_estimate
    cfg35 = {"hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
             "full_attention_interval": 4, "linear_num_value_heads": 32,
             "linear_key_head_dim": 128, "linear_value_head_dim": 128}
    # the chained segments' GPU figure: ~864 KiB a token of the 35B's layer
    assert mem_estimate.scan_bytes_per_token(cfg35) == 27 * 32 * 256 * 4
    # the plumbing, at the CPU's figure
    monkeypatch.setattr(mem_estimate, "SCAN_SAVED_COPIES", 10)
    per = mem_estimate.scan_bytes_per_token(cfg35)
    assert per == 10 * 32 * 256 * 4                                # ~320 KiB a token
    res = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, stream="resident")
    seg = dataclasses.replace(res, scan_chunk=2048)
    assert T.scan_saving_bytes(res, cfg35, 18432) == 0
    assert T.scan_saving_bytes(seg, cfg35, 2048) == 0
    assert T.scan_saving_bytes(seg, cfg35, 18432) == 16384 * per    # one layer streamed
    odd = dataclasses.replace(res, scan_chunk=2050)                # runs as 2048
    assert T.scan_saving_bytes(odd, cfg35, 18432) == 16384 * per
    flat = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, batch_size=2, scan_chunk=2048,
                         grad_checkpoint=False)
    assert T.scan_saving_bytes(flat, cfg35, 18432) == 30 * 2 * 16384 * per
    assert (T.extra_bytes(res, cfg35, 18432, 10) - T.extra_bytes(seg, cfg35, 18432, 10)
            == 16384 * per)
    assert T.scan_saving_bytes(seg, {"hidden_size": 64, "num_hidden_layers": 2,
                                     "num_attention_heads": 2}, 18432) == 0
    assert "scan_chunk" not in res.as_json() and seg.as_json()["scan_chunk"] == 2048


def test_the_parity_gate_runs_the_steps_chunking_past_its_chunk(monkeypatch):
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    tokens = np.zeros((1, 300), np.int32)
    seen = []
    real = vq_train.parity
    monkeypatch.setattr(vq_train, "parity",
                        lambda m, t, k, a=0, s=0, ml=0: seen.append((t.shape[1], a, s))
                        or real(m, t, k, a, s, ml))
    past_fused = max(vq_train.module_tokens(m, 0) for _, m in student.named_modules()
                     if vq_train.is_vq_module(m)) + 1
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, attn_chunk=8, scan_chunk=20)
    said = []
    rep = T.parity_gate(student, tokens, 4, 1e-2, 8, said.append, cfg)
    assert past_fused < 21 and seen == [(21, 8, 20)] and rep["tokens"] == 21
    assert rep["arm"] == vq_train.ARM_GRAPH
    assert rep["max_rel_diff"] <= 1e-2
    assert any("parity on 21 tokens, not 4" in m
               and "attention 8, scan 20, MLP 0" in m for m in said)
    T.parity_gate(student, tokens, 4, 1e-2, 8, lambda *a: None,
                  dataclasses.replace(cfg, attn_chunk=200, scan_chunk=0))
    assert seen[-1] == (201, 200, 0)                 # past the widest chunk
    T.parity_gate(student, tokens, 4, 1e-2, 8, lambda *a: None,
                  dataclasses.replace(cfg, attn_chunk=400, scan_chunk=0))
    assert seen[-1] == (300, 400, 0)                 # capped at the row
    T.parity_gate(student, tokens, 4, 1e-2, 8, lambda *a: None)
    assert seen[-1] == (past_fused, 0, 0)


def test_a_chunked_mlp_takes_back_its_whole_row_activations_from_the_estimate():
    from vqlab.core.source import mem_estimate
    cfg35 = {"hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
             "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
             "shared_expert_intermediate_size": 512}
    per = mem_estimate.mlp_bytes_per_token(cfg35)
    assert per == 3 * (8 * (2048 + 1536) + 2048 + 1536) * 4       # ~378 KiB a token
    dense = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
             "intermediate_size": 128}
    assert mem_estimate.mlp_bytes_per_token(dense) == 3 * (64 + 384) * 4
    glm = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
           "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
           "n_shared_experts": 2}
    assert mem_estimate.mlp_bytes_per_token(glm) == 3 * (2 * (64 + 48) + 64 + 96) * 4
    glm = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
           "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
           "n_shared_experts": 2}
    assert mem_estimate.mlp_bytes_per_token(glm) == 3 * (2 * (64 + 48) + 64 + 96) * 4
    glm = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
           "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
           "n_shared_experts": 2}
    assert mem_estimate.mlp_bytes_per_token(glm) == 3 * (2 * (64 + 48) + 64 + 96) * 4
    glm = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
           "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
           "n_shared_experts": 2}
    assert mem_estimate.mlp_bytes_per_token(glm) == 3 * (2 * (64 + 48) + 64 + 96) * 4
    glm = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
           "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
           "n_shared_experts": 2}
    assert mem_estimate.mlp_bytes_per_token(glm) == 3 * (2 * (64 + 48) + 64 + 96) * 4
    res = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, stream="resident")
    chunked = dataclasses.replace(res, mlp_chunk=2048)
    assert T.mlp_saving_bytes(res, cfg35, 18432) == 0
    assert T.mlp_saving_bytes(chunked, cfg35, 2048) == 0
    assert T.mlp_saving_bytes(chunked, cfg35, 18432) == 16384 * per
    assert (T.extra_bytes(res, cfg35, 18432, 10) - T.extra_bytes(chunked, cfg35, 18432, 10)
            == 16384 * per)
    assert "mlp_chunk" not in res.as_json() and chunked.as_json()["mlp_chunk"] == 2048


def test_a_no_save_run_writes_only_its_json_records(tmp_path):
    """--no-save: the steps, losses and step peak are recorded; no tensor
    file is written, the write estimate is 0 heavy bytes, and nothing
    resumes or exports from the run."""
    student, tg = _student_and_targets(tmp_path)
    cfg = _cfg(4, batch_size=2, ckpt_every=2, eval_every=2, no_save=True)
    run = tmp_path / "run"
    run.mkdir()
    est = T.check_writes(T.write_estimate(cfg, T.RunSizes(10**9, 10**9, 10**9, 10**9)),
                         0.001, False)
    assert est["no_save"] and est["total_bytes"] == est["per_step_bytes"] == 0
    st = T.train(student, tg, run, cfg, [tg], lambda *_a: None, write_record=est)
    assert sorted(p.name for p in run.rglob("*")) == sorted([T.STATE, T.LOSS_LOG])
    state = T.State.read(run)
    assert state.done and state.step == 4 and state.memory["step_peak_bytes"] > 0
    assert state.writes["no_save"] and len(st.canary) == 3
    assert [s for s, _ in T.losses(run)] == [1, 2, 3, 4]
    rec = T.run_record(tmp_path, tmp_path / "targets", [], cfg, {})
    assert rec["config"]["no_save"] is True
    (run / T.RUN_JSON).write_text(json.dumps(rec))
    with pytest.raises(DistillError, match="no params to resume"):
        T.check_run_record(run, rec)
    for step in (0, 2):
        with pytest.raises(DistillError, match="--no-save run"):
            T.tuned_params(run, step, T.WholeCheckpointer(run))
    assert "no_save" not in _cfg(1).as_json()        # an old run record still matches


def test_the_parity_forward_is_priced_at_its_raised_tokens():
    from vqlab.core.source import mem_estimate
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, attn_chunk=1024)
    assert T.parity_tokens(cfg, 16, 4096) == 1025
    assert T.parity_tokens(cfg, 16, 512) == 512
    assert T.parity_tokens(None, 16, 4096, 96) == 97
    assert T.parity_tokens(None, 16, 4096) == 16
    assert T.parity_tokens(None, 16, 40, 96) == 40
    assert T.parity_tokens(None, 512, 4096, 96) == 512
    assert T.parity_tokens(cfg, 0, 4096) == 0
    assert T.parity_bytes(GIB, 0, 100) == 0
    got = T.parity_bytes(GIB, 2048, 248320)
    want = (T.memory_estimate(GIB, 2048, "resident")
            + mem_estimate.logits_bytes(2048, 248320, 2, 2)
            + mem_estimate.logits_bytes(512, 248320, copies=T.PARITY_SLICE_COPIES))
    assert got == want


def test_the_recorded_step_peak_is_the_steps_alone(tmp_path):
    """A peak reached before the first step (the load, the parity gate, the
    step-0 canary) is not the step's: the counter is reset just before it."""
    student, tg = _student_and_targets(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    big = mx.zeros((64, 1024, 1024))                  # 256 MiB, before any step
    mx.eval(big)
    del big
    st = T.train(student, tg, run, _cfg(1), [], lambda *_a: None)
    assert 0 < st.memory["step_peak_bytes"] < 128 * 2**20


def test_a_sibling_runs_measured_peak_prices_a_new_run_of_the_same_artifact(tmp_path):
    student, tg = _student_and_targets(tmp_path, rows=2, seq=16)
    base = sm.save_tiny_artifact(student, tmp_path / "base")
    cfg = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, batch_size=2, steps=1)
    first = tmp_path / "runs" / "a"
    first.mkdir(parents=True)
    import json
    (first / T.RUN_JSON).write_text(json.dumps(
        T.run_record(base, tmp_path / "targets", [], cfg, T.masters(student)[1])))
    st = T.train(student, tg, first, _cfg(1, batch_size=2), [], lambda *_a: None)
    assert st.memory["step_shape"] == [16, 2]
    new = tmp_path / "runs" / "b"
    peak = T.sibling_peak(new, base, cfg, (16, 2))
    assert peak == (st.memory["step_peak_bytes"], first, provenance.code_state().get("commit"))
    assert T.sibling_peak(new, base, cfg, (32, 2)) is None                 # another shape
    other = dataclasses.replace(cfg, mlp_chunk=8)
    assert T.sibling_peak(new, base, other, (16, 2)) is None               # another signature
    # a queue preflight's run lives elsewhere; it looks beside the real --out too
    preflight = tmp_path / "queue-preflight" / "q" / "b"
    assert T.sibling_peak(preflight, base, cfg, (16, 2)) is None
    assert T.sibling_peak(preflight, base, cfg, (16, 2), (new,)) == peak
    # the same bytes under another path match; other bytes do not
    import shutil
    shutil.copytree(base, tmp_path / "copy")
    assert T.sibling_peak(new, tmp_path / "copy", cfg, (16, 2)) == peak
    other_bytes = sm.save_tiny_artifact(sm.tiny_vq_student(sm.tiny_lm(seed=7))[0],
                                        tmp_path / "other")
    assert T.sibling_peak(new, other_bytes, cfg, (16, 2)) is None
    assert T.memory_signature({"groups": ["scales"]})["mlp_chunk"] == 0
    # the rows a step takes are its shape's; the batch that set them is not compared
    assert T.sibling_peak(new, base, dataclasses.replace(cfg, batch_size=16), (16, 2)) == peak
    # the anchor counts as on or off; a bf16 latent's rounding draws noise of its size
    assert T.memory_signature({"anchor": 0.1}) == T.memory_signature({"anchor": 0.5})
    assert T.memory_signature({"anchor": 0.1}) != T.memory_signature({})
    assert T.memory_signature({"latent_rounding": "nearest"}) != T.memory_signature({})
    # another commit: a search refuses it, a run named by --price-from may price it
    rec = json.loads((first / T.RUN_JSON).read_text())
    (first / T.RUN_JSON).write_text(json.dumps({**rec, "code": {"commit": "0" * 40}}))
    assert T.sibling_peak(new, base, cfg, (16, 2)) is None
    assert T.named_peak(first, base, cfg, (16, 2)) == (peak.peak, first, "0" * 40)
    # ...but every other field must agree, and the refusal names the field
    for args, why in (((base, cfg, (32, 2)), "step shape"),
                      ((base, other, (16, 2)), "memory signature"),
                      ((other_bytes, cfg, (16, 2)), "another artifact")):
        with pytest.raises(T.DistillError, match=why):
            T.named_peak(first, *args)
    with pytest.raises(T.DistillError, match="no run\\.json"):
        T.named_peak(tmp_path / "nowhere", base, cfg, (16, 2))
    # another mlx measured another step, named or not
    (first / T.RUN_JSON).write_text(json.dumps({**rec, "versions": {"mlx": "0.0.0"}}))
    assert T.sibling_peak(new, base, cfg, (16, 2)) is None
    with pytest.raises(T.DistillError, match="versions"):
        T.named_peak(first, base, cfg, (16, 2))


@pytest.mark.parametrize(("schedule", "expect"), [
    ("constant", {1: 0.25, 4: 1.0, 7: 1.0, 10: 1.0}),
    ("linear", {1: 0.25, 4: 1.0, 7: 0.55, 10: 0.1}),
    ("cosine", {1: 0.25, 4: 1.0, 7: 0.55, 10: 0.1}),
])
def test_lr_multiplier_warms_up_then_follows_its_schedule_to_the_floor(schedule, expect):
    got = {s: T.lr_multiplier(s, 10, 4, schedule, 0.1) for s in expect}
    assert got == pytest.approx(expect)
    assert T.lr_multiplier(5, 10, 4, "cosine") > T.lr_multiplier(5, 10, 4, "linear")
    assert T.lr_multiplier(3, 10) == 1.0          # the default: constant, no warmup


def test_the_default_schedule_is_not_recorded_and_bad_ones_are_refused():
    base = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS)
    assert not {"lr_schedule", "warmup_steps", "lr_min_frac"} & set(base.as_json())
    assert not base.scheduled
    rec = T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, lr_schedule="cosine",
                        warmup_steps=5).as_json()
    assert rec["lr_schedule"] == "cosine" and rec["warmup_steps"] == 5
    with pytest.raises(DistillError):
        T.TrainConfig(groups=vq_train.DEFAULT_GROUPS, lr_schedule="step")


def test_the_schedule_scales_the_optimizer_lr_at_the_step():
    """At multiplier m (here 0.5, warmup step 2 of 4) the update is Adam's at lr x m."""
    p = {"w": mx.array([1.0, 2.0])}
    g = {"w": mx.array([0.5, -0.5])}
    cfg = _cfg(10, lr=1e-2, lr_schedule="linear", warmup_steps=4)
    out = T.optimizer_step(p, g, cfg.adam(p), cfg, 2)
    ref = T.adam_step(p, g, T.make_adam(1e-2 * 0.5, p))
    assert mx.allclose(out["w"], ref["w"]).item()


def test_the_schedule_reaches_a_group_with_its_own_lr():
    """lr_scale is a ratio to cfg.lr and the Adam delta is linear in the
    optimizer's lr, so a LoRA adapter under --lora-lr moves at lora_lr x m
    (here m = 0.5), not at lora_lr: one curve for every group."""
    a = "m.layers.0.self_attn.q_proj.lora_a"
    p = {a: mx.array([[1.0, 2.0], [3.0, 4.0]]), "m.layers.0.mlp.codebook": mx.array([0.3, 0.6])}
    g = {a: mx.array([[0.5, -0.5], [0.25, 0.1]]), "m.layers.0.mlp.codebook": mx.array([0.1, 0.2])}
    cfg = _cfg(10, lr=1e-3, lora_lr=1e-1, lora_rank=2, lr_schedule="linear", warmup_steps=4,
               groups=vq_train.DEFAULT_GROUPS | {vq_train.Group.LORA_ATTN})
    assert cfg.lr_scale(p) == {a: 100.0}
    out = T.optimizer_step(p, g, cfg.adam(p), cfg, 2)
    ref = T.adam_step(p, g, T.make_adam(1e-1 * 0.5, p))
    assert mx.allclose(out[a], ref[a]).item()
    unscaled = T.adam_step(p, g, T.make_adam(1e-1, p))
    assert not mx.allclose(out[a], unscaled[a]).item()


def test_an_unscheduled_step_is_the_plain_update_and_leaves_the_optimizer_alone():
    """The default run is bit-identical to one with no schedule code: no lr
    is assigned (the optimizer's own stays), Adam keys take adam_step at
    cfg.lr, and a stateless latent takes p - lr * g with lr x 1.0 exact."""
    cb, lat = "m.layers.0.mlp.codebook", "m.layers.0.mlp.vq_latent"
    p = {cb: mx.array([0.3, 0.6]), lat: mx.array([1.0, -1.0], mx.bfloat16)}
    g = {cb: mx.array([0.1, 0.2]), lat: mx.array([0.5, 0.25])}
    cfg = _cfg(10, lr=1e-2, latent_opt="sgd", latent_lr=1e-1,
               groups=vq_train.DEFAULT_GROUPS | {vq_train.Group.VQ_LATENT})
    opt, ref_opt = cfg.adam(p), T.make_adam(1e-2, {cb: p[cb]})
    before = opt.state["learning_rate"]
    for step in (1, 2, 3):
        out = T.optimizer_step(p, g, opt, cfg, step)
        ref = T.adam_step({cb: p[cb]}, {cb: g[cb]}, ref_opt)
        assert mx.array_equal(out[cb], ref[cb]).item()
        want = (p[lat].astype(mx.float32) - 1e-1 * g[lat]).astype(mx.bfloat16)
        assert mx.array_equal(out[lat], want).item()
        p = out
    assert opt.state["learning_rate"] is before


def test_warmup_past_the_run_and_a_resume_at_other_steps_are_refused(tmp_path):
    with pytest.raises(DistillError, match="below --steps"):
        _cfg(4, warmup_steps=4)
    student, _ = _student_and_targets(tmp_path)
    base, tg = sm.save_tiny_artifact(student, tmp_path / "base"), tmp_path / "targets"
    dtypes = T.masters(student)[1]
    run = tmp_path / "run"
    run.mkdir()
    cfg = _cfg(4, lr_schedule="cosine")
    (run / T.RUN_JSON).write_text(json.dumps(T.run_record(base, tg, [], cfg, dtypes)))
    longer = T.run_record(base, tg, [], dataclasses.replace(cfg, steps=8), dtypes)
    with pytest.raises(DistillError, match="config differ"):
        T.check_run_record(run, longer)     # the curve is never reshaped under a run


def test_a_scheduled_run_resumes_bit_exact(tmp_path):
    student, tg = _student_and_targets(tmp_path)
    whole, run, const = tmp_path / "whole", tmp_path / "run", tmp_path / "const"
    for d in (whole, run, const):
        d.mkdir()
    init = T.masters(student)[0]
    cfg = _cfg(4, lr_schedule="cosine", warmup_steps=2, keep_ckpts=4)
    T.train(student, tg, whole, cfg, [], lambda *_a: None)
    T.apply_params(student, init, T.masters(student)[1])
    T.train(student, tg, run, cfg, [], lambda *_a: None)
    T.State(step=2).write(run)      # as if stopped after step 2
    T.apply_params(student, init, T.masters(student)[1])
    T.train(student, tg, run, cfg, [], lambda *_a: None)
    a, b = mx.load(str(whole / T.FINAL)), mx.load(str(run / T.FINAL))
    assert all(mx.array_equal(a[k], b[k]).item() for k in a)
    T.apply_params(student, init, T.masters(student)[1])
    T.train(student, tg, const, _cfg(4), [], lambda *_a: None)
    c = mx.load(str(const / T.FINAL))
    assert not all(mx.array_equal(a[k], c[k]).item() for k in a)


# ------------------------------------- bundle-style runtimes: gates and arms
_SWITCH_SRC = """
from mlx import nn

class VQSwitchLinear(nn.Module):
    def __init__(self, book, scales, input_dims, pack_bits=0, skipzero=False):
        super().__init__()
        self.codebook, self.vq_scales = book, scales
        self.input_dims, self.pack_bits, self.skipzero = input_dims, pack_bits, skipzero

    def __call__(self, x):
        return x
"""


def _bundle_switch(skipzero=False, **consts):
    """A VQSwitchLinear as a bundle's model.py defines it, its module
    baking `consts` over _bundle_ns's."""
    ns = _bundle_ns(**consts)
    exec(_SWITCH_SRC, ns)
    book, scales = mx.zeros((16, 4)), mx.zeros((4, 8, 2))
    return ns, ns["VQSwitchLinear"](book, scales, 128, 0, skipzero)


@pytest.mark.parametrize(("consts", "arm"), [
    ({}, vq_train.ARM_GRAPH),                                  # no gemmseg in this vintage
    ({"gemmseg_fits": lambda *_a: True}, vq_train.ARM_GEMMSEG),
    ({"gemmseg_fits": lambda *_a: True, "_FUSE_GATHER": False}, vq_train.ARM_GRAPH),
    ({"gemmseg_fits": lambda *_a: False}, vq_train.ARM_GRAPH),
    ({"gemmseg_fits": lambda *_a: True, "_PREFILL_EXPAND": "q8"}, "expand-q8"),
    ({"_PREFILL_EXPAND": "q4"}, "expand-q4"),
])
def test_a_switch_modules_arm_is_its_own_runtimes_dispatch(consts, arm):
    _, m = _bundle_switch(**consts)
    assert vq_train.module_tokens(m, 8) == 64                  # 512 pairs, ACCS
    assert vq_train.module_arm(m, 64, 8) == vq_train.ARM_FUSED_WALK
    assert vq_train.module_arm(m, 65, 8) == arm


def test_a_skip_zero_module_on_an_unproven_vintage_keeps_the_legacy_cutoff():
    _, sz = _bundle_switch(skipzero=True)
    assert vq_train.module_tokens(sz, 8) == 512                # 4096 pairs: the wide side
    assert vq_train.module_arm(sz, 64, 8) == vq_train.ARM_FUSED_WALK
    assert vq_train.module_arm(sz, 65, 8) == vq_train.ARM_VINTAGE  # 520 pairs: either
    _, sz = _bundle_switch(skipzero=True, _PREFILL_EXPAND="q8")
    assert vq_train.module_arm(sz, 513, 8) == vq_train.ARM_GRAPH   # expand skips row tables


def test_a_skip_zero_module_on_the_newer_vintage_takes_the_short_cutoff():
    """The F206 runtime (its gemmseg2 source carries the skip-zero ACCS
    epilogue) fuses a skip-zero module only to VQ_FUSED_MAX_N."""
    _, sz = _bundle_switch(skipzero=True, _SRC_GEMMSEG2=f"... {vq_train.SZ_ACCS_MARK} ...",
                           gemmseg_fits=lambda *_a: True)
    assert vq_train.module_tokens(sz, 8) == 64
    assert vq_train.module_arm(sz, 65, 8) == vq_train.ARM_GEMMSEG
    from vqlab.runtime import vq_switch
    assert vq_train._sz_short_proven(vars(vq_switch))           # today's runtime is it


def test_gemmseg1_is_named_under_fused_gemm_1():
    _, m = _bundle_switch(gemmseg_fits=lambda *_a: True, _FUSED_GEMM_V2=False)
    assert vq_train.module_arm(m, 65, 8) == vq_train.ARM_GEMMSEG1


@pytest.mark.parametrize("fits", [True, False])
def test_a_dense_module_under_its_gate_fuses_only_where_dense_fits(fits):
    ns = {"_fused_max_n": lambda _pb, _d: 32, "_DENSE_FUSED_MAX_N_BY_D": {},
          "_resolve_kernel": lambda name: {"dense_fits": lambda *_a: fits}[name]}
    exec("from mlx import nn\nclass VQLinear(nn.Module):\n    def __call__(self, x):\n"
         "        return x\n", ns)
    m = ns["VQLinear"]()
    m.codebook, m.codes, m.vq_scales = mx.zeros((16, 2)), mx.zeros((8, 32)), mx.zeros((8, 2))
    m.pack_bits = 0
    want = vq_train.ARM_FUSED_DENSE if fits else vq_train.ARM_GRAPH
    assert vq_train.module_arm(m, 32, 0) == want
    assert vq_train.module_arm(m, 33, 0) == vq_train.ARM_GRAPH


def test_a_staged_subclass_reads_its_bases_gates_through_the_mro():
    ns, _ = _bundle_switch(_GEMMSEG_ACCS=False)
    stage_ns = {"Base": ns["VQSwitchLinear"]}
    exec("class VQStagedSwitchLinear(Base):\n    def __call__(self, x):\n        return x\n",
         stage_ns)
    m = stage_ns["VQStagedSwitchLinear"](mx.zeros((16, 4)), mx.zeros((4, 8, 2)), 128)
    assert vq_train.module_tokens(m, 8) == 512


def test_a_dense_runtime_without_a_gate_is_refused():
    ns = {}
    exec("from mlx import nn\nclass VQLinear(nn.Module):\n    def __call__(self, x):\n"
         "        return x\n", ns)
    m = ns["VQLinear"]()
    m.codebook, m.pack_bits = mx.zeros((16, 2)), 0
    with pytest.raises(DistillError, match="cannot tell which arm"):
        vq_train.module_tokens(m, 0)


class _Link:
    """pipeline_train.Link's gather alone: the other rank's value fixed."""

    def __init__(self, other: float) -> None:
        self.other = other

    def gather(self, value: float) -> list[float]:
        return [value, self.other]


def test_pipelined_ranks_agree_on_the_parity_tokens():
    from vqlab.fit import pipeline_train
    student, _ = sm.tiny_vq_student(sm.tiny_lm())
    tokens = np.zeros((1, 300), np.int32)
    seen = []

    def measure(t, *_a):
        seen.append(t.shape[1])
        return vq_train.parity(student, t, 8)
    T.parity_gate(student, tokens, 16, 1e-2, 8, lambda *a: None, None, measure,
                  agree=pipeline_train.agreed_tokens(_Link(250)))
    assert seen == [250]                                       # the other rank's larger n


def test_a_measured_dearest_shape_caps_the_shorter_buckets():
    """Streamed, one row in flight: a shorter bucket's seeded estimate is
    capped by the longest row's measured one; a cheaper one is kept."""
    shapes = [(2048, 2), (8192, 1), (16384, 1)]
    est = [30, 92, 69]
    assert T.capped_by_dearest(est, shapes, (16384, 1)) == [30, 69, 69]
