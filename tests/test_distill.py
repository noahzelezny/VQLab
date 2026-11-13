"""fit/distill.py: the CLI surface only (parsers, routing, dry run, the
DistillError -> exit mapping); the run is test_distill_train.py, the text
test_selfgen.py, the cache test_targets.py."""
import json
from typing import ClassVar

import pytest

from vqlab.commands import resolve, selftest_route
from vqlab.fit import distill, selfgen, vq_train
from vqlab.fit.vq_train import DistillError


def test_namespaced_and_routed():
    assert resolve(["fit", "distill", "train"]) == ("distill", ["train"])
    assert selftest_route("distill", ["selftest"]) == "vqlab.selftest.distill_checks"
    assert resolve(["fit", "stream-check", "--selftest"]) == ("stream-check",
                                                               ["--selftest"])
    assert selftest_route("stream-check", ["--selftest"]) is None  # its own module


def test_parser_defaults():
    p = distill.parser()
    a = p.parse_args(["train", "--artifact", "a", "--targets", "t", "--out", "o"])
    assert (a.train, a.seed, a.temp, a.parity_tokens) == ("codebooks,scales", 1234, 2.0,
                                                          16)
    assert a.stream is None and a.eval_every == 0
    assert a.loss_chunk == a.attn_chunk == a.scan_chunk == a.mlp_chunk == 0
    train = ["train", "--artifact", "a", "--targets", "t", "--out", "o"]
    assert p.parse_args([*train, "--stream"]).stream == "resident"
    assert p.parse_args([*train, "--stream", "disk"]).stream == "disk"
    a = p.parse_args(["targets", "--teacher", "t", "--out", "o"])
    assert (a.seeds, a.top_k, a.seed, a.tokens) == ("builtin", 1024, 1234, None)
    assert (a.seeds_file, a.seed_framing) == (None, "raw")
    with pytest.raises(SystemExit):
        p.parse_args(["targets", "--teacher", "t", "--out", "o", "--seeds", "text",
                      "--seeds-file", "f"])
    # generation batches wide; the teacher scores one row at a time unless asked
    assert (a.gen_batch_size, a.batch_size) == (16, 1)
    a = p.parse_args(["generate", "--model", "m", "--prompts", "p", "--out", "o"])
    assert (a.batch_size, a.max_tokens, a.seed) == (32, 1024, 1234)
    assert a.force_memory is False
    assert selfgen.sampling_of(a, distill.GENERATE_TEMP).temp == 0.7    # its own default
    a = p.parse_args(["generate", "--model", "m", "--prompts", "p", "--out", "o",
                      "--sampling", "qwen-thinking"])
    assert selfgen.sampling_of(a, 0.7).top_p == 0.95


def test_continue_capped_carries_finished_answers_continues_capped_and_resumes(
        tmp_path, monkeypatch):
    from vqlab import config
    from vqlab.fit import selfgen
    monkeypatch.setattr(config, "require_storage", lambda _p: None)
    src, prompts, out = tmp_path / "a.jsonl", tmp_path / "p.jsonl", tmp_path / "b.jsonl"
    prompts.write_text("".join(json.dumps({"id": i, "messages": []}) + "\n"
                               for i in ("done", "cut")))
    recs = [{"id": i, "messages": [], "tokens": [1] * (1 + n), "prompt_tokens": 1}
            for i, n in (("done", 1), ("cut", 4), ("cut2", 4))]
    src.write_text("".join(json.dumps(r) + "\n" for r in recs))
    # an F217-shaped record: written before the filters existed
    selfgen.answer_record_path(src).write_text(json.dumps(
        {"sampling": {"max_tokens": 4, "temp": 0.7, "seed": 1234, "effort": "auto"}}))
    ran = []

    def here(_a, jobs, o, how, answered):
        ran.append(([j.row["id"] for j in jobs], answered, how.max_tokens))
        selfgen.append_answers(o, [{**j.row, "stop": "eos"} for j in jobs[:1]])
    monkeypatch.setattr(distill, "_generate_here", here)
    argv = ["generate", "--model", str(tmp_path), "--prompts", str(prompts), "--out",
            str(out), "--continue-capped", str(src), "--max-tokens", "16"]
    a = distill.parser().parse_args(argv)
    with pytest.raises(DistillError, match="answer no prompt"):     # cut2 is not asked
        distill.cmd_generate(a)
    with prompts.open("a") as f:
        f.write(json.dumps({"id": "cut2", "messages": []}) + "\n")
    assert not selfgen.answer_record_path(out).exists()     # refused before any write
    assert distill.cmd_generate(a) == 0
    assert ran == [(["cut", "cut2"], 1, 16)]
    rec = json.loads(selfgen.answer_record_path(out).read_text())
    assert rec["continued_from"]["sha256"] and rec["sampling"]["max_tokens"] == 16
    assert distill.cmd_generate(a) == 0                     # resumes: only cut2 is left
    assert ran[-1] == (["cut2"], 2, 16)
    with pytest.raises(DistillError, match="same sampling"):     # another distribution
        distill.cmd_generate(distill.parser().parse_args([*argv, "--sampling",
                                                          "qwen-thinking"]))
    with pytest.raises(DistillError, match="cannot use --endpoint"):
        distill.cmd_generate(distill.parser().parse_args([*argv, "--endpoint", "http://x"]))


def test_generate_pauses_before_loading_and_records_its_guard(tmp_path, monkeypatch):
    import argparse

    import mlx_lm.utils

    import vqlab.family.model_loader as loader
    from vqlab.core.artifacts import artifact
    from vqlab.core.box import memory
    from vqlab.fit import selfgen

    class Art:
        config: ClassVar[dict] = {"num_hidden_layers": 2, "num_attention_heads": 4,
                                  "hidden_size": 32, "vocab_size": 40}

        @staticmethod
        def size():
            return 1000

    class Tok:
        @staticmethod
        def apply_chat_template(messages, add_generation_prompt, tokenize):
            return [1] * len(messages)

    def refuse(*_a, **_k):
        raise AssertionError("loaded a model past the memory guard")
    asked = {}

    def require(need, what):
        asked["need"] = need
        raise memory.MemoryPressure(f"{what} does not fit now", holders=[])
    monkeypatch.setattr(artifact.Artifact, "open", staticmethod(lambda _p: Art))
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda _p: Tok)
    monkeypatch.setattr(loader, "load_artifact", refuse)
    monkeypatch.setattr(memory, "require_bytes", require)
    monkeypatch.setattr(memory, "usable_bytes", lambda: 10 ** 12)
    out = tmp_path / "a.jsonl"
    selfgen.answer_record_path(out).write_text("{}")
    a = argparse.Namespace(model="m", batch_size=8, max_tokens=100, force_memory=False,
                           device="cpu", kv_budget=None,
                           kv_reserve_tokens=None, isolate_tokens=None, tuned=None)
    todo = selfgen.fresh_jobs(Tok, [{"id": "x", "messages": [{}] * 3},
                                    {"id": "y", "messages": [{}]}])
    with pytest.raises(memory.MemoryPressure):
        distill._generate_here(a, todo, out, selfgen.Sampling(100, 0.7, 1234), 0)
    # two live sequences (fewer prompts than --batch-size), each 3 + 100 tokens
    assert asked["need"] == selfgen.memory_estimate(1000, Art.config, 2, 3, 100)
    a.force_memory = True                     # forced: no guard, and the record says so
    with pytest.raises(AssertionError, match="past the memory guard"):
        distill._generate_here(a, todo, out, selfgen.Sampling(100, 0.7, 1234), 5)
    runs = json.loads(selfgen.answer_record_path(out).read_text())["runs"]
    assert len(runs) == 1                          # the guarded run paused before its note
    run = runs[-1]
    assert run["memory"]["forced"] is True and run["longest_prompt"] == 3
    # resumed after 5 answers, sampled: its text is not an unkilled run's
    assert (run["resumed_after"], run["same_text_as_unkilled"]) == (5, False)


def test_generate_tuned_is_refused_before_loading_and_named_in_the_record(
        tmp_path, monkeypatch):
    """--tuned with --endpoint, or a run check_tuned refuses, stops before
    any record or model; an accepted one is in --out's record, so a resume
    under another --tuned (or none) is refused."""
    from vqlab import config
    from vqlab.fit import distill_export
    monkeypatch.setattr(config, "require_storage", lambda _p: None)
    prompts, out = tmp_path / "p.jsonl", tmp_path / "o.jsonl"
    prompts.write_text(json.dumps({"id": "x", "messages": []}) + "\n")
    run = tmp_path / "run"
    run.mkdir()
    run_json = run / distill.distill_train.RUN_JSON
    run_json.write_text(json.dumps({"config": {"groups": ["scales"]}}))
    base = ["generate", "--model", str(tmp_path), "--prompts", str(prompts), "--out",
            str(out)]

    def gen(*extra):
        return distill.cmd_generate(distill.parser().parse_args([*base, *extra]))
    with pytest.raises(DistillError, match="cannot take them"):
        gen("--tuned", str(run), "--endpoint", "http://srv")

    def refuse(_d, _r):
        raise DistillError("does not hold the bytes")
    monkeypatch.setattr(distill_export, "check_tuned", refuse)
    with pytest.raises(DistillError, match="does not hold the bytes"):
        gen("--tuned", str(run))
    assert not selfgen.answer_record_path(out).exists()
    monkeypatch.setattr(distill_export, "check_tuned",
                        lambda _d, r: json.loads((r / run_json.name).read_text()))
    monkeypatch.setattr(distill, "_generate_here",
                        lambda _a, jobs, o, *_r: selfgen.append_answers(o, [{"id": "x"}]))
    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", lambda _p: None)
    monkeypatch.setattr(selfgen, "fresh_jobs", lambda _t, rows: rows)
    assert gen("--tuned", f"{run}:4") == 0
    rec = json.loads(selfgen.answer_record_path(out).read_text())
    assert rec["tuned"]["step"] == 4 and "spec" not in rec["tuned"]
    assert rec["tuned"]["run"] == str(run.resolve()) and rec["tuned"]["run_identity"]
    # a resume restamps run.json (distill_train.check_run_record): the same run
    run_json.write_text(json.dumps({"config": {"groups": ["scales"]}, "code": "new",
                                    "restamped": [{"code": None}]}))
    monkeypatch.chdir(tmp_path)
    assert gen("--tuned", "./run:4") == 0       # another spelling of the same run
    run_json.write_text(json.dumps({"config": {"groups": ["codebooks"]}}))
    with pytest.raises(DistillError, match="different tuned"):
        gen("--tuned", f"{run}:4")              # the run itself changed
    run_json.write_text(json.dumps({"config": {"groups": ["scales"]}}))
    for other in (("--tuned", f"{run}:8"), ()):
        with pytest.raises(DistillError, match="different tuned"):
            gen(*other)


def test_generate_here_prices_and_applies_the_tuned_snapshot(tmp_path, monkeypatch):
    """The guard adds the snapshot's bytes; the params go onto the loaded
    model before it generates, and the run's note records what was applied."""
    import argparse

    import vqlab.family.model_loader as loader
    from vqlab.core.artifacts import artifact
    from vqlab.core.box import memory
    from vqlab.fit import distill_export

    class Art:
        config: ClassVar[dict] = {}

        @staticmethod
        def size():
            return 1000
    order, seen = [], {}
    monkeypatch.setattr(artifact.Artifact, "open", staticmethod(lambda _p: Art))
    monkeypatch.setattr(distill, "_kv_budget", lambda *_a: None)
    monkeypatch.setattr(selfgen, "memory_estimate", lambda *_a: 100)
    monkeypatch.setattr(distill_export, "tuned_bytes", lambda _d, spec: 23 if spec else 0)
    monkeypatch.setattr(memory, "guard", lambda need, *_a: seen.setdefault("need", need) and {})
    monkeypatch.setattr(memory, "step_watchdog", lambda *_a: None)
    monkeypatch.setattr(loader, "load_artifact", lambda _p: ("model", "tok"))
    monkeypatch.setattr(distill_export, "apply_tuned_spec",
                        lambda m, _d, spec: order.append(("apply", m)) or {"run": "r", "step": 4})
    monkeypatch.setattr(selfgen, "generate_local", lambda m, *_a: order.append(("gen", m)))
    out = tmp_path / "a.jsonl"
    selfgen.answer_record_path(out).write_text("{}")
    a = argparse.Namespace(model="m", batch_size=8, max_tokens=10, force_memory=False,
                           kv_budget=None, kv_reserve_tokens=None, isolate_tokens=None,
                           tuned="r:4")
    todo = selfgen.fresh_jobs(type("T", (), {"apply_chat_template": staticmethod(
        lambda m, add_generation_prompt, tokenize: [1])}), [{"id": "x", "messages": []}])
    distill._generate_here(a, todo, out, selfgen.Sampling(10, 0.7, 1234), 0)
    assert seen["need"] == 123
    assert order == [("apply", "model"), ("gen", "model")]
    run = json.loads(selfgen.answer_record_path(out).read_text())["runs"][-1]
    assert run["tuned"] == {"spec": "r:4", "run": "r", "step": 4, "path": "in-place"}


def test_a_greedy_resume_is_noted_as_the_same_text():
    from vqlab.fit import selfgen
    assert selfgen.resume_facts(selfgen.Sampling(10, 0.0, 1), 3) == {
        "resumed_after": 3, "same_text_as_unkilled": True}
    assert selfgen.resume_facts(selfgen.Sampling(10, 0.7, 1), 0) == {}


def _hot_then_cool(monkeypatch):
    from vqlab.core.box import thermal
    temps = iter([95.0, 60.0])
    monkeypatch.setattr(thermal, "die_temp", lambda: next(temps, 60.0))
    monkeypatch.setattr(thermal.time, "sleep", lambda s: None)


def test_generate_records_its_thermal_pauses_in_its_run(tmp_path, monkeypatch):
    import argparse

    import mlx_lm.utils

    import vqlab.family.model_loader as loader
    from vqlab.core.artifacts import artifact
    from vqlab.fit import selfgen

    class Art:
        config: ClassVar[dict] = {"num_hidden_layers": 2, "num_attention_heads": 4,
                                  "hidden_size": 32, "vocab_size": 40}

        @staticmethod
        def size():
            return 1000

    class Tok:
        @staticmethod
        def apply_chat_template(messages, add_generation_prompt, tokenize):
            return [1] * len(messages)
    _hot_then_cool(monkeypatch)
    monkeypatch.setattr(artifact.Artifact, "open", staticmethod(lambda _p: Art))
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda _p: Tok)
    monkeypatch.setattr(loader, "load_artifact", lambda _p: (None, None))
    monkeypatch.setattr(selfgen, "generate_local",
                        lambda *a: a[-2]())          # one step: hot, then cool
    out = tmp_path / "a.jsonl"
    selfgen.answer_record_path(out).write_text("{}")
    a = argparse.Namespace(model="m", batch_size=8, max_tokens=100, force_memory=True,
                           device="cpu", kv_budget=None,
                           kv_reserve_tokens=None, isolate_tokens=None, tuned=None)
    distill._generate_here(a, [selfgen.Job({"id": "x", "messages": [{}]}, [1])], out,
                           selfgen.Sampling(100, 0.0, 1234), 0)
    (run,) = json.loads(selfgen.answer_record_path(out).read_text())["runs"]
    assert [p["start_c"] for p in run["memory"]["thermal_pauses"]] == [95.0]


def test_generate_holds_its_caches_to_the_kv_budget_and_records_it(tmp_path, monkeypatch):
    """--kv-budget prices the guard's estimate and the Admission the
    generator runs under; the run entry keeps the budget and the peaks; a
    budget that cannot hold one sequence is refused before loading."""
    import argparse

    import mlx_lm.utils

    import vqlab.family.model_loader as loader
    from vqlab.core.artifacts import artifact
    from vqlab.core.box import memory
    from vqlab.fit import selfgen
    from vqlab.util.fs import GIB

    class Art:
        config: ClassVar[dict] = {"num_hidden_layers": 2, "num_attention_heads": 4,
                                  "hidden_size": 32, "vocab_size": 40}

        @staticmethod
        def size():
            return 1000

    class Tok:
        @staticmethod
        def apply_chat_template(messages, add_generation_prompt, tokenize):
            return [1] * len(messages)
    guarded, ran = [], []

    def generate_local(*a):
        a[-1].note(7, 2)
        ran.append(a[-1])
    monkeypatch.setattr(artifact.Artifact, "open", staticmethod(lambda _p: Art))
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda _p: Tok)
    monkeypatch.setattr(loader, "load_artifact", lambda _p: (None, None))
    monkeypatch.setattr(memory, "guard", lambda need, *_a: guarded.append(need) or {})
    monkeypatch.setattr(memory, "usable_bytes", lambda: 10 ** 12)
    monkeypatch.setattr(selfgen, "generate_local", generate_local)
    out = tmp_path / "a.jsonl"
    selfgen.answer_record_path(out).write_text("{}")
    one = selfgen.cache_peak_bytes(Art.config, [3 + 100])
    a = argparse.Namespace(model="m", batch_size=8, max_tokens=100, force_memory=False,
                           device="cpu", kv_budget=2.5 * one / GIB,
                           kv_reserve_tokens=None, isolate_tokens=None, tuned=None)
    todo = [selfgen.Job({"id": f"p{i}", "messages": [{}] * 3}, [1] * 3) for i in range(4)]
    distill._generate_here(a, todo, out, selfgen.Sampling(100, 0.0, 1234), 0)
    budget = int(2.5 * one)
    assert guarded == [selfgen.memory_estimate(1000, Art.config, 4, 3, 100, budget)]
    assert (ran[0].budget_bytes, ran[0].gap_steps) == (budget, selfgen.ADMIT_GAP_STEPS)
    (run,) = json.loads(selfgen.answer_record_path(out).read_text())["runs"]
    assert run["kv_budget_gib"] == round(budget / GIB, 2)
    assert (run["peak_live_tokens"], run["peak_live_sequences"]) == (7, 2)
    a.kv_budget = 0.5 * one / GIB
    with pytest.raises(DistillError, match="cannot hold one sequence"):
        distill._generate_here(a, todo, out, selfgen.Sampling(100, 0.0, 1234), 0)
    # a budget past what is usable beside the weights, unless forced
    monkeypatch.setattr(memory, "usable_bytes", lambda: 1000 + 2 * one)
    a.kv_budget = 2.5 * one / GIB
    with pytest.raises(DistillError, match="usable now beside the weights"):
        distill._generate_here(a, todo, out, selfgen.Sampling(100, 0.0, 1234), 0)
    a.force_memory = True
    distill._generate_here(a, todo, out, selfgen.Sampling(100, 0.0, 1234), 0)


def test_a_reserve_without_isolation_is_refused_when_the_whole_cap_cannot_fit(monkeypatch):
    """At the 27B shape, 16 answers to 32768 do not fit 60 GiB beside the
    weights: a reserve alone is refused; with --isolate-tokens it runs."""
    import argparse

    from vqlab.core.box import memory
    from vqlab.fit import selfgen
    from vqlab.util.fs import GIB
    cfg = {"num_hidden_layers": 64, "full_attention_interval": 4,
           "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
           "hidden_size": 5120, "vocab_size": 248320, "linear_conv_kernel_dim": 4,
           "linear_key_head_dim": 128, "linear_value_head_dim": 128,
           "linear_num_key_heads": 16, "linear_num_value_heads": 48}
    monkeypatch.setattr(memory, "usable_bytes", lambda: 90 * GIB)
    a = argparse.Namespace(kv_budget=None, force_memory=False, max_tokens=32768,
                           kv_reserve_tokens=8192, isolate_tokens=None)
    with pytest.raises(DistillError, match="add --isolate-tokens"):
        distill._kv_budget(a, 30 * GIB, cfg, 16, 1000)
    a.isolate_tokens = 16384
    assert distill._kv_budget(a, 30 * GIB, cfg, 16, 1000) > 0
    a.kv_reserve_tokens = a.isolate_tokens = None
    assert distill._kv_budget(a, 30 * GIB, cfg, 16, 1000) > 0
    worst = selfgen.cache_peak_bytes(cfg, [1000 + 32768] * 16)
    assert worst > selfgen.kv_room(90 * GIB, 30 * GIB, cfg, 16) - selfgen.UNPRICED_BYTES


def test_each_targets_split_records_its_own_pauses_in_its_meta_record(monkeypatch):
    import argparse
    _hot_then_cool(monkeypatch)
    mem = {"estimate_gib": 1.0}
    a = argparse.Namespace(force_memory=True)
    (check, record), (_, other) = distill._split_watch(a, mem), distill._split_watch(a, mem)
    check()
    assert record["memory"]["estimate_gib"] == 1.0
    assert record["memory"]["thermal_pauses"][0]["what"] == "the targets pass"
    assert other["memory"]["thermal_pauses"] == [] and "thermal_pauses" not in mem


def test_targets_dry_run_loads_nothing(capsys, monkeypatch):
    import vqlab.family.model_loader as loader

    def refuse(*_a, **_k):
        raise AssertionError("the dry run loaded a model")
    monkeypatch.setattr(loader, "load_artifact", refuse)
    assert distill.main(["targets", "--teacher", "/nowhere", "--out", "/nowhere/c",
                         "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and json.loads(out.split("Plan:")[1])["rows"] == 64


def test_targets_text_dry_run_plans_every_row(capsys):
    distill.main(["targets", "--teacher", "t", "--out", "o", "--text", "x.jsonl",
                  "--dry-run"])
    plan = json.loads(capsys.readouterr().out.split("Plan:")[1])
    assert plan["rows"] == "all" and plan["valid_rows"] == "the file's held-out rows"


def test_targets_refuses_an_empty_seeds_file_before_loading(tmp_path):
    f = tmp_path / "topics.tsv"
    f.write_text("# nothing yet\n")
    with pytest.raises(SystemExit, match=r"REFUSED: .*holds no seeds"):
        distill.main(["targets", "--teacher", "t", "--out", "o", "--seeds-file", str(f),
                      "--dry-run"])


def test_library_refusals_become_exits(tmp_path, monkeypatch):
    def refuse(_a):
        raise DistillError("nope")
    monkeypatch.setitem(distill.COMMANDS, "export", refuse)
    with pytest.raises(SystemExit, match="REFUSED: nope"):
        distill.main(["export", "--run", str(tmp_path), "--out", str(tmp_path / "o")])


def test_targets_merge_refuses_a_split_that_is_not_bucketed(tmp_path):
    (tmp_path / "a").mkdir()
    with pytest.raises(SystemExit, match="not a length-bucketed"):
        distill.main(["targets-merge", "--into", str(tmp_path / "a"),
                      "--add", str(tmp_path / "b")])


def test_export_refuses_an_unfinished_run(tmp_path):
    (tmp_path / "run.json").write_text("{}")
    (tmp_path / "state.json").write_text(json.dumps({"step": 3, "done": False}))
    with pytest.raises(SystemExit, match="not finished"):
        distill.main(["export", "--run", str(tmp_path), "--out", str(tmp_path / "o")])


def test_selftest_names_its_module():
    with pytest.raises(SystemExit, match=r"vqlab\.selftest\.distill_checks"):
        distill.main(["selftest"])


def _tiny_run_inputs(tmp_path):
    import numpy as np

    from vqlab.selftest import synthetic_model as sm
    teacher = sm.tiny_lm()
    student, _ = sm.tiny_vq_student(teacher)
    base = sm.save_tiny_artifact(student, tmp_path / "base")
    rows = np.zeros((2, 16), dtype=np.int32)
    return base, sm.tiny_targets(teacher, rows, tmp_path / "targets")


def _machine(monkeypatch, ram_gib, avail_gib):
    from vqlab.core.box import memory
    monkeypatch.setattr(memory, "ram_bytes", lambda: ram_gib * 2**30)
    monkeypatch.setattr(memory, "available_bytes", lambda: avail_gib * 2**30)
    monkeypatch.setattr(memory, "top_holders", lambda n=5: [memory.Holder(9, 2**30, "hog")])
    loaded = []
    monkeypatch.setattr("vqlab.family.model_loader.load_artifact",
                        lambda *a, **k: loaded.append(a) or (_ for _ in ()).throw(AssertionError))
    return loaded


def test_train_pauses_with_exit_75_before_loading_when_memory_is_busy(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    base, cache = _tiny_run_inputs(tmp_path)
    loaded = _machine(monkeypatch, 96, 0)
    argv = ["train", "--artifact", str(base), "--targets", str(cache),
            "--out", str(tmp_path / "run")]
    with pytest.raises(SystemExit) as e:
        distill.main(argv)
    assert e.value.code == 75 and not loaded
    err = capsys.readouterr().err
    assert err.startswith("PAUSED-MEMORY:") and "hog (pid 9)" in err


def test_train_refuses_a_step_larger_than_the_machine(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    base, cache = _tiny_run_inputs(tmp_path)
    loaded = _machine(monkeypatch, 0, 0)
    with pytest.raises(SystemExit, match=r"REFUSED: .*larger machine"):
        distill.main(["train", "--artifact", str(base), "--targets", str(cache),
                      "--out", str(tmp_path / "run")])
    assert not loaded


def test_a_canary_cache_needs_a_canary_interval(tmp_path):
    with pytest.raises(SystemExit, match="REFUSED: --canary-cache needs --eval-every"):
        distill.main(["train", "--artifact", "a", "--targets", "t", "--out",
                      str(tmp_path / "run"), "--canary-cache", "c"])


def _selfgen_identity(tmp_path, monkeypatch, body, framing):
    from vqlab.fit import targets
    f = tmp_path / "topics.tsv"
    f.write_text(body)
    seen = []
    monkeypatch.setattr(targets, "write_split", lambda _m, _d, identity, *_a: seen.append(identity))
    a = distill.parser().parse_args(["targets", "--teacher", "t", "--out", str(tmp_path / "c"),
                                     "--seeds-file", str(f), "--seed-framing", framing,
                                     "--valid-frac", "0"])
    distill._score_selfgen(a, None, None, tmp_path / "c", 1, 0, {}, {})
    return seen[0]


def test_the_split_identity_covers_the_seeds_file_and_framing(tmp_path, monkeypatch):
    raw = _selfgen_identity(tmp_path, monkeypatch, "a\nb\t2\n", "raw")
    assert raw["seed_framing"] == "raw" and raw["seeds_n"] == 3 and "seeds" not in raw
    assert _selfgen_identity(tmp_path, monkeypatch, "a\nb\t3\n", "raw") != raw
    assert _selfgen_identity(tmp_path, monkeypatch, "a\nb\t2\n", "raw") == raw


def test_targets_student_template_needs_text():
    with pytest.raises(SystemExit, match="give --text"):
        distill.main(["targets", "--teacher", "t", "--out", "o", "--student-template", "s",
                      "--dry-run"])


def test_rest_loss_refuses_a_temperature(tmp_path):
    with pytest.raises(SystemExit, match="--temp 1"):
        distill.main(["train", "--artifact", str(tmp_path), "--targets", str(tmp_path),
                      "--out", str(tmp_path / "r"), "--loss", "rest", "--device", "cpu"])


@pytest.mark.usefixtures("cpu")
def test_cross_template_targets_cache_the_students_rows_masked(tmp_path, monkeypatch):
    """`targets --text --student-template`: the teacher scores its own rows,
    the cache holds the student's rows with weights on the answer only,
    held-out conversations as valid/, the extra-id mass in the meta."""
    import argparse

    import mlx.core as mx
    import mlx_lm.utils
    import numpy as np

    from vqlab.core.source import topk_cache
    from vqlab.fit import targets
    from vqlab.selftest import synthetic_model as sm

    teacher, student = _ChatTok(True), _ChatTok(False)
    student_dir = tmp_path / "student"
    student_dir.mkdir()
    (student_dir / "tokenizer_config.json").write_text("{}")
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda _p: student)
    text = tmp_path / "answers.jsonl"
    recs = []
    for i, hold in enumerate([False, False, False, True]):
        msgs = [{"role": "user", "content": "x" * (i + 1)}]
        prompt = teacher.apply_chat_template(msgs, True, True)
        recs.append({"id": f"q{i}", "holdout": hold, "messages": msgs, "stop": "eos",
                     "prompt_tokens": len(prompt), "tokens": [*prompt, 20 + i, 30, 40]})
    recs.append({**recs[0], "id": "cut", "stop": "length"})   # unfinished: skipped
    text.write_text("".join(json.dumps(r) + "\n" for r in recs))
    a = argparse.Namespace(seq_len=12, top_k=8, batch_size=2, seed=1234,
                           student_template=str(student_dir), force_memory=True,
                           drop_ids="21", include_capped=False)
    out = tmp_path / "cache"
    said: list[str] = []
    monkeypatch.setattr(distill, "_log", said.append)
    distill._score_cross(a, sm.tiny_lm(), teacher, text, out, None, {"teacher": "t"},
                         {"forced": True})
    t = targets.Targets.load(out)
    eos = student.eos_token_id      # a finished answer's end-of-turn id is a target
    assert t.tokens.shape == (3, 12)
    assert t.tokens[0, :7].tolist() == [6, 3, 4, 20, 30, 40, eos]
    assert t.weights[0].tolist() == [0, 0, 1, 1, 1, 1] + [0] * 6
    meta = json.loads((out / topk_cache.META).read_text())
    assert meta["batch_sums"]["answer_positions"] == 12 and meta["loss_weights"] == "answer"
    assert meta["answer_end"] == "eos"
    # ids 94, 95 the student's vocabulary lacks, 21 named
    assert meta["drop_ids"] == [21, 94, 95]
    assert not np.isin(np.array(t.batch(range(3))[1]), [21, 94, 95])[
        np.array(t.batch(range(3))[2]) > -60000].any()
    assert len(targets.Targets.load(out / targets.VALID)) == 1
    assert any("3 conversations" in m and "(1 stopped at their cap skipped" in m
               for m in said)
    lp = t.batch(range(1))[2]
    assert float(mx.min(lp[0, 2:6])) > -100      # answer positions carry the teacher's top-k
    assert np.all(np.array(lp[0, 6:]) == np.float16(-65504))


def test_latent_flags_need_vq_latent(tmp_path):
    with pytest.raises(SystemExit, match="REFUSED: --latent-dtype / --latent-opt"):
        distill.main(["train", "--artifact", "a", "--targets", "t", "--out",
                      str(tmp_path / "run"), "--latent-opt", "sign"])


def test_stage_alpha_lr_needs_stage_alpha_and_defaults_with_it(tmp_path):
    with pytest.raises(SystemExit, match="REFUSED: --stage-alpha-lr sets stage-alpha's lr"):
        distill.main(["train", "--artifact", "a", "--targets", "t", "--out",
                      str(tmp_path / "run"), "--stage-alpha-lr", "1e-3"])
    base = ["train", "--artifact", "a", "--targets", "t", "--out", str(tmp_path / "run")]
    staged = distill._train_config(distill.parser().parse_args([*base, "--train", "stage-alpha"]))
    assert staged.stage_alpha_lr == distill.DEFAULT_STAGE_ALPHA_LR
    assert distill._train_config(distill.parser().parse_args(base)).stage_alpha_lr == 0.0


def test_lora_flags_need_a_lora_group_and_no_latent(tmp_path):
    with pytest.raises(SystemExit, match="REFUSED: --lora-rank / --lora-alpha"):
        distill.main(["train", "--artifact", "a", "--targets", "t", "--out",
                      str(tmp_path / "run"), "--lora-rank", "8"])
    with pytest.raises(SystemExit, match="REFUSED: --lora-rank-experts sets lora-experts"):
        distill.main(["train", "--artifact", "a", "--targets", "t", "--out",
                      str(tmp_path / "run"), "--train", "lora-attn", "--lora-rank-experts",
                      "4"])
    with pytest.raises(SystemExit, match="REFUSED: a LoRA run exports merged"):
        distill.main(["train", "--artifact", "a", "--targets", "t", "--out",
                      str(tmp_path / "run"), "--train", "lora-attn,vq-latent"])


def _plain_llama_artifact(tmp_path):
    """A tiny llama saved with a loadable config (load_artifact reads it)."""
    import dataclasses

    from vqlab.selftest import synthetic_model as sm
    from vqlab.util.fs import write_json
    model = sm.tiny_lm()
    d = sm.save_tiny_artifact(model, tmp_path / "base")
    args = {k: v for k, v in dataclasses.asdict(model.args).items() if v is not None}
    write_json(d / "config.json", {**args, "max_position_embeddings": 512,
                                   "torch_dtype": "float32"})
    return model, d


def test_trained_sizes_price_lora_and_full_linear(tmp_path):
    """r x (in + out) per adapted linear; full-linear's out x in per plain
    linear; per layer for disk streaming."""
    from vqlab.core.artifacts.artifact import Artifact
    from vqlab.fit import distill_train, vq_train
    G = vq_train.Group
    _, d = _plain_llama_artifact(tmp_path)
    cfg = distill_train.TrainConfig(groups=frozenset({G.LORA_ATTN, G.LORA_MLP,
                                                      G.FULL_LINEAR}), lora_rank=4)
    got = distill._trained_sizes(Artifact.open(d), cfg)
    per_layer = 4 * 4 * (64 + 64) + 3 * 4 * (64 + 128)      # q k v o; gate up down
    full_layer = 4 * 64 * 64 + 3 * 64 * 128
    assert (got.lora, got.lora_layer) == (2 * per_layer, per_layer)
    assert (got.full, got.full_layer) == (2 * full_layer, full_layer)
    assert got.held("disk") == (per_layer, full_layer)
    assert got.upcast_width == 6 * 64 + 128                  # q k v o gate up in 64, down 128
    lora = got.lora
    assert distill_train.trained_bytes(lora, 0) == lora * 24
    plain = distill_train.TrainConfig(groups=cfg.groups)
    assert distill_train.extra_bytes(plain, {}, 10, 96, got.upcast_width) == \
        10 * got.upcast_width * 4 * distill_train.LORA_UPCAST_COPIES
    assert distill_train.memory_estimate(0, 0, trained=100) == 100
    experts = distill_train.TrainConfig(groups=frozenset({G.LORA_EXPERTS}), lora_rank=4)
    with pytest.raises(DistillError, match="lora-experts: no linear this artifact stores"):
        distill._trained_sizes(Artifact.open(d), experts)


def test_adapters_the_artifact_does_not_store_are_refused():
    """A loader that renames a linear (an HF prefix): its adapter could be
    trained but never merged, so the run is refused before training."""
    from vqlab.fit import distill_train, vq_train
    from vqlab.selftest import synthetic_model as sm

    class Renamed:
        modules: ClassVar[dict] = {}
    cfg = distill_train.TrainConfig(groups=frozenset({vq_train.Group.LORA_ATTN}),
                                    lora_rank=2, lora_alpha=4.0)
    with pytest.raises(DistillError, match="8 adapted linears are not stored"):
        distill._add_lora(sm.tiny_lm(), cfg, Renamed(), 0)


def test_a_lora_train_run_through_the_command(tmp_path, monkeypatch):
    """`fit distill train --train lora-attn` on the CPU: adapters wrapped
    before unfreeze, recorded rank and alpha, only lora_a / lora_b trained."""
    import numpy as np

    from vqlab.fit import distill_train
    from vqlab.selftest import synthetic_model as sm
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    teacher, base = _plain_llama_artifact(tmp_path)
    cache = sm.tiny_targets(teacher, np.zeros((2, 16), dtype=np.int32), tmp_path / "targets")
    run = tmp_path / "run"

    def load(path, lazy=False):           # the weights, without a tokenizer
        m = sm.tiny_lm()
        m.load_weights(str(path / "model.safetensors"))
        return m, None
    monkeypatch.setattr("vqlab.family.model_loader.load_artifact", load)
    assert distill.main(["train", "--artifact", str(base), "--targets", str(cache),
                         "--out", str(run), "--train", "lora-attn", "--steps", "2",
                         "--lora-rank", "2", "--lr", "1e-3", "--device", "cpu",
                         "--parity-tokens", "4"]) == 0
    rec = json.loads((run / distill_train.RUN_JSON).read_text())
    assert rec["config"]["lora_rank"] == 2 and rec["config"]["lora_alpha"] == 4.0
    assert rec["config"]["lora_lr"] == 1e-4          # the LoRA default, recorded
    assert rec["parity"]["max_abs_diff"] == 0.0
    assert {k.rsplit(".", 1)[-1] for k in rec["trainable"]} == {"lora_a", "lora_b"}


PIPE_TRAIN = ["--train", "lora-attn", "--steps", "3", "--lora-rank", "2", "--lr", "1e-3",
              "--device", "cpu", "--parity-tokens", "4", "--batch-size", "2",
              "--snapshot-every", "1"]


class GatherLink:
    """`Link.gather` with fixed free memory per rank, in GiB."""

    def __init__(self, free_gib):
        self.free = free_gib

    def gather(self, value):
        del value
        return self.free


def test_pipeline_cuts_are_given_chosen_by_free_memory_or_read_back(tmp_path, monkeypatch):
    import argparse

    from vqlab.fit import distill_train
    from vqlab.util.fs import GIB
    costs = distill_train.StageCosts([GIB] * 40, 0, 0)
    a = argparse.Namespace(pipeline_cut="12,30", force_memory=False, price_from=None)
    assert distill._pipeline_cuts(a, tmp_path, costs, None) == (12, 30)
    a.pipeline_cut = "auto"
    monkeypatch.setattr("vqlab.core.box.memory.usable_bytes", lambda: 0)
    assert distill._pipeline_cuts(a, tmp_path, costs, GatherLink([10, 30])) == (10,)
    with pytest.raises(distill.memory.TooLargeForMachine, match="no pipeline split"):
        distill._pipeline_cuts(a, tmp_path, costs, GatherLink([5, 5]))
    a.force_memory = True           # still balanced, over budget
    assert distill._pipeline_cuts(a, tmp_path, costs, GatherLink([5, 5])) == (20,)
    a.force_memory = False
    (tmp_path / distill_train.RUN_JSON).write_text(json.dumps(
        {"config": {"pipeline_cuts": [17]}}))
    assert distill._pipeline_cuts(a, tmp_path, costs, None) == (17,)     # a resume
    # a new run priced from a measured pipelined run takes the cuts it measured
    measured = tmp_path / "measured"
    measured.mkdir()
    (measured / distill_train.RUN_JSON).write_text(json.dumps(
        {"config": {"pipeline_cuts": [9]}}))
    a.price_from = str(measured)
    assert distill._pipeline_cuts(a, tmp_path / "new", costs, None) == (9,)
    assert distill._pipeline_cuts(a, tmp_path, costs, None) == (17,)     # a resume first


def test_launch_routes_its_train_args(tmp_path, monkeypatch):
    from vqlab.fit import pipeline_launch
    seen = []
    monkeypatch.setattr(pipeline_launch, "command",
                        lambda names, args, backend: seen.append((names, args, backend))
                        or ["mlx.launch"])
    assert distill.main(["launch", "--boxes", "a,b", "--dry-run", "--", "--out", "o",
                         "--pipeline-cut", "auto"]) == 0
    assert distill.main(["launch", "--boxes", "a,b", "--backend", "jaccl", "--dry-run",
                         "--", "--pipeline-cut", "1"]) == 0
    assert seen == [(["a", "b"], ["--out", "o", "--pipeline-cut", "auto"], "ring"),
                    (["a", "b"], ["--pipeline-cut", "1"], "jaccl")]


def test_launch_exits_by_the_runs_own_record(tmp_path, monkeypatch):
    """mlx.launch exits 0 whatever its ranks did: the launch is done only
    when every stage's state says so, else 1 (a rerun resumes)."""
    import subprocess

    from vqlab.fit import distill_train, pipeline_launch
    monkeypatch.setattr(pipeline_launch, "command", lambda names, args, backend: ["mlx.launch"])
    monkeypatch.setattr(subprocess, "run",
                        lambda argv, check: subprocess.CompletedProcess(argv, 0))
    argv = ["launch", "--boxes", "a,b", "--", "--out", str(tmp_path), "--pipeline-cut", "1"]
    assert distill.main(argv) == 1                      # no stage ever started
    for name in ("0-1", "1-2"):
        (tmp_path / distill_train.STAGES_DIR / name).mkdir(parents=True)
        distill_train.State(step=2, done=name == "0-1").write(
            tmp_path / distill_train.STAGES_DIR / name)
    assert distill.main(argv) == 1                      # one stage unfinished
    distill_train.State(step=2, done=True).write(tmp_path / distill_train.STAGES_DIR / "1-2")
    assert distill.main(argv) == 0
    monkeypatch.setattr(subprocess, "run",
                        lambda argv, check: subprocess.CompletedProcess(argv, 3))
    assert distill.main(argv) == 3                      # mlx.launch's own failure


def test_a_pipelined_train_run_through_the_command_equals_the_one_process_run(
        tmp_path, monkeypatch):
    """`fit distill train --pipeline-cut auto` as two CPU ranks under
    mlx.launch (tests/pipeline_rank.py: the CLI with the test loader):
    the cut chosen and recorded, a top-level run.json naming the stages,
    each stage's own run.json (its parity gate, chained through the stages,
    the one-process gate's numbers) and an init holding only its params, and the
    params export reads (the stages' union) equal to the same command run
    in one process, bit for bit (one microbatch a step). Then --init-from:
    a pipelined run continuing from the one-process run's final, and from
    the pipelined run's own step-2 snapshot (its stages' unioned), each
    equals the one-process run continuing from the same source."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    import mlx.core as mx
    import numpy as np

    from vqlab.fit import distill_train, pipeline_launch
    from vqlab.selftest import synthetic_model as sm
    try:
        launch = pipeline_launch.mlx_launch()
    except DistillError:
        pytest.skip("mlx.launch is not installed")
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    teacher, base = _plain_llama_artifact(tmp_path)
    rows = np.random.default_rng(3).integers(0, sm.DISTILL_VOCAB, (4, 16)).astype(np.int32)
    cache = sm.tiny_targets(teacher, rows, tmp_path / "targets")
    common = ["train", "--artifact", str(base), "--targets", str(cache), *PIPE_TRAIN]

    def load(path, lazy=False):
        m = sm.tiny_lm()
        m.load_weights(str(path / "model.safetensors"))
        return m, None
    monkeypatch.setattr("vqlab.family.model_loader.load_artifact", load)
    whole = tmp_path / "whole"
    assert distill.main([*common, "--out", str(whole)]) == 0
    tests = Path(__file__).resolve().parent

    def pipelined(out: Path, *extra: str) -> str:
        proc = subprocess.run(
            [launch, "-n", "2", "--", sys.executable, str(tests / "pipeline_rank.py"),
             *common, "--out", str(out), "--pipeline-cut", "auto", "--micro-rows", "2",
             *extra],
            capture_output=True, text=True, timeout=300, check=False,
            env={**os.environ, "PYTHONPATH": str(tests.parent / "src"),
                 "VQLAB_SCRATCH": str(tmp_path)})
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return proc.stdout + proc.stderr

    def equal(run: Path, ref_run: Path) -> bool:
        got = distill_train.tuned_params(run, 0)
        ref = dict(mx.load(str(ref_run / distill_train.FINAL)))
        return set(got) == set(ref) and all(mx.array_equal(got[k], ref[k]).item()
                                            for k in ref)
    pipe = tmp_path / "pipe"
    pipelined(pipe)
    top = json.loads((pipe / distill_train.RUN_JSON).read_text())
    assert top["config"]["pipeline_cuts"] == [1] and top["config"]["micro_rows"] == 2
    assert top["stages"] == ["stages/0-1", "stages/1-2"]
    gate = json.loads((whole / distill_train.RUN_JSON).read_text())["parity"]
    for name, lo in (("0-1", 0), ("1-2", 1)):
        sub = pipe / distill_train.STAGES_DIR / name
        rec = json.loads((sub / distill_train.RUN_JSON).read_text())
        assert {k: v for k, v in rec["parity"].items() if k != "peak_bytes"} == {
            k: v for k, v in gate.items() if k != "peak_bytes"}
        assert rec["stage"][0] == lo and all(f"layers.{lo}." in k for k in rec["trainable"])
        assert set(mx.load(str(sub / distill_train.INIT))) == set(rec["trainable"])
    assert equal(pipe, whole)
    for name, source in (("from-whole", str(whole)), ("from-pipe", f"{pipe}:2")):
        ref_run, run = tmp_path / f"{name}-whole", tmp_path / f"{name}-pipe"
        assert distill.main([*common, "--out", str(ref_run), "--init-from", source]) == 0
        pipelined(run, "--init-from", source)
        top = json.loads((run / distill_train.RUN_JSON).read_text())
        assert top["init_from"] == json.loads(
            (ref_run / distill_train.RUN_JSON).read_text())["init_from"]
        assert equal(run, ref_run), name
    _priced_from_its_stages(pipelined(tmp_path / "priced", "--price-from", str(pipe)), pipe)


def _priced_from_its_stages(said: str, measured) -> None:
    """A pipelined run under --price-from a measured pipelined run took its
    cuts, and each stage was priced from the same stage's step peak."""
    from vqlab.fit import distill_train
    for name in ("0,1", "1,2"):
        assert (f"memory: stage [{name}) priced from --price-from "
                f"{measured / distill_train.STAGES_DIR}") in said
    assert f"the cuts --price-from {measured} measured [1]" in said


def test_latent_sizes_count_the_band_and_the_stored_codes():
    """_latent_sizes: weights per layer from the config, code bytes as the
    shards store them (packed K512 at 9 bits, not a uint16 per code; a
    uint16 K16 tensor at 2 bytes, not 4 bits), the band only with
    --latent-layers."""
    stored = {f"model.layers.{i}.mlp.experts.up_proj.codes": 4 * 8 * 4 * 9 // 8
              for i in range(3)}
    stored["model.layers.0.self_attn.q_proj.codes"] = 8 * 2 * 2

    class Art:
        @property
        def vq_entries(self):
            return {**self.map("vq_linear"), **self.map("vq_modules")}

        def map(self, name):
            if name == "vq_modules":
                return {f"model.layers.{i}.mlp.experts.up_proj":
                        {"experts": 4, "out": 8, "in": 16, "k": 512, "dim": 4,
                         "pack_bits": 9} for i in range(3)}
            return {"model.layers.0.self_attn.q_proj": {"out": 8, "in": 8, "k": 16, "dim": 4}}

        def stored_bytes(self, keys):
            return sum(stored[k] for k in keys)
    sizes, largest = distill._latent_sizes(Art(), None)
    assert (sizes.latent_weights, largest) == (3 * 512 + 64, 512 + 64)
    assert sizes.code_count == (3 * 512 + 64) // 4
    assert sizes.code_bytes == sum(stored.values())
    band, _ = distill._latent_sizes(Art(), frozenset({1, 2}))
    assert band.latent_weights == 2 * 512
    assert band.code_bytes == 2 * 4 * 8 * 4 * 9 // 8     # only the band's codes priced


def test_init_from_through_the_command(tmp_path, monkeypatch):
    """`train --init-from RUN:STEP`: the new run records its source, its
    step 0 is the source snapshot (a new group from the base), a resume
    without the same --init-from is another run, and its export merges
    its own whole values."""
    import mlx.core as mx
    import numpy as np

    from vqlab.fit import distill_train
    from vqlab.selftest import synthetic_model as sm
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    teacher, base = _plain_llama_artifact(tmp_path)
    cache = sm.tiny_targets(teacher, np.zeros((2, 16), dtype=np.int32), tmp_path / "targets")

    def load(path, lazy=False):
        m = sm.tiny_lm()
        m.load_weights(str(path / "model.safetensors"))
        return m, None
    monkeypatch.setattr("vqlab.family.model_loader.load_artifact", load)
    common = ["train", "--artifact", str(base), "--targets", str(cache), "--lora-rank", "2",
              "--lr", "1e-3", "--lora-lr", "1e-2", "--device", "cpu", "--parity-tokens", "4"]
    source, run = tmp_path / "source", tmp_path / "run"
    assert distill.main([*common, "--out", str(source), "--train", "lora-attn",
                         "--steps", "2", "--snapshot-every", "1"]) == 0
    new = [*common, "--out", str(run), "--train", "lora-attn,lora-mlp", "--steps", "0"]
    assert distill.main([*new, "--init-from", f"{source}:1"]) == 0
    rec = json.loads((run / distill_train.RUN_JSON).read_text())
    assert rec["init_from"]["run"] == str(source.resolve())
    assert rec["init_from"]["step"] == 1 and rec["init_from"]["groups"] == ["lora-attn"]
    zero = mx.load(str(run / distill_train.FINAL))
    snap = mx.load(str(distill_train.snapshot(source, 1)))
    assert all(mx.array_equal(zero[k], v).item() for k, v in snap.items())
    assert all(not mx.any(v).item() for k, v in zero.items()
               if ".mlp." in k and k.endswith("lora_b"))
    with pytest.raises(SystemExit, match="init_from differ"):
        distill.main(new)
    with pytest.raises(SystemExit, match="init_from differ"):
        distill.main([*new, "--init-from", f"{source}:2"])
    assert distill.main(["export", "--run", str(run), "--out", str(tmp_path / "merged")]) == 0


class _ChatTok:
    """A toy chat template over the synthetic vocabulary (the teacher's has
    a system line and two ids the student lacks)."""
    eos_token_id = 0

    def __init__(self, system):
        self.system = system

    def get_vocab(self):
        from vqlab.selftest import synthetic_model as sm
        return {f"t{i}": i for i in range(sm.DISTILL_VOCAB - (0 if self.system else 2))}

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        ids = ([1, 2] if self.system else []) + [5 + len(m["content"]) for m in messages]
        return ids + ([3, 4] if add_generation_prompt else [])


def _bucketed_cross(tmp_path, monkeypatch, answers, buckets=(8, 12), model=None):
    """`_score_cross` under `buckets` over finished conversations of the
    given (answer targets, holdout) -> the out dir; the last target is the
    end-of-turn id align appends. The teacher's prompt is 5 ids, so a row
    needs 4 + answer positions."""
    import argparse

    import mlx_lm.utils

    from vqlab.selftest import synthetic_model as sm
    teacher, student = _ChatTok(True), _ChatTok(False)
    student_dir = tmp_path / "student"
    student_dir.mkdir(exist_ok=True)
    (student_dir / "tokenizer_config.json").write_text("{}")
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda _p: student)
    text = tmp_path / "answers.jsonl"
    msgs = [{"role": "user", "content": "x"}]
    prompt = teacher.apply_chat_template(msgs, True, True)
    text.write_text("".join(json.dumps({
        "id": f"q{i}", "holdout": hold, "messages": msgs, "prompt_tokens": len(prompt),
        "stop": "eos", "tokens": [*prompt, *range(20, 19 + n)]}) + "\n"
        for i, (n, hold) in enumerate(answers)))
    a = argparse.Namespace(seq_len=1024, top_k=8, batch_size=2, seed=1234,
                           student_template=str(student_dir), force_memory=True,
                           drop_ids=None, include_capped=False)
    out = tmp_path / "cache"
    distill._score_cross(a, model or sm.tiny_lm(), teacher, text, out, None,
                         {"teacher": "t"}, {"forced": True}, buckets)
    return out


def test_bucketed_cross_template_targets_keep_every_conversation_whole(tmp_path, monkeypatch):
    """`targets --buckets 8,12`: each conversation whole in the smallest
    bucket that holds it, the longest dropped and counted, valid/ bucketed
    the same way, every bucket a cache of its own identity."""
    from vqlab.core.source import topk_cache
    from vqlab.fit import targets
    out = _bucketed_cross(tmp_path, monkeypatch,
                          [(3, False), (6, False), (9, False), (2, True)])
    m = json.loads((out / targets.BUCKETS).read_text())
    assert m["rows"] == {"8": 1, "12": 1} and m["dropped_too_long"] == 1
    assert m["longest_dropped"] == 13 and m["rule"] == targets.BUCKET_RULE
    t = targets.open_targets(out)
    assert t.sizes == [8, 12]
    short, long_ = t.caches
    assert long_.weights[0].sum() == 6                     # the whole answer, not clipped
    # the student's prompt is 3 ids: its last predicts answer token 0
    assert long_.weights[0].tolist() == [0, 0] + [1] * 6 + [0] * 4
    assert long_.tokens[0, :9].tolist() == [6, 3, 4, *range(20, 25), _ChatTok.eos_token_id]
    for c, size in ((short, 8), (long_, 12)):
        meta = c.meta
        assert meta["seq_len"] == size and meta["buckets"] == [8, 12]
        assert meta["batch_size"] == {8: 2, 12: 1}[size]       # rows_for(2, (8, 12))
    v = targets.open_targets(out / targets.VALID)
    assert v.sizes == [8] and len(v) == 1
    assert json.loads((out / targets.VALID / targets.BUCKETS).read_text())["rows"] == {
        "8": 1, "12": 0}
    assert not (out / targets.VALID / targets.bucket_dir(12) / topk_cache.META).exists()


def test_targets_buckets_need_one_conversation_per_row_and_no_token_cap():
    with pytest.raises(SystemExit, match="--student-template"):
        distill.main(["targets", "--teacher", "t", "--out", "o", "--text", "f",
                      "--buckets", "8,16"])
    with pytest.raises(SystemExit, match="--tokens"):
        distill.main(["targets", "--teacher", "t", "--out", "o", "--text", "f",
                      "--student-template", "s", "--buckets", "8,16", "--tokens", "64"])


def test_a_bucketed_train_run_through_the_command(tmp_path, monkeypatch):
    """`fit distill train --targets <bucketed set>`: the dearest bucket's
    step guards the run, the data order is in run.json, both buckets
    train, and --prefix (it would clip) is refused."""
    import numpy as np

    from vqlab.core.source import topk_cache
    from vqlab.fit import distill_train, targets
    from vqlab.selftest import synthetic_model as sm
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    teacher, base = _plain_llama_artifact(tmp_path)
    root = tmp_path / "targets"
    for size, n in ((8, 4), (32, 2)):
        sm.tiny_targets(teacher, np.ones((n, size), dtype=np.int32),
                        root / targets.bucket_dir(size))
    targets.write_manifest(root, {"teacher": "t"}, (8, 32), {8: 4, 32: 2}, 0, 0, {})
    # a single-cache valid/ beside the buckets: every bucket and it are canaries
    sm.tiny_targets(teacher, np.ones((1, 8), dtype=np.int32), root / targets.VALID)

    def load(path, lazy=False):           # the weights, without a tokenizer
        m = sm.tiny_lm()
        m.load_weights(str(path / "model.safetensors"))
        return m, None
    monkeypatch.setattr("vqlab.family.model_loader.load_artifact", load)
    seen = []
    real = distill_train.memory_estimate
    monkeypatch.setattr(distill_train, "memory_estimate",
                        lambda *a, **k: seen.append(a[1]) or real(*a, **k))
    canary = []
    real_c = distill_train.canary_bytes
    monkeypatch.setattr(distill_train, "canary_bytes",
                        lambda *a: canary.append(a[1:3]) or real_c(*a))
    run = tmp_path / "run"
    argv = ["train", "--artifact", str(base), "--targets", str(root), "--out", str(run),
            "--train", "lora-attn", "--steps", "4", "--lora-rank", "2", "--lr", "1e-3",
            "--device", "cpu", "--parity-tokens", "4", "--batch-size", "4",
            "--eval-every", "4", "--no-canary-stop"]
    assert distill.main(argv) == 0
    # each bucket's step tokens priced, then the parity forward's (priced
    # past the widest fused gate any runtime bakes, capped at the 32-token row)
    assert seen == [8 * 4, 32 * 1, 32]
    assert canary == [(1, 8)]          # the valid canary at the canary batch (1 row)
    rec = json.loads((run / distill_train.RUN_JSON).read_text())
    assert rec["data"]["sizes"] == [8, 32] and rec["data"]["rows_per_step"] == [4, 1]
    # no VQ module in this student: no fused gate, the graph's arm at 4 tokens
    assert rec["parity"]["tokens"] == 4
    assert rec["parity"]["arm"] == vq_train.ARM_GRAPH
    state = json.loads((run / distill_train.STATE).read_text())
    assert len(state["canary"][0][1]) == 1 and state["done"]
    with pytest.raises(SystemExit, match="clip"):
        distill.main([*argv[:6], str(tmp_path / "run2"), "--prefix", "4", *argv[7:]])
    assert (root / targets.bucket_dir(8) / topk_cache.META).exists()


def test_bucketed_targets_log_their_split_before_scoring_and_name_an_all_too_long_holdout(
        tmp_path, monkeypatch, capsys):
    from vqlab.fit import targets
    out = _bucketed_cross(tmp_path, monkeypatch, [(3, False), (9, False), (20, True)])
    got = capsys.readouterr()
    err = got.out + got.err
    plan = err.index("rows per bucket {8: 1, 12: 0}; 1 conversations longer than 12")
    assert plan < err.index(targets.bucket_dir(8))           # before the first write
    assert "all 1 of its conversations are longer than the largest bucket (12" in err
    assert not targets.valid_split(out)


def test_a_killed_bucketed_targets_run_keeps_finished_buckets_and_writes_the_manifest_last(
        tmp_path, monkeypatch):
    from vqlab.fit import targets
    real = targets.write_split
    wrote = []

    def dies_at_the_second(model, d, *a, **k):
        if d.name == targets.bucket_dir(12):
            raise KeyboardInterrupt
        wrote.append(d.name)
        return real(model, d, *a, **k)
    monkeypatch.setattr(targets, "write_split", dies_at_the_second)
    answers = [(3, False), (6, False)]
    with pytest.raises(KeyboardInterrupt):
        _bucketed_cross(tmp_path, monkeypatch, answers)
    out = tmp_path / "cache"
    assert wrote == [targets.bucket_dir(8)] and not (out / targets.BUCKETS).exists()
    monkeypatch.setattr(targets, "write_split", real)
    kept = []
    monkeypatch.setattr(distill, "_report", lambda d, meta: kept.append((d.name, meta is None)))
    _bucketed_cross(tmp_path, monkeypatch, answers)
    assert kept == [(targets.bucket_dir(8), True), (targets.bucket_dir(12), False)]
    assert targets.open_targets(out).sizes == [8, 12]


def test_targets_buckets_refuse_an_explicit_seq_len():
    with pytest.raises(SystemExit, match="drop --seq-len"):
        distill.main(["targets", "--teacher", "t", "--out", "o", "--text", "f",
                      "--student-template", "s", "--buckets", "8,16", "--seq-len", "8"])


@pytest.mark.parametrize("flag", ["--loss-chunk", "--attn-chunk", "--scan-chunk",
                                  "--mlp-chunk"])
def test_a_negative_chunk_is_refused(tmp_path, flag):
    with pytest.raises(SystemExit, match=f"REFUSED: {flag} -1"):
        distill.main(["train", "--artifact", "a", "--targets", "t", "--out",
                      str(tmp_path / "run"), flag, "-1"])


@pytest.mark.parametrize("n", ["0", "-1"])
def test_a_ckpt_every_below_one_is_refused(tmp_path, n):
    """--ckpt-every 0 once divided by zero after the model loaded."""
    with pytest.raises(SystemExit, match=f"REFUSED: --ckpt-every {n}"):
        distill.main(["train", "--artifact", "a", "--targets", "t", "--out",
                      str(tmp_path / "run"), "--ckpt-every", n])


@pytest.mark.parametrize("flag", ["--attn-chunk", "--scan-chunk", "--mlp-chunk"])
def test_parity_only_records_the_gate_under_each_chunk_flag(tmp_path, monkeypatch, flag):
    """`train --steps 0 --no-save`: the parity gate alone, run past the
    chunk and recorded in run.json; nothing else is written, a rerun into
    the same --out is refused, and kl-snapshots refuses the run."""
    import numpy as np

    from vqlab.fit import distill_train
    from vqlab.score import kl_snapshots
    from vqlab.selftest import synthetic_model as sm
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    teacher, base = _plain_llama_artifact(tmp_path)
    cache = sm.tiny_targets(teacher, np.zeros((2, 16), dtype=np.int32), tmp_path / "targets")
    run = tmp_path / "run"

    def load(path, lazy=False):
        m = sm.tiny_lm()
        m.load_weights(str(path / "model.safetensors"))
        return m, None
    monkeypatch.setattr("vqlab.family.model_loader.load_artifact", load)
    argv = ["train", "--artifact", str(base), "--targets", str(cache), "--out", str(run),
            "--train", "lora-attn", "--lora-rank", "2", "--device", "cpu",
            "--parity-tokens", "4", "--steps", "0", "--no-save", flag, "6"]
    assert distill.main(argv) == 0
    assert [p.name for p in run.iterdir()] == [distill_train.RUN_JSON]
    rec = json.loads((run / distill_train.RUN_JSON).read_text())
    # past the chunk; a LoRA-only student has no VQ module, so no fused gate
    assert rec["config"]["no_save"] is True and rec["parity"]["tokens"] == 7
    assert rec["parity"]["arm"] == vq_train.ARM_GRAPH
    assert rec["parity"]["max_rel_diff"] <= rec["parity"]["tol"]
    with pytest.raises(SystemExit, match="no params to resume"):
        distill.main(argv)
    with pytest.raises(SystemExit, match="--no-save run"):
        kl_snapshots.main(["--run", str(run), "--ref-per-pos", "d:r", "--cache", "c=x"])


def test_no_save_refuses_what_it_cannot_measure():
    train = ["train", "--artifact", "a", "--targets", "t", "--out", "o", "--no-save"]
    for extra, msg in ((["--stream", "disk"], "cannot run --no-save"),
                       (["--snapshot-every", "2"], "keeps none"),
                       (["--steps", "0", "--parity-tokens", "0"], "parity gate alone")):
        with pytest.raises(SystemExit, match=msg):
            distill.main([*train, *extra])


def test_train_refuses_a_prefix_past_the_targets_rows_before_loading(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    base, cache = _tiny_run_inputs(tmp_path)
    loaded = _machine(monkeypatch, 96, 96)
    with pytest.raises(SystemExit, match="--prefix 17 is longer"):
        distill.main(["train", "--artifact", str(base), "--targets", str(cache),
                      "--out", str(tmp_path / "run"), "--prefix", "17"])
    assert not loaded


def test_a_second_run_says_it_was_priced_from_its_sibling(tmp_path, monkeypatch, capsys):
    import numpy as np

    from vqlab.selftest import synthetic_model as sm
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    teacher, base = _plain_llama_artifact(tmp_path)
    cache = sm.tiny_targets(teacher, np.zeros((2, 16), dtype=np.int32), tmp_path / "targets")

    def load(path, lazy=False):           # the weights, without a tokenizer
        m = sm.tiny_lm()
        m.load_weights(str(path / "model.safetensors"))
        return m, None
    monkeypatch.setattr("vqlab.family.model_loader.load_artifact", load)

    def train(out):
        return distill.main(["train", "--artifact", str(base), "--targets", str(cache),
                             "--out", str(tmp_path / "runs" / out), "--train", "lora-attn",
                             "--steps", "1", "--lora-rank", "2", "--device", "cpu",
                             "--parity-tokens", "0"])
    assert train("a") == 0
    capsys.readouterr()
    assert train("b") == 0
    got = capsys.readouterr()
    said = got.out + got.err
    assert "memory: priced from sibling run" in said and str(tmp_path / "runs" / "a") in said
    # a run named by --price-from prices the dearest shape, the log naming it and its commit
    assert distill.main(["train", "--artifact", str(base), "--targets", str(cache),
                         "--out", str(tmp_path / "elsewhere" / "c"), "--train", "lora-attn",
                         "--steps", "1", "--lora-rank", "2", "--device", "cpu",
                         "--parity-tokens", "0", "--price-from", str(tmp_path / "runs" / "a")]) == 0
    got = capsys.readouterr()
    said = got.out + got.err
    assert (f"memory: priced from --price-from {tmp_path / 'runs' / 'a'} (commit " in said
            and "16 tokens x 1 rows" in said)
    # one that measured another step (here another batch: two rows a step) is
    # refused before anything loads
    with pytest.raises(SystemExit, match="step shape"):
        distill.main(["train", "--artifact", str(base), "--targets", str(cache),
                      "--out", str(tmp_path / "elsewhere" / "d"), "--train", "lora-attn",
                      "--steps", "1", "--lora-rank", "2", "--device", "cpu", "--batch-size", "2",
                      "--parity-tokens", "0", "--price-from", str(tmp_path / "runs" / "a")])


def test_training_refuses_a_staged_artifact_with_an_older_stage_runtime(staged_artifact,
                                                                         tmp_path):
    import shutil

    from vqlab.fit import distill_train
    stale = tmp_path / "stale"
    shutil.copytree(staged_artifact, stale, symlinks=True)
    (stale / "model.py").write_text((stale / "model.py").read_text() + "\n# older\n")
    cfg = distill_train.TrainConfig(groups=frozenset())
    with pytest.raises(DistillError, match="rebundle"):
        distill._init_stage_alphas(None, cfg, stale)


def _stamp_unvalidated(cache):
    import json
    meta = cache / "meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "unvalidated": True}))


def test_train_refuses_targets_an_unvalidated_scorer_wrote(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    base, cache = _tiny_run_inputs(tmp_path)
    _stamp_unvalidated(cache)
    loaded = _machine(monkeypatch, 0, 0)
    with pytest.raises(SystemExit, match="never a training target"):
        distill.main(["train", "--artifact", str(base), "--targets", str(cache),
                      "--out", str(tmp_path / "run")])
    assert not loaded


def test_the_flag_passes_unvalidated_targets_and_run_json_says_so(tmp_path, monkeypatch):
    from vqlab.fit import distill_train, targets
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    base, cache = _tiny_run_inputs(tmp_path)
    _stamp_unvalidated(cache)
    assert targets.unvalidated(cache)
    _machine(monkeypatch, 0, 0)
    with pytest.raises(SystemExit, match=r"REFUSED: .*larger machine"):   # past the refusal
        distill.main(["train", "--artifact", str(base), "--targets", str(cache),
                      "--out", str(tmp_path / "run"), "--allow-unvalidated-targets"])
    cfg = distill._train_config(distill.parser().parse_args(
        ["train", "--artifact", str(base), "--targets", str(cache), "--out", "o"]))
    rec = distill_train.run_record(base, cache, [], cfg, {})
    assert rec["unvalidated_targets"] is True
