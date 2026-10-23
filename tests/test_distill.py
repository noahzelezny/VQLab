"""fit/distill.py: the CLI surface only (parsers, routing, dry run, the
DistillError -> exit mapping); the run is test_distill_train.py, the text
test_selfgen.py, the cache test_targets.py."""
import json
from typing import ClassVar

import pytest

from vqlab.commands import resolve, selftest_route
from vqlab.fit import distill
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
    out = tmp_path / "a.jsonl"
    selfgen.answer_record_path(out).write_text("{}")
    a = argparse.Namespace(model="m", batch_size=8, max_tokens=100, force_memory=False,
                           device="cpu")
    todo = [{"id": "x", "messages": [{}] * 3}, {"id": "y", "messages": [{}]}]
    with pytest.raises(memory.MemoryPressure):
        distill._generate_here(a, todo, out, selfgen.Sampling(100, 0.7, 1234))
    # two live sequences (fewer prompts than --batch-size), each 3 + 100 tokens
    assert asked["need"] == selfgen.memory_estimate(1000, Art.config, 2, 3, 100)
    a.force_memory = True                     # forced: no guard, and the record says so
    with pytest.raises(AssertionError, match="past the memory guard"):
        distill._generate_here(a, todo, out, selfgen.Sampling(100, 0.7, 1234))
    run = json.loads(selfgen.answer_record_path(out).read_text())["runs"][-1]
    assert run["memory"]["forced"] is True and run["longest_prompt"] == 3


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


def test_force_memory_skips_the_guard_and_is_recorded(monkeypatch):
    _machine(monkeypatch, 0, 0)
    assert distill._memory_guard(10 * 2**30, "x", True) == {"estimate_gib": 10.0,
                                                             "forced": True}


def test_targets_estimate_is_weights_plus_one_batchs_logits():
    from vqlab.fit import targets
    assert targets.memory_estimate(100, 1, 1024, 10) == 100 + 1024 * 10 * 2 + 512 * 10 * 4 * 2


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
