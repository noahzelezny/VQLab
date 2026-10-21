"""fit/distill.py: the CLI surface only (parsers, routing, dry run, the
DistillError -> exit mapping); the run is test_distill_train.py, the text
test_selfgen.py, the cache test_targets.py."""
import json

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
    assert a.stream is None
    train = ["train", "--artifact", "a", "--targets", "t", "--out", "o"]
    assert p.parse_args([*train, "--stream"]).stream == "resident"
    assert p.parse_args([*train, "--stream", "disk"]).stream == "disk"
    a = p.parse_args(["targets", "--teacher", "t", "--out", "o"])
    assert (a.seeds, a.top_k, a.seed, a.tokens) == ("builtin", 1024, 1234, None)
    a = p.parse_args(["generate", "--model", "m", "--prompts", "p", "--out", "o"])
    assert (a.batch_size, a.max_tokens, a.seed) == (32, 1024, 1234)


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
