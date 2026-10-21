"""fit/distill.py: the CLI surface, targets-cache resume rules and the
export refusals (the training round trip is test_distill_train.py)."""
import json

import pytest

from vqlab.commands import resolve, selftest_route
from vqlab.fit import distill


def test_namespaced_and_routed():
    assert resolve(["fit", "distill", "train"]) == ("distill", ["train"])
    assert selftest_route("distill", ["selftest"]) == "vqlab.selftest.distill_checks"


def test_parser_defaults():
    a = distill.parser().parse_args(["train", "--artifact", "a", "--targets", "t", "--out", "o"])
    assert (a.train, a.seed, a.temp, a.parity_tokens) == ("codebooks,scales", 1234, 2.0, 16)
    a = distill.parser().parse_args(["targets", "--teacher", "t", "--out", "o"])
    assert (a.seeds, a.top_k, a.seed) == ("builtin", 1024, 1234)


def test_targets_dry_run_loads_nothing(capsys):
    assert distill.main(["targets", "--teacher", "/nowhere", "--out", "/nowhere/c",
                         "--dry-run"]) == 0
    assert "DRY RUN" in capsys.readouterr().out


def test_distinct_ngrams():
    assert distill.distinct_ngrams([1, 2, 1, 2, 1, 2], 2) == pytest.approx(2 / 5)
    assert distill.distinct_ngrams([1, 2, 3, 4], 3) == 1.0


def test_split_done(tmp_path):
    d = tmp_path / "c"
    assert distill._split_done(d, 4, 16, 8, 1234) is False
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"source": "teacher_selfgen", "num_samples": 4,
                                             "seq_len": 16, "top_k": 8, "gen_seed": 1234}))
    assert distill._split_done(d, 4, 16, 8, 1234) is True
    with pytest.raises(SystemExit, match="different"):
        distill._split_done(d, 4, 16, 8, 99)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "junk").write_text("")
    with pytest.raises(SystemExit, match="no cache meta"):
        distill._split_done(tmp_path / "x", 4, 16, 8, 1234)


def test_export_refuses_an_unfinished_run(tmp_path):
    (tmp_path / distill.RUN_JSON).write_text("{}")
    (tmp_path / "state.json").write_text(json.dumps({"step": 3, "done": False}))
    with pytest.raises(SystemExit, match="not finished"):
        distill.main(["export", "--run", str(tmp_path), "--out", str(tmp_path / "o")])
