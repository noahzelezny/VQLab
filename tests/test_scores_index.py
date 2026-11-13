"""records/scores.py: kl-ladder's measured cells, one line each, naming the
artifact and the instrument; the newest per (bytes, runtime, cache) wins."""
import json

from vqlab import config
from vqlab.records import scores


def test_a_v1_stamped_line_joins_its_artifacts_current_fingerprint(lab_dirs):
    """A cell scored before the v2 fingerprint and its rescore after are one
    measurement of one registered artifact, not two rows."""
    reg = config.registry_dir() / "artifacts.jsonl"
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(json.dumps({"fingerprint": "v2-new", "fingerprint_v1": "old"}) + "\n")
    cache = {"dir": str(lab_dirs.root / "c")}
    scores.append(_m("/a", fp="old"), "prose", cache, {"mean_kl_millinats": 5.0})
    assert [r["fingerprint"] for r in scores.latest()] == ["v2-new"]
    scores.append(_m("/a", fp="v2-new"), "prose", cache, {"mean_kl_millinats": 4.0})
    assert [(r["fingerprint"], r["kl_mnats"]) for r in scores.latest()] == [("v2-new", 4.0)]


def test_a_registry_without_v1_stamps_keeps_v1_lines_apart_and_says_so(lab_dirs, caplog):
    reg = config.registry_dir() / "artifacts.jsonl"
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(json.dumps({"fingerprint": "v2-new"}) + "\n")
    cache = {"dir": str(lab_dirs.root / "c")}
    scores.append(_m("/a", fp="old"), "prose", cache, {"mean_kl_millinats": 5.0})
    with caplog.at_level("WARNING"):
        assert [r["fingerprint"] for r in scores.latest()] == ["old"]
    assert "vqlab registry scan" in caplog.text


def _m(path, fp="f1", md5="r1"):
    return {"path": path, "fingerprint": fp, "runtime": {"model_py_md5": md5}, "build_record": "b"}


def test_append_and_latest(lab_dirs):
    tmp_path = lab_dirs.root
    cache = {"dir": str(tmp_path / "c-prose"), "tokens": 12287, "chunk": 512}
    scores.append(_m("/a"), "prose", cache, {"mean_kl_millinats": 50.0, "kl_sem_millinats": 1.0,
                                              "ppl": 2.0, "top1_agreement": 0.9})
    scores.append(_m("/a"), "prose", cache, {"mean_kl_millinats": 49.0})          # a rescore
    scores.append(_m("/a", md5="r2"), "prose", cache, {"mean_kl_millinats": 48.0})  # new runtime
    scores.path().open("a").write("not json\n")
    rows = sorted(scores.latest(), key=lambda r: r["runtime"])
    assert [(r["runtime"], r["kl_mnats"]) for r in rows] == [("r1", 49.0), ("r2", 48.0)]
    r = rows[0]
    assert r["corpus"] == "prose" and r["fingerprint"] == "f1" and r["chunk"] == 512


def test_a_pin_is_recorded_as_its_source(lab_dirs):
    tmp_path = lab_dirs.root
    m = dict(_m(str(tmp_path / "pin")), pin={"source": str(tmp_path / "art")})
    scores.append(m, "code", {"dir": str(tmp_path / "c")}, {"mean_kl_millinats": 1.0})
    assert scores.read()[0]["artifact"] == str(tmp_path / "art")


def test_no_index_is_empty(lab_dirs):
    assert scores.latest() == []


def test_unidentified_bytes_are_not_a_score(lab_dirs):
    tmp_path = lab_dirs.root
    cache = {"dir": str(tmp_path / "c")}
    for fp in (None, "", "unreadable: no index", "f1"):
        scores.append(_m("/a", fp=fp), "prose", cache, {"mean_kl_millinats": 1.0})
    assert [r["fingerprint"] for r in scores.latest()] == ["f1"]


def test_kl_ladder_indexes_resumed_cells_once_and_skips_changed_rungs(lab_dirs):
    from vqlab.score import kl_ladder
    tmp_path = lab_dirs.root
    meta = {"prose": {"dir": str(tmp_path / "c-prose")}, "code": {"dir": str(tmp_path / "c-code")}}
    table = {"a": {"prose": {"mean_kl_millinats": 5.0}, "code": {"mean_kl_millinats": 6.0}},
             "b": {"prose": {"mean_kl_millinats": 7.0}}}
    before = {"a": _m("/a", fp="fa"), "b": _m("/b", fp="fb")}
    kl_ladder.index_cells(table, before, ["b"], meta)
    kl_ladder.index_cells(table, before, ["b"], meta)          # a resumed rerun: nothing new
    rows = scores.read()
    assert sorted((r["fingerprint"], r["corpus"]) for r in rows) == [("fa", "code"), ("fa", "prose")]


def test_kl_ladder_index_failure_only_warns(lab_dirs, monkeypatch, capsys):
    from vqlab.score import kl_ladder

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(scores, "append", boom)
    kl_ladder.index_cells({"a": {"prose": {}}}, {"a": _m("/a")}, [], {"prose": {"dir": "c"}})
    assert "disk full" in capsys.readouterr().out


def test_kl_ladder_never_indexes_an_unvalidated_cell(lab_dirs, capsys):
    """An --allow-unvalidated cell stays out of the index, so it can neither
    show as measured nor replace a validated line in latest()."""
    from vqlab.score import kl_ladder
    tmp_path = lab_dirs.root
    meta = {"prose": {"dir": str(tmp_path / "c-prose")}}
    before = {"a": _m("/a", fp="fa")}
    kl_ladder.index_cells({"a": {"prose": {"mean_kl_millinats": 5.0}}}, before, [], meta)
    kl_ladder.index_cells({"a": {"prose": {"mean_kl_millinats": 1.0, "unvalidated": True}}},
                          before, [], meta)
    assert [r["kl_mnats"] for r in scores.latest()] == [5.0]
    assert "UNVALIDATED" in capsys.readouterr().out
