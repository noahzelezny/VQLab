"""card-tables renders exactly what the scorer's JSON says."""
import json

from vqlab.ship import card_tables as CT


def test_render(tmp_path, capsys):
    t = {c: {"mean_kl_millinats": v} for c, v in zip(("prose", "code", "lit"), (30.0, 9.0, 3.0))}
    t2 = {c: {"mean_kl_millinats": v} for c, v in zip(("prose", "code", "lit"), (60.0, 18.0, 6.0))}
    j = tmp_path / "k.json"
    j.write_text(json.dumps({"table": {"a": t, "b": t2}, "rungs": {"a": "/nope", "b": "/nope"},
                             "reference": "b", "paired": {"a": {c: {"delta": -1.0, "t": -3.0}
                                                                for c in ("prose", "code", "lit")}}}))
    CT.main(["--kl", str(j), "--this", "a", "--label", "a=Rel"])
    out = capsys.readouterr().out
    assert "| **Rel** | **?** | **30.0** | **9.0** | **3.0** | **14.0** |" in out
    assert "| b | ? | 60.0 | 18.0 | 6.0 | 28.0 |" in out
    assert out.index("| b |") < out.index("**Rel**")          # worst first
    assert "-1.0 (t -3.0)" in out


def test_unvalidated_rows_are_marked_and_refused_or_missing_pairs_named(tmp_path, capsys):
    """Standalone card-tables marks [U] rows under kl-ladder's header and
    prints a refused or missing pair as such, never a KeyError."""
    from vqlab.score import kl_ladder
    cs = ("prose", "code", "lit")
    t = {c: {"mean_kl_millinats": 30.0, "unvalidated": True} for c in cs}
    t2 = {c: {"mean_kl_millinats": 60.0} for c in cs}
    j = tmp_path / "k.json"
    j.write_text(json.dumps({"table": {"a": t, "b": t2}, "rungs": {"a": "/nope", "b": "/nope"},
                             "reference": "b",
                             "paired": {"a": {"prose": {"refused": "mix"}, "code": None,
                                              "lit": {"delta": 1.0, "t": 0.5}}}}))
    CT.main(["--kl", str(j)])
    out = capsys.readouterr().out
    assert out.startswith(f"{kl_ladder.UNVALIDATED_HEADER}: a")
    assert "| a [U] |" in out and "| b |" in out
    assert "refused ([U] mix) | unpaired | +1.0 (t +0.5)" in out
