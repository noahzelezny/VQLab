"""agents/onboard.py: which instrument builds a new teacher's caches, and
an unvalidated streamed scorer's block re-checking itself."""
import json

import pytest

from vqlab import family
from vqlab.agents import onboard


def _ctx(arch: dict) -> dict:
    return {"profile": {"arch": arch}}


def test_the_scorer_is_matched_on_model_type_or_text_model_type(monkeypatch):
    # glm5_next passed rule 5; mark it unvalidated here to test the text_model_type match
    monkeypatch.setitem(family.CORE_SCORER_VALIDATED, "glm5_next", False)
    assert onboard.unvalidated_scorer(_ctx({"model_type": "deepseek_v4"})) == "deepseek_v4"
    assert onboard.unvalidated_scorer(
        _ctx({"model_type": "glm5v", "text_model_type": "glm5_next"})) == "glm5_next"
    assert onboard.unvalidated_scorer(_ctx({"model_type": "qwen3_5_moe"})) is None
    assert onboard.streamed_scorer(_ctx({"model_type": "qwen3_5_moe"}))
    assert not onboard.streamed_scorer(_ctx({"model_type": "llama"}))


@pytest.fixture
def driven(tmp_path, monkeypatch):
    """onboard's driver with its tools faked: a deepseek_v4 teacher whose
    profile and loader steps pass; `fits` decides fits_resident."""
    state = {"fits": True}

    def profile(ctx):
        ctx["family"] = "deepseek_v4"
        ctx["profile"] = {"arch": {"model_type": "deepseek_v4", "vq_layers": [0, 1, 2, 3]},
                          "geometries": {}}
        return "done", {"family": "deepseek_v4"}
    monkeypatch.setattr(onboard, "step_profile", profile)
    monkeypatch.setattr(onboard, "step_loader", lambda ctx: ("done", {}))
    monkeypatch.setattr(onboard, "fits_resident", lambda ctx: (state["fits"], ["preflight"]))
    monkeypatch.setattr(onboard, "scratch", lambda slug: tmp_path / "scratch")
    monkeypatch.setattr(onboard._config, "families_dir", lambda: tmp_path / "fams")
    monkeypatch.setattr("vqlab.family.registry.teacher_caches", list)
    (tmp_path / "T").mkdir()

    def run():
        onboard.main(["--teacher", str(tmp_path / "T")])
        (f,) = (tmp_path / "fams").rglob("onboard.json")
        return json.loads(f.read_text())["steps"]
    return state, run


def test_an_unvalidated_scorer_that_fits_builds_a_determinism_only_kl_cache(driven):
    _, run = driven
    cache_a = run()["cache_a"]
    assert cache_a["result"]["instrument"] == "kl cache"
    assert cache_a["result"]["gate_cache"] is False
    assert "unvalidated" in cache_a["result"]["why"]


def test_a_blocked_unvalidated_cache_rechecks_itself(driven, monkeypatch):
    state, run = driven
    state["fits"] = False
    steps = run()
    assert steps["cache_a"]["status"] == "blocked" and steps["cache_a"]["result"]["recheck"]
    assert "validate-scorer" in steps["cache_a"]["result"]["why"]
    monkeypatch.setattr(onboard, "unvalidated_scorer", lambda ctx: None)
    monkeypatch.setattr(onboard, "streamed_scorer", lambda ctx: True)   # now validated
    steps = run()
    assert steps["cache_a"]["status"] != "blocked"
    assert steps["cache_a"]["result"]["instrument"] == "stream-score"
