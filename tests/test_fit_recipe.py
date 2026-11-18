"""fit/recipe.py: one recipe vocabulary for every fitter that files to the
store, old records mapped onto it, and geo-build --pool matching on it."""
import pytest

from vqlab.fit import geo_build
from vqlab.fit.recipe import fitter_recipe, recipe_diff, recipe_matches

MOE = "model.language_model.layers.3.mlp.switch_mlp.gate_proj"


def _fit_moe(**over):
    """fit-moe's recipe at its defaults, as it records it now."""
    kw = {"init": "kmeans++", "lloyd_iters": 20, "sample_rows": 2_000_000,
          "group": 64, "alternation_rounds": 0, "scales": "max-abs", "seed": 1234,
          "rng": "mx.random"}
    return {"tool": "fit-moe", "fitter": fitter_recipe(**{**kw, **over})}


def test_a_legacy_fit_moe_record_reads_as_todays_fit_moe_recipe():
    legacy = {"tool": "fit-moe", "fitter": {
        "init": "kmeans++", "lloyd_iters": 20, "sample_rows": 2_000_000,
        "scales": "max-abs per group", "alternation": False, "group": 64,
        "tail_weight_pow": 0.0, "tail_weight_from": 0, "seed": 1234, "rng": "mx.random"}}
    assert recipe_matches(legacy, _fit_moe()["fitter"])


def test_a_legacy_fit_dense_record_differs_only_on_the_group_it_never_recorded():
    legacy = {"tool": "fit-dense", "fitter": {"init": "kmeans++", "init_cap": 200000,
                                              "lloyd_iters": 10, "alternation": False,
                                              "scales": "max-abs per group", "seed": 1234}}
    today = fitter_recipe(init="kmeans++ (cap 200000)", lloyd_iters=10, sample_groups="all",
                          group=64, alternation_rounds=0, scales="max-abs", seed=1234,
                          rng="mx.random, process-global")
    assert recipe_diff(legacy, today) == ["group"]


def test_seed_and_rng_only_pick_a_twin():
    assert recipe_matches(_fit_moe(seed=7, rng="other"), _fit_moe()["fitter"])
    assert recipe_diff(_fit_moe(lloyd_iters=10), _fit_moe()["fitter"]) == ["lloyd_iters"]


def _store(monkeypatch, tmp_path, recipes):
    """A fake store holding one d4-K32 fit of MOE per recipe."""
    tgt = tmp_path / "fit.safetensors"
    tgt.write_bytes(b"")
    recs = {f"id{i}": {"fit_id": f"id{i}", "module": MOE, "teacher": "t", "family": "qwen3_5",
                       "d": 4, "K": 32, "recipe": r, "filed": f"2026-01-0{i + 1}",
                       "location": str(tgt)}
            for i, r in enumerate(recipes)}
    monkeypatch.setattr(geo_build.fitstore, "roots", lambda: [tmp_path])
    monkeypatch.setattr(geo_build.fitstore, "read_index", lambda root: recs)


GEO = {MOE: {"dim": 4, "k": 32}}


def test_a_fit_moe_store_fit_pools_into_a_build_of_its_recipe(monkeypatch, tmp_path):
    legacy = {"tool": "fit-moe", "fitter": {
        "init": "kmeans++", "lloyd_iters": 20, "sample_rows": 2_000_000,
        "scales": "max-abs per group", "alternation": False, "group": 64,
        "tail_weight_pow": 0.0, "tail_weight_from": 0, "seed": 1234, "rng": "mx.random"}}
    _store(monkeypatch, tmp_path, [legacy])
    geo_build._pool_dir(GEO, "qwen3_5", "t", str(tmp_path / "parts"),
                        method=_fit_moe()["fitter"])
    assert (tmp_path / "parts" / "_pool" / geo_build.part_name(MOE, 4, 32)).is_symlink()


def test_a_genuinely_different_recipe_is_refit_loudly(monkeypatch, tmp_path):
    """By default it is refit and reported with the differing keys; strict
    refuses; allow_other pools it."""
    _store(monkeypatch, tmp_path, [_fit_moe()])
    build = _fit_moe(alternation_rounds=12, scales="least-squares (F80/F81)")["fitter"]
    name = geo_build.part_name(MOE, 4, 32)
    _, refit = geo_build._pool_dir(GEO, "qwen3_5", "t", str(tmp_path / "parts"),
                                      method=build)
    assert refit == {MOE: {"id0": ["alternation", "alternation_rounds", "scales"]}}
    assert not (tmp_path / "parts" / "_pool" / name).exists()
    with pytest.raises(SystemExit, match="alternation"):
        geo_build._pool_dir(GEO, "qwen3_5", "t", str(tmp_path / "p2"), method=build,
                            strict=True)
    _, refit = geo_build._pool_dir(GEO, "qwen3_5", "t", str(tmp_path / "p3"), method=build,
                                   allow_other=True)
    assert not refit and (tmp_path / "p3" / "_pool" / name).is_symlink()


def test_geo_builds_own_recipe_differs_from_fit_moes():
    """Stated precisely: geo-build (default or --plain-lloyd) never pools a
    fit-moe fit by default; they differ on init and sampling."""
    plain = fitter_recipe(init="kmeans++ (pool 2^18)", lloyd_iters=20, sample_groups=1 << 17,
                          group=64, alternation_rounds=0, scales="max-abs", seed=1234, rng="r")
    assert {"init", "sample_groups", "sample_rows"} <= set(
        recipe_diff(_fit_moe(), plain))


def _geo_args(**over):
    """geo-build's parsed flags that _method reads, at their defaults."""
    import argparse
    kw = {"plain_lloyd": True, "tail_weight_pow": 0.0, "tail_weight_from": 0, "seed": 1234,
          "kmeans": "lloyd", "kmeans_epochs": 2, "kmeans_batch": None,
          "kmeans_all_groups": False}
    return argparse.Namespace(**{**kw, **over})


def test_the_recipe_records_the_centroid_update():
    lloyd, em = geo_build._method(_geo_args()), geo_build._method(_geo_args(kmeans="emeans"))
    assert lloyd["kmeans"] == "lloyd" and lloyd["kmeans_epochs"] is None
    assert em["kmeans"] == "emeans" and em["kmeans_epochs"] == 2
    assert em["kmeans_batch"] == "auto" and em["lloyd_iters"] is None
    assert {"kmeans", "kmeans_epochs", "kmeans_batch", "lloyd_iters"} <= set(
        recipe_diff({"fitter": lloyd}, em))
    assert geo_build._method(_geo_args(kmeans_all_groups=True))["sample_groups"] == "all"


def test_a_record_from_before_the_kmeans_key_reads_as_lloyd():
    today = geo_build._method(_geo_args())
    legacy = {k: v for k, v in today.items()
              if k not in ("kmeans", "kmeans_epochs", "kmeans_batch")}
    assert recipe_matches({"tool": "geo-build", "fitter": legacy}, today)
    assert not recipe_matches({"tool": "geo-build", "fitter": legacy},
                              geo_build._method(_geo_args(kmeans="emeans")))


def test_the_pool_never_mixes_lloyd_and_emeans_fits(monkeypatch, tmp_path):
    """A Lloyd fit in the store is refit (strict: refused) for an e-means
    build, and an e-means fit is refit for a Lloyd build."""
    lloyd, em = geo_build._method(_geo_args()), geo_build._method(_geo_args(kmeans="emeans"))
    name = geo_build.part_name(MOE, 4, 32)
    for stored, build, sub in ((lloyd, em, "a"), (em, lloyd, "b")):
        _store(monkeypatch, tmp_path, [{"tool": "geo-build", "fitter": stored}])
        _, refit = geo_build._pool_dir(GEO, "qwen3_5", "t", str(tmp_path / sub), method=build)
        assert "kmeans" in refit[MOE]["id0"]
        assert not (tmp_path / sub / "_pool" / name).exists()
        with pytest.raises(SystemExit, match="kmeans"):
            geo_build._pool_dir(GEO, "qwen3_5", "t", str(tmp_path / f"{sub}s"), method=build,
                                strict=True)
