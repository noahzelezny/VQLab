"""The fitter recipe vocabulary: what every fitter that files to the fit store
records about HOW a fit was made, and how geo-build --pool compares two.

One vocabulary for every fitter (geo-build, fit-moe, fit-dense,
fit-additive): a pooled fit is reused only when its recipe matches the
build's on every RECIPE_KEY, so two fitters spelling one setting two ways
would never match. Records written before the shared vocabulary are mapped
onto it when read (`fitter_of`).
"""
from __future__ import annotations

# Fitter settings that change WHAT a fit is. A pooled fit must match the
# build on every one; seed and rng only pick a stochastic twin.
# A fitter samples either groups (geo-build, fit-additive; fit-dense: "all")
# or subvector rows (fit-moe); the other key is None.
RECIPE_KEYS = ("init", "lloyd_iters", "sample_groups", "sample_rows", "group",
               "alternation", "alternation_rounds", "scales", "tail_weight_pow",
               "tail_weight_from", "kmeans", "kmeans_epochs", "kmeans_batch")

# What a record written before the centroid update was recorded ran: every
# fitter used Lloyd, and the e-means knobs did not exist.
_PRE_KMEANS = {"kmeans": "lloyd", "kmeans_epochs": None, "kmeans_batch": None}


def fitter_recipe(*, init: str, lloyd_iters: int | None, group: int, alternation_rounds: int,
                  scales: str, seed: int, rng: str, sample_groups: int | str | None = None,
                  sample_rows: int | None = None, tail_weight_pow: float = 0.0,
                  tail_weight_from: int = 0, kmeans: str = "lloyd",
                  kmeans_epochs: int | None = None,
                  kmeans_batch: int | str | None = None) -> dict:
    """A fit's `fitter` record: RECIPE_KEYS plus the seed and rng that pick a
    twin. seed < 0 is recorded as "unseeded". `kmeans` names the centroid
    update (kmeans.KMeansMethod); an e-means fit also records its epochs and
    batch ("auto" = kmeans.emeans_batch), which change what the fit is."""
    return {"init": init, "lloyd_iters": lloyd_iters, "sample_groups": sample_groups,
            "sample_rows": sample_rows, "group": group, "alternation": alternation_rounds > 0,
            "alternation_rounds": alternation_rounds, "scales": scales,
            "tail_weight_pow": tail_weight_pow, "tail_weight_from": tail_weight_from,
            "kmeans": kmeans, "kmeans_epochs": kmeans_epochs, "kmeans_batch": kmeans_batch,
            "seed": seed if seed >= 0 else "unseeded", "rng": rng}


def fit_dense_init(init_cap: int) -> str:
    """fit-dense's init: k-means++ over an `init_cap`-row subsample."""
    return f"kmeans++ (cap {init_cap})"


_SCALES = {"max-abs per group": "max-abs"}


def fitter_of(fit_recipe) -> dict:
    """A recorded fit's fitter settings in fitter_recipe's vocabulary. Records
    from before 2026-11-12 are mapped: fit-dense's ("kmeans++" + init_cap, no
    sample, rounds or tail fields, no group: that one stays unknown) and
    fit-moe's (no rounds; its scales spelled "max-abs per group"). A key a
    record never had reads as None, as fitter_recipe records an unused one;
    a record with no `kmeans` predates it and was a Lloyd fit (_PRE_KMEANS)."""
    rec = fit_recipe or {}
    f = dict(rec.get("fitter") or {})
    if f:
        f = {**_PRE_KMEANS, **f}
    if "alternation_rounds" in f:
        return f
    tool = rec.get("tool")
    if tool == "fit-dense" and "init_cap" in f:
        f.update(init=fit_dense_init(f.pop("init_cap")), sample_groups="all",
                 tail_weight_pow=0.0, tail_weight_from=0)
    elif tool != "fit-moe":
        return f
    f["alternation_rounds"] = 0
    f["scales"] = _SCALES.get(f.get("scales"), f.get("scales"))
    return f


def recipe_diff(fit_recipe, method: dict) -> list[str]:
    """RECIPE_KEYS on which a recorded fit differs from `method`; every key
    when the fit records no fitter."""
    f = fitter_of(fit_recipe)
    return [k for k in RECIPE_KEYS if not f or f.get(k) != method.get(k)]


def recipe_matches(fit_recipe, method: dict) -> bool:
    return not recipe_diff(fit_recipe, method)
