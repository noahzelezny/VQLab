"""fit/kmeans.py's e-means (emeans_weighted): near Lloyd's error in fewer
passes, dead clusters revived, deterministic under a seed. CPU-sized; marked
`gpu` because assignment runs through MLX (assign_mx), as in the fitter."""
from __future__ import annotations

import numpy as np
import pytest

from vqlab.fit import kmeans as km

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.gpu

K, D = 8, 4


def _mixture(seed: int = 1234, n: int = 8000):
    """n points around K well-separated known centres, plus the centres."""
    rng = np.random.default_rng(seed)
    centres = (rng.standard_normal((K, D)) * 6).astype(np.float32)
    X = centres[rng.integers(K, size=n)] + 0.3 * rng.standard_normal((n, D))
    return X.astype(np.float32), centres


def _mse(X, C):
    C = np.array(C)
    return float(((X - C[np.array(km.assign_mx(mx.array(X), mx.array(C)))]) ** 2).sum(1).mean())


def _seeds(X, seed=1234):
    rng = np.random.default_rng(seed)
    return mx.array(km.kmeanspp_init_pooled(X, K, rng)), rng


def test_emeans_is_near_lloyd_in_a_tenth_of_the_passes():
    X, _ = _mixture()
    w = np.ones(X.shape[0], np.float32)
    C0, rng = _seeds(X)
    lloyd = _mse(X, km.lloyd_weighted(X, C0, w, 20, K, rng))
    C0, rng = _seeds(X)
    em = _mse(X, km.emeans_weighted(X, C0, w, 2, K, rng, batch=1024))
    assert em <= 1.5 * lloyd


def test_a_far_away_dead_centroid_is_revived():
    X, centres = _mixture()
    C0 = centres.copy()
    C0[0] = centres[1] + 1e-3        # two seeds on one blob, none on blob 0 ...
    C0[2] = 1e4                      # ... and one far from every point
    rng = np.random.default_rng(1234)
    C = np.array(km.emeans_weighted(X, mx.array(C0), np.ones(X.shape[0], np.float32),
                                    3, K, rng, batch=512))
    assert np.abs(C).max() < 100                     # nothing left at 1e4
    owned = np.bincount(np.array(km.assign_mx(mx.array(X), mx.array(C))), minlength=K)
    assert (owned > 0).all()


def test_revive_splits_the_heaviest_into_the_dead():
    cnt = np.array([0.7, 0.3, 0.0])
    sums = np.array([[0.7, 0.0], [0.3, 0.3], [0.0, 0.0]])
    xb = np.array([[1.0, 0.0], [1.1, 0.0], [1.0, 1.0]], np.float32)
    a = np.array([0, 0, 1])
    assert km._revive(cnt, sums, xb, a, np.random.default_rng(1234)) == 1
    assert cnt[0] == cnt[2] == pytest.approx(0.35)
    assert sums[2, 0] / cnt[2] in (pytest.approx(1.0), pytest.approx(1.1))


def test_the_same_seed_gives_the_same_codebook():
    X, _ = _mixture()
    w = np.ones(X.shape[0], np.float32)
    runs = []
    for _ in range(2):
        C0, rng = _seeds(X)
        runs.append(np.array(km.emeans_weighted(X, C0, w, 2, K, rng, batch=1024)))
    np.testing.assert_array_equal(runs[0], runs[1])


def test_the_step_schedule_falls_from_peak_to_a_tenth():
    assert km.cosine_step(0, 100, 0.5) == pytest.approx(0.5)
    assert km.cosine_step(99, 100, 0.5) == pytest.approx(0.05)
    assert km.emeans_batch(100, 4096) == 100
