"""Population fit (learning/fit_population.py): ridge per body, Ledoit-Wolf covariance, residual noise.

Synthetic linear-Gaussian bodies: W_b ~ N(m, C), y = W_b phi(x) + e, e ~ N(0, s^2 I). Made-up numbers.
"""

import numpy as np
import pytest

from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.model import N_COMPONENTS
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.learning.fit_population import BodyRows, fit_population, ledoit_wolf, ridge_fit

BASIS = FlexionBasis()
SIZE = N_COMPONENTS * BASIS.size
NOISE_SD = 1e-3


def truth(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """m (SIZE,), C (SIZE, SIZE): rotation coefficients ~10 mrad, translation ~3 mm, correlated."""
    rng = np.random.default_rng(seed)
    scale = np.repeat([0.01, 0.01, 0.01, 0.003, 0.003, 0.003], BASIS.size)
    A = rng.normal(size=(SIZE, 8)) / np.sqrt(8)
    C = (A @ A.T + 0.2 * np.eye(SIZE)) * np.outer(scale, scale)
    return rng.normal(scale=scale), C


def bodies(n: int, m: np.ndarray, C: np.ndarray, seed: int = 1) -> list[BodyRows]:
    rng = np.random.default_rng(seed)
    out = []
    for b in range(n):
        x = rng.uniform(0.0, 120.0, 150)
        phi = BASIS(x)
        y = {}
        for seg in SEGMENTS:
            W = rng.multivariate_normal(m, C).reshape(N_COMPONENTS, -1)
            y[seg] = phi @ W.T + rng.normal(scale=NOISE_SD, size=(len(x), N_COMPONENTS))
        out.append(BodyRows(f'body_{b}', x, y))
    return out


def test_recovers_mean_covariance_and_noise():
    m, C = truth()
    model, info = fit_population(bodies(400, m, C), BASIS, ridge=1e-8)
    sd = np.sqrt(np.diag(C))
    for seg in SEGMENTS:
        assert np.abs(model.mean[seg] - m).max() < 4 * sd.max() / np.sqrt(400)
        assert np.linalg.norm(model.cov[seg] - C) / np.linalg.norm(C) < 0.2
        np.testing.assert_allclose(np.sqrt(np.diag(model.cov[seg])), sd, rtol=0.25)
        np.testing.assert_allclose(model.noise[seg], NOISE_SD**2 * np.eye(N_COMPONENTS), atol=0.05 * NOISE_SD**2)
        assert 0.0 <= info['shrinkage'][seg] < 0.2
    assert info['n_bodies'] == 400 and info['n_coefficients'] == SIZE
    assert 0.0 <= info['flexion_range_deg'][0] < 1.0 and 119.0 < info['flexion_range_deg'][1] <= 120.0


def test_few_bodies_shrink_more_and_stay_full_rank():
    m, C = truth()
    few, _ = fit_population(bodies(6, m, C), BASIS)
    many, _ = fit_population(bodies(400, m, C), BASIS)
    for seg in SEGMENTS:
        # 6 bodies give a sample covariance of rank 5 in 42 dimensions: shrinkage makes it invertible
        assert np.linalg.eigvalsh(few.cov[seg]).min() > 0
    _, s_few = ledoit_wolf(np.stack([b.y['FEMUR'][:1].ravel() for b in bodies(6, m, C)]))
    _, s_many = ledoit_wolf(np.stack([b.y['FEMUR'][:1].ravel() for b in bodies(400, m, C)]))
    assert s_few > s_many


def test_ledoit_wolf_matches_the_published_formula():
    """sklearn.covariance.ledoit_wolf on standardized columns (transcribed here, sklearn is not installed)."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 8)) @ rng.normal(size=(8, 8)) * np.r_[[1e-2] * 4, [1e-3] * 4]
    cov, shrinkage = ledoit_wolf(X)
    Xc = X - X.mean(axis=0)
    std = np.sqrt((Xc**2).mean(axis=0))
    Z = Xc / std
    n, d = Z.shape
    emp = Z.T @ Z / n
    mu = np.trace(emp) / d
    beta_ = np.sum((Z**2).T @ Z**2)
    delta_ = np.sum((Z.T @ Z) ** 2) / n**2
    beta = (beta_ / n - delta_) / (d * n)
    delta = (delta_ - 2.0 * mu * np.trace(emp) + d * mu**2) / d
    expected = min(beta, delta) / delta
    assert shrinkage == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(cov, ((1 - expected) * emp + expected * mu * np.eye(d)) * np.outer(std, std))
    np.testing.assert_allclose(np.diag(cov), std**2)  # the target keeps every variance


def test_ledoit_wolf_constant_columns_get_zero_variance():
    rng = np.random.default_rng(3)
    X = np.c_[rng.normal(size=(10, 3)), np.full(10, 0.5)]
    cov, _ = ledoit_wolf(X)
    assert (cov[3] == 0).all() and (cov[:, 3] == 0).all() and (np.diag(cov)[:3] > 0).all()
    assert ledoit_wolf(np.ones((5, 2))) == (pytest.approx(np.zeros((2, 2))), 0.0)


def test_ridge_fit_is_exact_on_noiseless_rows():
    x = np.linspace(0.0, 120.0, 40)
    W = np.random.default_rng(4).normal(size=(N_COMPONENTS, BASIS.size))
    np.testing.assert_allclose(ridge_fit(BASIS(x), BASIS(x) @ W.T, ridge=0.0), W, atol=1e-9)


def test_needs_two_bodies():
    m, C = truth()
    with pytest.raises(ValueError, match='2 bodies'):
        fit_population(bodies(1, m, C), BASIS)


def test_the_prior_band_is_the_training_range():
    """MASTER_PLAN 4.7: the prior is flagged and held flat outside the flexion range of its training rows."""
    size = N_COMPONENTS * BASIS.size
    rows = bodies(3, np.zeros(size), 1e-4 * np.eye(size))
    model, info = fit_population(rows, BASIS)
    low = min(b.flexion_deg.min() for b in rows)
    high = max(b.flexion_deg.max() for b in rows)
    assert model.band.intervals == ((low, high),)
    assert info['flexion_range_deg'] == [low, high]
