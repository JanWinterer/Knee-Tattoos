"""Fine-tuning on holds (core/correction/posterior.py): the Gaussian posterior of one body's coefficients."""

import numpy as np
import pytest

from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.model import N_COMPONENTS, CorrectionModel, design
from calibrated_kabsch.core.correction.posterior import fine_tune, flat_prior, hold_log_likelihood

BASIS = FlexionBasis()
SIZE = N_COMPONENTS * BASIS.size


def prior(seed: int = 0, noise: float = 1e-5) -> CorrectionModel:
    """A random proper prior for both segments."""
    rng = np.random.default_rng(seed)
    mean, cov = {}, {}
    for seg in ('FEMUR', 'TIBIA'):
        A = rng.normal(scale=0.01, size=(SIZE, SIZE))
        mean[seg], cov[seg] = rng.normal(scale=0.01, size=SIZE), A @ A.T / SIZE + 1e-6 * np.eye(SIZE)
    return CorrectionModel(BASIS, mean, cov, {seg: noise * np.eye(N_COMPONENTS) for seg in mean}, 'prior')


def holds(x, seed: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {seg: rng.normal(scale=0.02, size=(len(x), N_COMPONENTS)) for seg in ('FEMUR', 'TIBIA')}


def test_no_holds_is_the_prior():
    model = prior()
    post = fine_tune(model, [], {seg: np.zeros((0, N_COMPONENTS)) for seg in model.segments})
    for seg in model.segments:
        np.testing.assert_array_equal(post.mean[seg], model.mean[seg])
        np.testing.assert_array_equal(post.cov[seg], model.cov[seg])
    assert post.label == 'prior; fine-tuned on 0 holds'


def test_equals_the_precision_form():
    """mean' = (inv(C) + Phi^T inv(R) Phi)^-1 (inv(C) m + Phi^T inv(R) y), C' = that inverse (MASTER_PLAN 4.4)."""
    model, x = prior(), np.array([0.0, 30.0, 60.0])
    y = holds(x)
    post = fine_tune(model, x, y)
    Phi = design(BASIS(x))
    for seg in model.segments:
        C_inv = np.linalg.inv(model.cov[seg])
        R_inv = np.kron(np.eye(len(x)), np.linalg.inv(model.noise[seg]))
        cov = np.linalg.inv(C_inv + Phi.T @ R_inv @ Phi)
        mean = cov @ (C_inv @ model.mean[seg] + Phi.T @ R_inv @ y[seg].ravel())
        np.testing.assert_allclose(post.mean[seg], mean, rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(post.cov[seg], cov, rtol=1e-5, atol=1e-12)
        assert np.trace(post.cov[seg]) < np.trace(model.cov[seg])
        assert np.linalg.eigvalsh(post.cov[seg]).min() > -1e-12


def test_flat_prior_is_least_squares_with_enough_holds():
    # noise 1e-8 against the flat variance 1: a negligible ridge, and S = Phi Phi^T + R stays solvable (with more
    # holds than basis functions Phi Phi^T is singular, so R alone conditions it)
    model = flat_prior(prior(noise=1e-8))
    x = np.linspace(0.0, 120.0, 11)  # more holds than the 7 basis functions
    y = holds(x, seed=3)
    post = fine_tune(model, x, y)
    phi = BASIS(x)
    for seg in model.segments:
        W, *_ = np.linalg.lstsq(phi, y[seg], rcond=None)
        np.testing.assert_allclose(post.mean[seg].reshape(N_COMPONENTS, -1), W.T, atol=1e-6)


def test_flat_prior_interpolates_fewer_holds():
    model = flat_prior(prior(noise=1e-12))
    x = np.array([60.0, 30.0, 90.0])
    y = holds(x, seed=4)
    post = fine_tune(model, x, y)
    for seg in model.segments:
        np.testing.assert_allclose(post.predict(seg, x)[0], y[seg], atol=1e-8)
    assert model.label == 'flat prior (holds only)'


def test_a_singular_prior_keeps_its_fixed_coefficients():
    """Coefficients no training body moved have prior variance 0: the holds cannot move them."""
    model = prior()
    fixed = np.arange(SIZE) % BASIS.size == BASIS.size - 1  # the 120 deg end of every component
    cov = {seg: np.where(fixed[:, None] | fixed[None, :], 0.0, c) for seg, c in model.cov.items()}
    singular = CorrectionModel(BASIS, model.mean, cov, model.noise, 'singular')
    x = np.array([30.0, 90.0])
    post = fine_tune(singular, x, holds(x))
    for seg in model.segments:
        np.testing.assert_allclose(post.mean[seg][fixed], model.mean[seg][fixed], atol=1e-15)
        assert not np.allclose(post.mean[seg][~fixed], model.mean[seg][~fixed])


def test_refuses_nan_holds():
    model, x = prior(), np.array([30.0, 60.0])
    y = holds(x)
    with pytest.raises(ValueError, match='finite'):
        fine_tune(model, [30.0, np.nan], y)
    y['TIBIA'][0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        fine_tune(model, x, y)


def test_scaled_multiplies_cov_and_noise_and_keeps_the_rest():
    model = prior()
    s = model.scaled(4.0, 0.5)
    for seg in model.segments:
        np.testing.assert_array_equal(s.mean[seg], model.mean[seg])
        np.testing.assert_allclose(s.cov[seg], 4.0 * model.cov[seg])
        np.testing.assert_allclose(s.noise[seg], 0.5 * model.noise[seg])
    assert s.band == model.band and 'tau 4, noise scale 0.5' in s.label
    for bad in ((0.0, 1.0), (1.0, -1.0), (np.nan, 1.0), (np.inf, 1.0)):
        with pytest.raises(ValueError):
            model.scaled(*bad)


def test_posterior_mean_depends_on_tau_and_noise_only_through_their_ratio():
    """Why the noise level needs its own criterion next to tau (learning/prior_strength.py)."""
    model, x = prior(), np.array([0.0, 90.0])
    y = holds(x)
    a, b = fine_tune(model.scaled(3.0, 2.0), x, y), fine_tune(model.scaled(1.5, 1.0), x, y)
    c = fine_tune(model.scaled(30.0, 2.0), x, y)
    for seg in model.segments:
        np.testing.assert_allclose(a.mean[seg], b.mean[seg], rtol=1e-8, atol=1e-12)
        assert not np.allclose(a.mean[seg], c.mean[seg])


def test_hold_log_likelihood_is_the_gaussian_marginal():
    from scipy.stats import multivariate_normal

    model, x = prior(), np.array([0.0, 30.0, 90.0])
    y = holds(x)
    Phi = design(BASIS(x))
    expected = 0.0
    for seg in model.segments:
        S = Phi @ model.cov[seg] @ Phi.T + np.kron(np.eye(len(x)), model.noise[seg])
        expected += multivariate_normal(Phi @ model.mean[seg], S).logpdf(y[seg].ravel())
    assert hold_log_likelihood(model, x, y) == pytest.approx(expected, rel=1e-10)


def test_hold_log_likelihood_finds_the_noise_level():
    """Holds drawn with noise 25 x the model's: over a grid of noise scales the likelihood peaks near 25."""
    rng = np.random.default_rng(3)
    model = prior(noise=1e-6)
    x = np.array([0.0, 15.0, 30.0, 60.0, 90.0, 110.0])
    Phi = design(BASIS(x))
    draws = []
    for _ in range(200):
        y = {}
        for seg in model.segments:
            w = rng.multivariate_normal(model.mean[seg], model.cov[seg])
            e = rng.multivariate_normal(np.zeros(N_COMPONENTS), 25.0 * model.noise[seg], size=len(x))
            y[seg] = (Phi @ w).reshape(len(x), N_COMPONENTS) + e
        draws.append(y)
    grid = 10.0 ** np.arange(0.0, 3.01, 0.25)
    loglik = [sum(hold_log_likelihood(model.scaled(1.0, s), x, y) for y in draws) for s in grid]
    assert grid[int(np.argmax(loglik))] == pytest.approx(10.0**1.5, rel=0.01)  # the grid point nearest 25
