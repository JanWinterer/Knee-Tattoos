"""Residual on straight lines (core/correction/residual.py): the line through the holds plus a residual posterior;
tau scales the residual (covariance x tau, mean x sqrt(tau)); tau -> 0 is exactly holds only."""

import numpy as np
import pytest

from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.model import CorrectionModel
from calibrated_kabsch.core.correction.piecewise import PiecewiseLinearCorrection
from calibrated_kabsch.core.correction.posterior import fine_tune, hold_log_likelihood
from calibrated_kabsch.core.correction.residual import ResidualPrior, holds_residual

SEGS = ('FEMUR', 'TIBIA')
GRID = np.linspace(-10.0, 130.0, 57)


def model(seed: int, k: int) -> CorrectionModel:
    """A random residual prior: non-zero mean, full covariance, noise, band 0 to 120 deg."""
    rng = np.random.default_rng(seed)
    basis = FlexionBasis()
    size = 6 * basis.size
    mean, cov, noise = {}, {}, {}
    for seg in SEGS:
        mean[seg] = rng.normal(0.0, 0.02, size)
        a = rng.normal(0.0, 0.01, (size, size))
        cov[seg] = a @ a.T
        noise[seg] = np.diag(rng.uniform(1e-6, 1e-5, 6))
    return CorrectionModel(basis, mean, cov, noise, f'K = {k}', FlexionBand.of([0.0, 120.0]))


def prior(tau: float = 1.0, s: float = 1.0) -> ResidualPrior:
    return ResidualPrior({k: model(k, k) for k in range(3)}, 'residual prior', tau, s)


def holds(k: int):
    rng = np.random.default_rng(10 + k)
    x = np.array([0.0, 90.0, 30.0][: k + 1])
    return x, {seg: rng.normal(0.0, 0.03, (k + 1, 6)) for seg in SEGS}


@pytest.mark.parametrize('k', [0, 1, 2])
def test_tau_zero_is_exactly_holds_only(k):
    x, y = holds(k)
    line = PiecewiseLinearCorrection.from_holds(x, y, 'holds only')
    exact = prior(tau=0.0).posterior(x, y)
    K = {seg: np.tile(np.eye(4), (len(GRID), 1, 1)) for seg in SEGS}
    for seg in SEGS:
        np.testing.assert_array_equal(exact.predict(seg, GRID)[0], line.predict(seg, GRID)[0])
        np.testing.assert_array_equal(exact.correct(K, GRID)[seg], line.correct(K, GRID)[seg])
    assert exact.residual is None and exact.band == line.band
    # the limit: the residual vanishes with sqrt(tau)
    for tau, tol in ((1e-6, 1e-4), (1e-12, 1e-7)):
        near = prior(tau=tau).posterior(x, y)
        for seg in SEGS:
            np.testing.assert_allclose(near.predict(seg, GRID)[0], line.predict(seg, GRID)[0], atol=tol)


def test_tau_scales_the_residual_and_the_noise_scale_the_noise():
    base = prior()
    m = base.scaled(4.0, 0.5).model(1)
    raw = base.models[1]
    for seg in SEGS:
        np.testing.assert_allclose(m.mean[seg], 2.0 * raw.mean[seg])
        np.testing.assert_allclose(m.cov[seg], 4.0 * raw.cov[seg])
        np.testing.assert_allclose(m.noise[seg], 0.5 * raw.noise[seg])
    assert base.scaled(4.0, 0.5).scaled(9.0).model(1).mean['FEMUR'] == pytest.approx(3.0 * raw.mean['FEMUR'])
    with pytest.raises(ValueError, match='tau'):
        ResidualPrior(base.models, 'x', tau=-1.0)
    with pytest.raises(KeyError, match='K = 5'):
        base.model(5)


def test_posterior_is_the_line_plus_the_residual_conditioned_on_zeros_at_the_holds():
    x, y = holds(2)
    p = prior()
    post = p.posterior(x, y)
    line = PiecewiseLinearCorrection.from_holds(x, y, 'line')
    zeros = holds_residual(line, x, y)
    assert all(np.abs(v).max() < 1e-15 for v in zeros.values())  # 0 at the holds by construction
    residual = fine_tune(p.model(2), x, zeros)
    for seg in SEGS:
        mean, cov = post.predict(seg, GRID)
        np.testing.assert_allclose(mean, line.predict(seg, GRID)[0] + residual.predict(seg, GRID)[0])
        np.testing.assert_allclose(cov, residual.predict(seg, GRID)[1])
        # small noise: the curve passes close to the holds
        np.testing.assert_allclose(post.predict(seg, x)[0], y[seg], atol=5e-3)
    assert post.band == line.band.union(p.models[2].band)


def test_k0_with_a_zero_reference_hold_is_the_population_curve():
    """At K = 0, L is the constant through the reference hold; when that is 0, the model is the K = 0 prior
    conditioned on the reference hold, as the spline posterior with the same prior."""
    p = prior()
    x, y = np.array([0.0]), {seg: np.zeros((1, 6)) for seg in SEGS}
    spline = fine_tune(p.model(0), x, y)
    for seg in SEGS:
        np.testing.assert_allclose(p.posterior(x, y).predict(seg, GRID)[0], spline.predict(seg, GRID)[0], atol=1e-15)


def test_hold_log_likelihood_sums_the_residuals_of_every_hold_per_k():
    x, y = holds(2)
    p = prior(tau=2.0, s=3.0)
    expected = 0.0
    for k in (1, 2):
        line = PiecewiseLinearCorrection.from_holds(x[: k + 1], {s: v[: k + 1] for s, v in y.items()}, 'line')
        expected += hold_log_likelihood(p.model(k), x, holds_residual(line, x, y))
    assert p.hold_log_likelihood(x, y, (1, 2)) == pytest.approx(expected)
    # K capped at the holds given; default: every fitted K
    two = (x[:2], {s: v[:2] for s, v in y.items()})
    assert p.hold_log_likelihood(*two, (2,)) == pytest.approx(p.hold_log_likelihood(*two, (1,)))
    assert p.hold_log_likelihood(x, y) == pytest.approx(p.hold_log_likelihood(x, y, (0, 1, 2)))
