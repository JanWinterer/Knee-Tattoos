"""Residual on straight lines (core/correction/residual.py): the line through the holds plus a residual posterior;
tau scales the residual (covariance x tau, mean x sqrt(tau)); tau -> 0 is exactly holds only, at every K, also with a
tau per K."""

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
    return ResidualPrior({k: model(k, k) for k in range(6)}, 'residual prior', tau, s)


def holds(k: int):
    rng = np.random.default_rng(10 + k)
    x = np.array([0.0, 90.0, 30.0, 60.0, 110.0, 15.0][: k + 1])  # reference, then the extra hold order
    return x, {seg: rng.normal(0.0, 0.03, (k + 1, 6)) for seg in SEGS}


def assert_holds_only(post, x, y):
    line = PiecewiseLinearCorrection.from_holds(x, y, 'holds only')
    K = {seg: np.tile(np.eye(4), (len(GRID), 1, 1)) for seg in SEGS}
    for seg in SEGS:
        np.testing.assert_array_equal(post.predict(seg, GRID)[0], line.predict(seg, GRID)[0])
        np.testing.assert_array_equal(post.correct(K, GRID)[seg], line.correct(K, GRID)[seg])
    assert post.residual is None and post.band == line.band


@pytest.mark.parametrize('k', range(6))
def test_tau_zero_is_exactly_holds_only(k):
    x, y = holds(k)
    assert_holds_only(prior(tau=0.0).posterior(x, y), x, y)
    line = PiecewiseLinearCorrection.from_holds(x, y, 'holds only')
    # the limit: the residual vanishes with sqrt(tau)
    for tau, tol in ((1e-6, 1e-4), (1e-12, 1e-7)):
        near = prior(tau=tau).posterior(x, y)
        for seg in SEGS:
            np.testing.assert_allclose(near.predict(seg, GRID)[0], line.predict(seg, GRID)[0], atol=tol)


@pytest.mark.parametrize('k', range(6))
def test_tau_per_k_zero_is_exactly_holds_only_at_that_k_and_its_own_strength_elsewhere(k):
    strengths = {j: (0.0 if j == k else 2.0, 0.5) for j in range(6)}
    per_k = prior().scaled_per_k(strengths)
    x, y = holds(k)
    assert_holds_only(per_k.posterior(x, y), x, y)
    other = (k + 1) % 6
    xo, yo = holds(other)
    post = per_k.posterior(xo, yo)
    same = prior().scaled(2.0, 0.5).posterior(xo, yo)
    for seg in SEGS:
        np.testing.assert_array_equal(post.predict(seg, GRID)[0], same.predict(seg, GRID)[0])
    assert per_k.strength(k) == (0.0, 0.5) and per_k.strength(other) == (2.0, 0.5)


def test_tau_per_k_refuses_a_k_without_a_strength():
    per_k = prior().scaled_per_k({0: (1.0, 1.0), 2: (3.0, 1.0)})
    x, y = holds(1)
    with pytest.raises(KeyError, match='no prior strength for K = 1'):
        per_k.posterior(x, y)
    with pytest.raises(KeyError, match='K = \\[7\\]'):
        prior().scaled_per_k({7: (1.0, 1.0)})
    with pytest.raises(ValueError, match='tau'):
        prior().scaled_per_k({0: (-1.0, 1.0)})
    x2, y2 = holds(2)
    assert np.isfinite(per_k.hold_log_likelihood(x2, y2, ks=(0, 2)))
    with pytest.raises(ValueError, match='tau 0 at K = 0'):
        prior().scaled_per_k({0: (0.0, 1.0)}).hold_log_likelihood(x2, y2, ks=(0,))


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
    with pytest.raises(KeyError, match='K = 7'):
        base.model(7)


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
    assert p.hold_log_likelihood(x, y) == pytest.approx(p.hold_log_likelihood(x, y, range(6)))


DOF_NAMES = ('flexion', 'varus', 'internal rotation', 'lateral shift', 'anterior drawer', 'distraction')


@pytest.mark.parametrize('k', range(6))
@pytest.mark.parametrize('d', range(6), ids=DOF_NAMES)
def test_tau_per_dof_zero_is_exactly_holds_only_in_that_dof_and_the_residual_elsewhere(k, d):
    """tau_d = 0: component d of prior plus holds equals holds only's for both segments at every K, the other
    components keep a residual; all six 0 is holds only exactly."""
    taus = tuple(0.0 if j == d else 2.0 + j for j in range(6))
    noise = tuple(0.5 + j / 10 for j in range(6))
    x, y = holds(k)
    line = PiecewiseLinearCorrection.from_holds(x, y, 'holds only')
    for p in (prior(taus, noise), prior().scaled_per_k({j: (taus, noise) for j in range(6)})):
        post = p.posterior(x, y)
        for seg in SEGS:
            curve, ref = post.predict(seg, GRID)[0], line.predict(seg, GRID)[0]
            np.testing.assert_array_equal(curve[:, d], ref[:, d])
            assert np.abs(np.delete(curve - ref, d, axis=1)).max() > 1e-4
    assert_holds_only(prior((0.0,) * 6, noise).posterior(x, y), x, y)


def test_tau_per_dof_scales_each_component_and_six_equal_values_are_the_scalar():
    raw = prior().models[2]
    taus, noise = (4.0, 1.0, 0.25, 9.0, 0.0, 1.0), (1.0, 4.0, 1.0, 1.0, 0.25, 9.0)
    m = prior(taus, noise).model(2)
    p = raw.basis.size
    for seg in SEGS:
        mean = m.mean[seg].reshape(6, p)
        np.testing.assert_allclose(mean, np.sqrt(taus)[:, None] * raw.mean[seg].reshape(6, p))
        blocks = m.cov[seg].reshape(6, p, 6, p)
        np.testing.assert_allclose(blocks[0, :, 3, :], 6.0 * raw.cov[seg].reshape(6, p, 6, p)[0, :, 3, :])
        np.testing.assert_allclose(m.noise[seg], raw.noise[seg] * np.sqrt(np.outer(noise, noise)))
    same, scalar = prior((2.5,) * 6, (0.5,) * 6).model(2), prior(2.5, 0.5).model(2)
    for seg in SEGS:
        for part in ('mean', 'cov', 'noise'):
            np.testing.assert_allclose(getattr(same, part)[seg], getattr(scalar, part)[seg], rtol=1e-12)
    with pytest.raises(ValueError, match='one value or 6'):
        prior((1.0, 1.0), 1.0)
    with pytest.raises(ValueError, match='tau'):
        prior((1.0, -1.0, 1.0, 1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match='tau 0 at K = 1'):
        prior((0.0,) * 6).hold_log_likelihood(*holds(2), ks=(1,))
    assert np.isfinite(prior(taus, noise).hold_log_likelihood(*holds(2), ks=(1, 2)))
