"""The correction over knee and hip flexion (core/correction/hip.py): the hip angle from femur poses, the band, the basis,
the surface through the holds, and the residual prior on top of it."""

import numpy as np
import pytest

from calibrated_kabsch.core.correction.calibration import dof_sd
from calibrated_kabsch.core.correction.hip import HoldSurface, KneeHipBand, KneeHipBasis, band_of, hip_flexion
from calibrated_kabsch.core.correction.model import CorrectionModel
from calibrated_kabsch.core.correction.residual import ResidualPrior
from calibrated_kabsch.core.correction.se3 import se3_exp

SEGS = ('FEMUR', 'TIBIA')
HOLDS = np.array([[0.0, 0.0], [90.0, 45.0], [0.0, 45.0], [90.0, 90.0], [45.0, 45.0]])  # knee, hip


def turn(axis: int, deg: float) -> np.ndarray:
    xi = np.zeros(6)
    xi[axis] = np.deg2rad(deg)
    return se3_exp(xi)


def test_hip_flexion_is_the_forward_turn_of_the_thigh_in_any_camera():
    camera = se3_exp(np.array([0.7, -0.4, 1.1, 0.2, 0.3, 2.0]))
    reference = camera @ turn(1, 20)
    femur = np.stack([reference @ turn(0, h) for h in (-10.0, 0.0, 45.0, 90.0)] + [np.full((4, 4), np.nan)])
    np.testing.assert_allclose(hip_flexion(femur, reference), [-10, 0, 45, 90, np.nan], atol=1e-9)
    twisted = femur[:4] @ turn(2, 25)  # rotation of the thigh about its own axis is no flexion
    np.testing.assert_allclose(hip_flexion(twisted, reference), [-10, 0, 45, 90], atol=1e-9)


def test_band_treats_knee_and_hip_apart():
    band = band_of(HOLDS[:2])
    assert isinstance(band, KneeHipBand) and not isinstance(band_of(HOLDS[:2, 0]), KneeHipBand)
    x = [[45.0, 80.0], [95.0, 20.0], [45.0, 20.0]]
    np.testing.assert_array_equal(band.out_of_band(x), [True, True, False])
    np.testing.assert_allclose(band.clamp(x), [[45, 45], [90, 20], [45, 20]])
    wider = band.union(band_of(np.array([[0.0, 0.0], [120.0, 90.0]])))
    assert not wider.out_of_band(x).any() and band.union(None) is band


def test_basis_is_the_knee_spline_and_changes_linearly_with_the_hip():
    basis = KneeHipBasis()
    at = {hip: basis(np.array([[35.0, hip]]))[0] for hip in (0.0, 45.0, 90.0)}
    knee = basis.knee(np.array([35.0]))[0]
    np.testing.assert_allclose(at[0.0], [*knee, *np.zeros(basis.knee.size)])
    np.testing.assert_allclose(at[45.0], (at[0.0] + at[90.0]) / 2)
    assert basis.size == len(at[0.0]) and basis.to_dict()['kind'] == 'knee_hip_bspline'
    with pytest.raises(ValueError, match='rows of'):
        basis(np.array([35.0]))


@pytest.mark.parametrize('n', range(1, 6))
def test_surface_goes_through_every_hold(n):
    rng = np.random.default_rng(n)
    x, y = HOLDS[:n] + rng.normal(0, 1.5, (n, 2)), {seg: rng.normal(0, 0.03, (n, 6)) for seg in SEGS}
    surface = HoldSurface.from_holds(x, y, 'x')
    for seg in SEGS:
        mean, cov = surface.predict(seg, x)
        np.testing.assert_allclose(mean, y[seg], atol=1e-12)
        assert not cov.any()
        far = surface.predict(seg, [[150.0, 150.0]])[0]  # the edge value outside the holds
        np.testing.assert_allclose(far, surface.predict(seg, [x.max(axis=0)])[0])


def test_surface_repeats_a_slide_that_follows_knee_and_hip():
    def slide(x):
        knee, hip = np.asarray(x).T / 90
        return np.outer(0.01 + 0.02 * knee - 0.03 * hip + 0.01 * knee * hip, np.arange(1, 7))

    surface = HoldSurface.from_holds(HOLDS[:4], {'FEMUR': slide(HOLDS[:4])}, 'x')
    between = [[20.0, 30.0], [70.0, 80.0]]
    np.testing.assert_allclose(surface.predict('FEMUR', between)[0], slide(between), atol=1e-12)
    K = np.tile(np.eye(4), (2, 1, 1))
    np.testing.assert_allclose(surface.correct({'FEMUR': K}, between)['FEMUR'], se3_exp(slide(between)), atol=1e-12)


def test_surface_refuses_holds_that_do_not_support_it():
    heel_on_table = np.array([[0.0, 0.0], [90.0, 45.0], [30.0, 15.0]])  # hip always half the knee: one line
    for x in (heel_on_table, np.zeros((0, 2)), np.array([[0.0, np.nan]]), np.vstack([HOLDS, [[20.0, 60.0]]])):
        with pytest.raises(ValueError, match='surface'):
            HoldSurface.from_holds(x, {'FEMUR': np.zeros((len(x), 6))}, 'x')


def test_a_residual_prior_over_knee_and_hip():
    rng, basis = np.random.default_rng(0), KneeHipBasis()
    size = 6 * basis.size
    a = rng.normal(0, 0.01, (size, size))
    parts = [dict.fromkeys(SEGS, v) for v in (rng.normal(0, 0.02, size), a @ a.T, 1e-10 * np.eye(6))]
    model = CorrectionModel(basis, *parts, 'x', band_of(np.array([[0.0, 0.0], [120.0, 90.0]])))
    y = {seg: rng.normal(0, 0.03, (5, 6)) for seg in SEGS}
    prior = ResidualPrior({4: model}, 'prior')
    after = prior.posterior(HOLDS, y, label='x')
    assert prior.hip and isinstance(after.band, KneeHipBand)
    np.testing.assert_allclose(after.predict('TIBIA', HOLDS)[0], y['TIBIA'], atol=1e-4)  # exact at the holds
    knee = np.tile(np.eye(4), (2, 1, 1))
    sd = dof_sd(after, 'right', knee, np.array([[45.0, 45.0], [45.0, 85.0]]))['flexion_deg']
    assert sd[0] < 0.1 < sd[1]  # certain at a hold, uncertain far from every hold
    alone = ResidualPrior({4: model}, 'prior', 0.0).posterior(HOLDS, y, label='x')
    between = [[20.0, 60.0]]
    surface = HoldSurface.from_holds(HOLDS, y, 'x')
    np.testing.assert_allclose(alone.predict('FEMUR', between)[0], surface.predict('FEMUR', between)[0], atol=1e-12)
