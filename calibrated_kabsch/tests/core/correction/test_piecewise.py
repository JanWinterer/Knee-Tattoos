"""Holds only (core/correction/piecewise.py): piecewise linear between the holds in se(3) log coordinates, per
component, the edge value outside, a zero covariance, the band of the holds."""

import numpy as np
import pytest

from calibrated_kabsch.core.correction.piecewise import PiecewiseLinearCorrection
from calibrated_kabsch.core.correction.se3 import se3_exp


def curve() -> PiecewiseLinearCorrection:
    y = np.array([[0.0, 0, 0, 0, 0, 0], [0.02, -0.01, 0, 0.001, 0, 0], [0.03, 0, 0.01, 0, 0.002, 0]])
    return PiecewiseLinearCorrection.from_holds([90.0, 0.0, 30.0], {'FEMUR': y[[2, 0, 1]], 'TIBIA': -y[[2, 0, 1]]}, 'x')


def test_linear_between_the_holds_and_the_edge_value_outside():
    c = curve()
    np.testing.assert_array_equal(c.flexion_deg, [0.0, 30.0, 90.0])  # sorted with their twists
    mean, cov = c.predict('FEMUR', [-10.0, 0.0, 15.0, 30.0, 60.0, 90.0, 120.0, np.nan])
    np.testing.assert_allclose(mean[:, 0], [0.0, 0.0, 0.01, 0.02, 0.025, 0.03, 0.03, np.nan])
    np.testing.assert_allclose(mean[:, 1], [0.0, 0.0, -0.005, -0.01, -0.005, 0.0, 0.0, np.nan])
    assert cov.shape == (8, 6, 6) and not cov.any()
    np.testing.assert_allclose(c.predict('TIBIA', [60.0])[0], -c.predict('FEMUR', [60.0])[0])
    assert c.band.to_dict()['intervals_deg'] == [[0.0, 90.0]]


def test_one_hold_is_a_constant_and_equal_flexions_are_averaged():
    one = PiecewiseLinearCorrection.from_holds([0.0], {'FEMUR': np.full((1, 6), 0.01)}, 'one')
    np.testing.assert_allclose(one.predict('FEMUR', [-5.0, 0.0, 100.0])[0], 0.01)
    assert one.band.to_dict()['intervals_deg'] == [[0.0, 0.0]]
    two = PiecewiseLinearCorrection.from_holds([30.0, 30.0], {'FEMUR': np.array([[0.0] * 6, [0.02] * 6])}, 'same')
    np.testing.assert_allclose(two.predict('FEMUR', [30.0])[0], 0.01)
    with pytest.raises(ValueError, match='at least one hold'):
        PiecewiseLinearCorrection.from_holds([], {'FEMUR': np.zeros((0, 6))}, 'none')
    with pytest.raises(ValueError, match='finite'):
        PiecewiseLinearCorrection.from_holds([np.nan], {'FEMUR': np.zeros((1, 6))}, 'nan')


def test_correct_applies_the_twist_to_the_kabsch_pose():
    c = curve()
    K = {'FEMUR': np.stack([np.eye(4)] * 2), 'TIBIA': np.stack([np.eye(4)] * 2)}
    out = c.correct(K, [15.0, 60.0])
    np.testing.assert_allclose(out['FEMUR'], se3_exp(c.predict('FEMUR', [15.0, 60.0])[0]))
