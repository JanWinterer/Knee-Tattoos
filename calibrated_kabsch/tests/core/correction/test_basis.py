"""The flexion basis (core/correction/basis.py): clamped cubic B-spline, knots 0 to 120 deg."""

import numpy as np
import pytest

from calibrated_kabsch.core.correction.basis import DEFAULT_KNOTS_DEG, FlexionBasis


def test_partition_of_unity_and_non_negative():
    basis = FlexionBasis()
    x = np.linspace(0.0, 120.0, 241)
    phi = basis(x)
    assert basis.size == 7 and phi.shape == (241, 7)
    np.testing.assert_allclose(phi.sum(axis=1), 1.0, atol=1e-12)
    assert (phi >= -1e-15).all()


def test_ends_interpolate_and_outside_is_clamped():
    basis = FlexionBasis()
    np.testing.assert_allclose(basis([0.0, 120.0]), np.eye(7)[[0, -1]], atol=1e-12)
    np.testing.assert_allclose(basis([-15.0, 150.0]), basis([0.0, 120.0]))


def test_spans_cubic_polynomials():
    """A cubic in flexion is exactly a combination of the basis functions."""
    basis = FlexionBasis()
    x = np.linspace(0.0, 120.0, 61)
    y = 0.3 - 0.02 * x + 4e-4 * x**2 - 2e-6 * x**3
    coefficients, *_ = np.linalg.lstsq(basis(x), y, rcond=None)
    np.testing.assert_allclose(basis(x) @ coefficients, y, atol=1e-10)


def test_nan_flexion_gives_a_nan_row():
    phi = FlexionBasis()([np.nan, 30.0])
    assert np.isnan(phi[0]).all() and np.isclose(phi[1].sum(), 1.0)


def test_other_knots_and_degree():
    basis = FlexionBasis(knots_deg=(0.0, 45.0, 90.0), degree=1)
    assert basis.size == 3
    np.testing.assert_allclose(basis([0.0, 22.5, 45.0, 90.0]), [[1, 0, 0], [0.5, 0.5, 0], [0, 1, 0], [0, 0, 1]])
    assert basis.to_dict() == {'kind': 'flexion_bspline', 'knots_deg': [0.0, 45.0, 90.0], 'degree': 1}
    assert FlexionBasis().to_dict()['knots_deg'] == list(DEFAULT_KNOTS_DEG)


@pytest.mark.parametrize('knots, degree', [((0.0,), 3), ((0.0, 30.0, 20.0), 3), ((0.0, 30.0), 0)])
def test_refuses_bad_settings(knots, degree):
    with pytest.raises(ValueError):
        FlexionBasis(knots_deg=knots, degree=degree)
