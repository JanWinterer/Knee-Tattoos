"""se3_exp and se3_log (core/correction/se3.py): property tests over random twists, plus the edge cases near
the identity and near a half turn."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core.correction.se3 import SMALL_RAD, hat, se3_exp, se3_log
from calibrated_kabsch.core.rigid_transforms import inv_T, make_T

finite = st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False)
vectors = st.tuples(finite, finite, finite).map(np.array)
angles = st.floats(0.0, np.pi - 1e-6, allow_nan=False)  # below a half turn: the log is unique there
scales = st.floats(-2.0, 2.0, allow_nan=False)


def twist(axis: np.ndarray, angle: float, rho: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(axis)
    unit = axis / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    return np.concatenate([angle * unit, rho])


def assert_rigid(T: np.ndarray) -> None:
    R = T[..., :3, :3]
    np.testing.assert_allclose(R @ np.swapaxes(R, -1, -2), np.broadcast_to(np.eye(3), R.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)
    np.testing.assert_array_equal(T[..., 3, :], np.broadcast_to([0.0, 0.0, 0.0, 1.0], T.shape[:-2] + (4,)))


@settings(max_examples=200, deadline=None)
@given(vectors, angles, vectors)
def test_log_of_exp_is_the_twist(axis, angle, rho):
    xi = twist(axis, angle, rho)
    T = se3_exp(xi)
    assert_rigid(T)
    np.testing.assert_allclose(se3_log(T), xi, atol=1e-9)


@settings(max_examples=200, deadline=None)
@given(vectors, st.floats(0.0, np.pi, allow_nan=False), vectors)
def test_exp_of_log_is_the_transform(axis, angle, rho):
    T = make_T(Rotation.from_rotvec(twist(axis, angle, rho)[:3]).as_matrix(), rho)
    np.testing.assert_allclose(se3_exp(se3_log(T)), T, atol=1e-12)


@settings(max_examples=200, deadline=None)
@given(vectors, angles, vectors)
def test_inverse(axis, angle, rho):
    xi = twist(axis, angle, rho)
    np.testing.assert_allclose(se3_exp(-xi), inv_T(se3_exp(xi)), atol=1e-12)
    np.testing.assert_allclose(se3_log(inv_T(se3_exp(xi))), -xi, atol=1e-9)


@settings(max_examples=200, deadline=None)
@given(vectors, angles, vectors, scales, scales)
def test_composition_along_one_twist(axis, angle, rho, s, t):
    """exp(s xi) exp(t xi) = exp((s + t) xi): one twist generates a one-parameter group."""
    xi = twist(axis, angle, rho) / 2.0  # |(s + t) xi| stays below 2 pi
    np.testing.assert_allclose(se3_exp(s * xi) @ se3_exp(t * xi), se3_exp((s + t) * xi), atol=1e-12)


def test_pure_translation_and_rotation():
    t = np.array([0.01, -0.02, 0.03])
    np.testing.assert_array_equal(se3_exp(np.r_[0.0, 0.0, 0.0, t]), make_T(translation=t))
    rotvec = np.array([0.3, -0.2, 0.1])
    np.testing.assert_allclose(se3_exp(np.r_[rotvec, 0.0, 0.0, 0.0]), make_T(Rotation.from_rotvec(rotvec).as_matrix()))
    np.testing.assert_array_equal(se3_log(np.eye(4)), np.zeros(6))


@pytest.mark.parametrize('angle', [0.0, 1e-12, 1e-8, 0.5 * SMALL_RAD, SMALL_RAD, 2 * SMALL_RAD, 1e-3])
def test_stable_near_the_identity(angle):
    """Both sides of the series switch give the same transform as scipy, and the log returns the twist."""
    axis = np.array([0.6, -0.48, 0.64])
    rho = np.array([0.004, 0.002, -0.003])
    xi = np.r_[angle * axis, rho]
    T = se3_exp(xi)
    np.testing.assert_allclose(T[:3, :3], Rotation.from_rotvec(xi[:3]).as_matrix(), atol=1e-15)
    expected_t = rho + 0.5 * np.cross(xi[:3], rho)  # V rho to first order in the angle
    np.testing.assert_allclose(T[:3, 3], expected_t, atol=1e-15 + angle**2)
    np.testing.assert_allclose(se3_log(T), xi, atol=1e-15)


@pytest.mark.parametrize('angle', [1.0001 * SMALL_RAD, 1.3 * SMALL_RAD, 3 * SMALL_RAD, 1e-2])
def test_log_round_trips_a_metre_just_above_the_series_switch(angle):
    """The closed forms must not cancel there: (1 - cos) / th^2 and 1 - A / (2B) once cost ~3e-9 m at 1 m
    (hypothesis found angle 1.3e-4 rad, axis (0, 1, 1), rho (0, 0, 1) m)."""
    xi = np.r_[angle * np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0), 0.0, 0.0, 1.0]
    np.testing.assert_allclose(se3_log(se3_exp(xi)), xi, atol=1e-14)
    np.testing.assert_allclose(se3_log(inv_T(se3_exp(xi))), -xi, atol=1e-14)


@pytest.mark.parametrize('gap', [0.0, 1e-12, 1e-8, 1e-4])
def test_stable_near_a_half_turn(gap):
    axis = np.array([0.0, 0.6, 0.8])
    T = make_T(Rotation.from_rotvec((np.pi - gap) * axis).as_matrix(), [0.1, -0.05, 0.02])
    xi = se3_log(T)
    assert np.all(np.isfinite(xi))
    np.testing.assert_allclose(np.linalg.norm(xi[:3]), np.pi - gap, atol=1e-9)
    np.testing.assert_allclose(se3_exp(xi), T, atol=1e-12)


def test_stacks_and_nan():
    rng = np.random.default_rng(0)
    xi = rng.normal(scale=0.3, size=(2, 5, 6))
    T = se3_exp(xi)
    assert T.shape == (2, 5, 4, 4)
    for i in range(2):
        for j in range(5):
            np.testing.assert_array_equal(T[i, j], se3_exp(xi[i, j]))
    T[1, 2, 0, 0] = np.nan  # a failed frame
    log = se3_log(T)
    assert (
        log.shape == (2, 5, 6) and np.isnan(log[1, 2]).all() and np.isfinite(np.delete(log.reshape(10, 6), 7, 0)).all()
    )
    np.testing.assert_allclose(se3_log(T[0]), xi[0], atol=1e-12)
    assert se3_log(np.zeros((0, 4, 4))).shape == (0, 6)


def test_hat_is_the_cross_product():
    a, b = np.array([0.1, -0.7, 0.3]), np.array([2.0, 0.5, -1.0])
    np.testing.assert_allclose(hat(a) @ b, np.cross(a, b))
