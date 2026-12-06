"""Tests for rigid_transforms: Kabsch recovers a known pose, inverses, mirrored input, mean_pose."""
import numpy as np
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core import rigid_transforms as rt


def random_T(rng):
    return rt.make_T(Rotation.random(random_state=rng.integers(1 << 31)).as_matrix(), rng.normal(size=3))


def test_kabsch_recovers_random_pose(rng):
    for _ in range(20):
        T = random_T(rng)
        P = rng.normal(scale=0.1, size=(8, 3))
        T_fit = rt.kabsch(P, rt.apply_T(T, P))
        assert np.allclose(T_fit, T, atol=1e-9)


def test_kabsch_planar_points(rng):
    T = random_T(rng)
    P = np.c_[rng.normal(size=(6, 2)), np.zeros(6)]
    assert np.allclose(rt.kabsch(P, rt.apply_T(T, P)), T, atol=1e-9)


def test_kabsch_weights_ignore_zero_weight_outlier(rng):
    T = random_T(rng)
    P = rng.normal(scale=0.1, size=(6, 3))
    Q = rt.apply_T(T, P)
    Q[0] += 0.5
    w = np.ones(6)
    w[0] = 0.0
    assert np.allclose(rt.kabsch(P, Q, w), T, atol=1e-9)


def test_inverse(rng):
    T = random_T(rng)
    assert np.allclose(rt.inv_T(T) @ T, np.eye(4), atol=1e-12)
    stack = np.stack([random_T(rng) for _ in range(5)])
    assert np.allclose(rt.inv_T(stack) @ stack, np.eye(4), atol=1e-12)


def test_reflection_gives_proper_rotation(rng):
    P = rng.normal(size=(7, 3))
    Q = P * np.array([-1.0, 1.0, 1.0])  # mirror image: no rotation maps P onto Q
    R = rt.kabsch(P, Q)[:3, :3]
    assert np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)


def test_rot_error_deg():
    R = Rotation.from_rotvec([0, 0, np.radians(10)]).as_matrix()
    assert np.isclose(rt.rot_error_deg(np.eye(3), R), 10.0)
    assert np.isclose(rt.rot_error_deg(R, R), 0.0, atol=1e-6)


def test_mean_pose_identical(rng):
    T = random_T(rng)
    assert np.allclose(rt.mean_pose(np.stack([T, T, T])), T, atol=1e-12)
