"""Grood-Suntay tests: decompose inverts compose, pure flexion has no varus or rotation, and both legs
give the same clinical signs.
"""

import numpy as np
import pytest

from calibrated_kabsch.core import knee_angles

S = np.diag([-1.0, 1.0, 1.0, 1.0])  # mirror through the sagittal plane (x -> -x)


def random_dof(rng):
    return dict(
        flexion_deg=rng.uniform(-10, 130),
        varus_deg=rng.uniform(-15, 15),
        ie_deg=rng.uniform(-30, 30),
        ml_mm=rng.uniform(-10, 10),
        ap_mm=rng.uniform(-15, 15),
        pd_mm=rng.uniform(-10, 10),
    )


@pytest.mark.parametrize('side', ['right', 'left'])
def test_roundtrip(rng, side):
    for _ in range(50):
        x = random_dof(rng)
        y = knee_angles.decompose(knee_angles.compose(**x, side=side), side)
        for k in knee_angles.DOF:
            assert np.isclose(y[k], x[k], atol=1e-9), k


def test_vectorised(rng):
    xs = [random_dof(rng) for _ in range(10)]
    T = np.stack([knee_angles.compose(**x, side='right') for x in xs])
    T[3] = np.nan
    y = knee_angles.decompose(T, 'right')
    assert np.isnan(y['flexion_deg'][3])
    for i, x in enumerate(xs):
        if i != 3:
            assert np.isclose(y['ie_deg'][i], x['ie_deg'])


def test_pure_flexion_has_no_crosstalk():
    for f in (0, 30, 90, 120):
        y = knee_angles.decompose(knee_angles.compose(flexion_deg=f), 'right')
        assert np.isclose(y['flexion_deg'], f)
        for k in knee_angles.DOF[1:]:
            assert abs(y[k]) < 1e-9


def test_flexion_moves_the_ankle_posterior():
    T = knee_angles.compose(flexion_deg=90)
    ankle = T[:3, :3] @ np.array([0, 0, -0.4]) + T[:3, 3]
    assert ankle[1] < -0.39  # Y anterior: ankle is posterior of the knee


@pytest.mark.parametrize('side,lateral_x', [('right', 1.0), ('left', -1.0)])
def test_varus_moves_distal_tibia_medially(side, lateral_x):
    T = knee_angles.compose(varus_deg=10, side=side)
    ankle_x = (T[:3, :3] @ np.array([0, 0, -0.4]))[0]
    assert ankle_x * lateral_x < 0  # moved toward medial


def test_left_mirrors_right(rng):
    for _ in range(20):
        x = random_dof(rng)
        T_right = knee_angles.compose(**x, side='right')
        T_left = S @ T_right @ S  # same knee motion, mirrored to a left leg
        y = knee_angles.decompose(T_left, 'left')
        for k in knee_angles.DOF:
            assert np.isclose(y[k], x[k], atol=1e-9), k
