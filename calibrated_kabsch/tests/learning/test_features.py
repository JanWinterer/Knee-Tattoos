"""First-pass flexion (learning/features.py): the plain Kabsch knee flexion, NaN where a pose is NaN."""

import numpy as np
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import make_T
from calibrated_kabsch.learning.features import first_pass_flexion


def test_flexion_of_the_kabsch_knee_pose():
    femur = make_T(Rotation.from_euler('z', 20, degrees=True).as_matrix(), [0.1, 0.2, 0.3])
    flexions = [0.0, 30.0, 85.0]
    tibias = [femur @ make_T(Rotation.from_euler('x', -f, degrees=True).as_matrix(), [0, 0, -0.4]) for f in flexions]
    K = {'FEMUR': np.stack([femur] * 3), 'TIBIA': np.stack(tibias)}
    expected = knee_angles.decompose(np.stack([np.linalg.inv(femur) @ t for t in tibias]), 'right')['flexion_deg']
    np.testing.assert_allclose(first_pass_flexion(K, 'right'), expected, atol=1e-9)
    np.testing.assert_allclose(np.abs(expected), flexions, atol=1e-9)  # a pure rotation about X


def test_nan_pose_gives_nan():
    K = {'FEMUR': np.stack([np.eye(4), np.full((4, 4), np.nan)]), 'TIBIA': np.stack([np.eye(4)] * 2)}
    flexion = first_pass_flexion(K, 'right')
    assert np.isfinite(flexion[0]) and np.isnan(flexion[1])
