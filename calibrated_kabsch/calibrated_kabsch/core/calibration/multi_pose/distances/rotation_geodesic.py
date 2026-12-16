"""Distance by the rotation between the two knee poses (geodesic distance on rotations), deg.

    E_k = inv(T_k) @ T        the relative transform from calibration pose k to the current pose
    d_k = angle of E_k's rotation = arccos((trace(R_E) - 1) / 2)

Flexion, varus/valgus and internal/external rotation count together, by the single angle that turns one
knee orientation into the other. Translations are ignored. The angle is the same whichever frame it is
measured in (the distance is bi-invariant).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class RotationGeodesicDistance:
    name: str = 'rotation_geodesic'
    units: str = 'deg'

    def between(self, knee_pose: np.ndarray, calibration_knee_poses: np.ndarray) -> np.ndarray:
        """(K,) rotation angle in deg between knee_pose (4, 4) and each of (K, 4, 4) poses."""
        # R_k^T @ R for every k: the rotation from pose k's orientation to the current one
        relative = np.einsum('kji,jl->kil', calibration_knee_poses[:, :3, :3], knee_pose[:3, :3])
        return np.degrees(Rotation.from_matrix(relative).magnitude())
