"""Distance by how far points fixed to the tibia lie apart in the two knee poses, rms, mm.

Rotation (rad) and translation (m) cannot be added directly; they need a length scale. This distance takes
it from geometry: for points p_i fixed in the tibia frame, compare where the current knee pose T and the
calibration knee pose T_k put them in femur coordinates:

    d_k^2 = (1/N) sum_i |T p_i - T_k p_i|^2
          = |(R_E - I) c + t_E|^2 + trace((R_E - I)^T (R_E - I) C)

with E_k = inv(T_k) @ T = (R_E, t_E), c the centroid and C the covariance of the points. Points near the knee
make the distance mostly a translation distance, points far from it mostly a rotation distance.

The points are a setting. The configuration (../config.py) uses the shank tattoos' calibration positions,
expressed in the tibia frame: the distance then says how differently the shank tattoos sit relative to the
femur in the two poses.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from calibrated_kabsch.core.rigid_transforms import apply_T


@dataclass(frozen=True)
class PointDisplacementDistance:
    """points_m: (N, 3) points in the tibia frame, metres (N >= 1)."""
    points_m: np.ndarray = field(compare=False)
    name: str = 'point_displacement'
    units: str = 'mm'

    def __post_init__(self) -> None:
        points = np.asarray(self.points_m, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError(f'point_displacement needs (N, 3) points with N >= 1, got shape {points.shape}.')

    def between(self, knee_pose: np.ndarray, calibration_knee_poses: np.ndarray) -> np.ndarray:
        """(K,) rms displacement in mm of the points between knee_pose (4, 4) and each of (K, 4, 4) poses."""
        points_now = apply_T(knee_pose, self.points_m)                                     # (N, 3)
        points_poses = np.einsum('kij,nj->kni', calibration_knee_poses[:, :3, :3], self.points_m) \
            + calibration_knee_poses[:, None, :3, 3]                                        # (K, N, 3)
        squared_m2 = np.sum((points_poses - points_now) ** 2, axis=2)                      # (K, N)
        return np.sqrt(squared_m2.mean(axis=1)) * 1000.0
