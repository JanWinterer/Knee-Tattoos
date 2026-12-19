"""Distance by chosen clinical values, each divided by its own scale:

    d_k = sqrt( sum_j ((value_j now - value_j of pose k) / scale_j)^2 )

over the Grood-Suntay values named in scales (flexion_deg, varus_deg, ie_deg, ml_mm, ap_mm, pd_mm). A value
left out does not count. With scales {'flexion_deg': 1.0} this is the flexion distance; adding
{'ie_deg': 0.25} says that 1 deg of internal/external rotation counts as much as 4 deg of flexion. The
result is in 'scale units' (1 = one scale step). Every scale is a setting chosen by the user.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from calibrated_kabsch.core import knee_angles


@dataclass(frozen=True)
class WeightedDofDistance:
    """side: 'right' or 'left'. scales: clinical value name -> scale (> 0), in that value's units."""

    side: str
    scales: dict = field(default_factory=lambda: {'flexion_deg': 1.0})
    name: str = 'weighted_dof'
    units: str = 'scale units'

    def __post_init__(self) -> None:
        if not self.scales:
            raise ValueError('weighted_dof needs at least one scale.')
        for value_name, scale in self.scales.items():
            if value_name not in knee_angles.DOF:
                raise ValueError(f'weighted_dof scale for unknown value {value_name!r}; allowed: {knee_angles.DOF}.')
            if not isinstance(scale, (int, float)) or isinstance(scale, bool) or scale <= 0:
                raise ValueError(f'weighted_dof scale for {value_name} must be a number above 0, got {scale!r}.')

    def between(self, knee_pose: np.ndarray, calibration_knee_poses: np.ndarray) -> np.ndarray:
        """(K,) weighted distance between knee_pose (4, 4) and each of (K, 4, 4) poses, in scale units."""
        values_now = knee_angles.decompose(knee_pose, self.side)
        values_poses = knee_angles.decompose(calibration_knee_poses, self.side)
        squared = np.zeros(len(calibration_knee_poses))
        for value_name, scale in self.scales.items():
            now = float(np.asarray(values_now[value_name]).reshape(-1)[0])
            squared += ((np.asarray(values_poses[value_name], float) - now) / scale) ** 2
        return np.sqrt(squared)
