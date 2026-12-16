"""Distance by knee flexion only: |flexion now - flexion of pose k|, deg (Grood-Suntay flexion).

Ignores varus, internal/external rotation and all translations: two poses at the same flexion are at
distance 0 even when one of them is under a rotation stress. That fits a skin artefact that follows
flexion (and joint angles linked to it) but not the stress.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core import knee_angles


@dataclass(frozen=True)
class FlexionDistance:
    """side: 'right' or 'left', for the Grood-Suntay signs."""

    side: str
    name: str = 'flexion'
    units: str = 'deg'

    def between(self, knee_pose: np.ndarray, calibration_knee_poses: np.ndarray) -> np.ndarray:
        """(K,) |flexion difference| in deg between knee_pose (4, 4) and each of (K, 4, 4) poses."""
        flexion_now = knee_angles.decompose(knee_pose, self.side)['flexion_deg']
        flexion_poses = knee_angles.decompose(calibration_knee_poses, self.side)['flexion_deg']
        return np.abs(np.asarray(flexion_poses, float) - float(np.asarray(flexion_now).reshape(-1)[0]))
