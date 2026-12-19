"""Mode 'nearest': B0_k of the calibration pose closest to the current knee pose.

Exact at the calibration poses; between them the frame jumps where the closest pose changes (halfway
between two poses for the flexion distance). When the knee pose wobbles around such a point, the frame can
flip back and forth between frames. Ties go to the pose that comes first in the table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.calibration.multi_pose.poses import CalibrationPoses


@dataclass(frozen=True)
class NearestMode:
    """distance: any distance from ../distances/."""

    distance: object
    name: str = 'nearest'

    def pose_weights(self, knee_pose: np.ndarray, poses: CalibrationPoses) -> np.ndarray:
        """(K,) 1 for the closest pose, 0 for the others."""
        weights = np.zeros(len(poses))
        weights[int(np.argmin(self.distance.between(knee_pose, poses.knee_poses)))] = 1.0
        return weights

    def reference_frame(self, segment: str, knee_pose: np.ndarray, poses: CalibrationPoses) -> np.ndarray:
        """(4, 4) B0 of the closest calibration pose."""
        closest = int(np.argmin(self.distance.between(knee_pose, poses.knee_poses)))
        return poses.reference_frames[segment][closest]
