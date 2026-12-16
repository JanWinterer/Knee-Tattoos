"""Mode 'avg' (B-avg): the average of all B0_k (rotation mean and mean translation), for every frame.

It does not follow how the skin artefact changes with the pose, but it spreads the error over all
calibration poses instead of making it zero at one and large at the others.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.calibration.multi_pose.poses import CalibrationPoses


@dataclass(frozen=True)
class AverageMode:
    name: str = 'avg'

    def pose_weights(self, knee_pose: np.ndarray, poses: CalibrationPoses) -> np.ndarray:
        """(K,) the same weight for every pose."""
        return np.full(len(poses), 1.0 / len(poses))

    def reference_frame(self, segment: str, knee_pose: np.ndarray, poses: CalibrationPoses) -> np.ndarray:
        """(4, 4) average B0 of the segment; knee_pose is not used."""
        return poses.average_reference_frame(segment)
