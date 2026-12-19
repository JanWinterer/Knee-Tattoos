"""Mode 'weighted': a weighted average of all B0_k, weights falling with the distance to each pose.

    w = kernel.weights(distance.between(knee pose, calibration knee poses))
    B0 = weighted rotation mean and weighted mean translation of the B0_k

Smooth between poses and uses every pose, so noise in one calibration pose is partly averaged out. With a
Gaussian kernel the bandwidth moves it between 'nearest' (small) and 'avg' (large).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.calibration.multi_pose.poses import CalibrationPoses
from calibrated_kabsch.core.rigid_transforms import mean_pose


@dataclass(frozen=True)
class WeightedMode:
    """distance: any distance from ../distances/. kernel: any kernel from ../kernels/."""

    distance: object
    kernel: object
    name: str = 'weighted'

    def pose_weights(self, knee_pose: np.ndarray, poses: CalibrationPoses) -> np.ndarray:
        """(K,) weight of each calibration pose for this knee pose (sum 1)."""
        return self.kernel.weights(self.distance.between(knee_pose, poses.knee_poses))

    def reference_frame(self, segment: str, knee_pose: np.ndarray, poses: CalibrationPoses) -> np.ndarray:
        """(4, 4) weighted average B0."""
        return mean_pose(poses.reference_frames[segment], self.pose_weights(knee_pose, poses))
