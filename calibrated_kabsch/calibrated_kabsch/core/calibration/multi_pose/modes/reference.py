"""Mode 'reference': B0 of one chosen calibration pose, for every frame.

With the reference pose of the calibration (the one P0 comes from) this is the single-pose calibration A,
computed inside the multi-pose machinery, so A and the other modes can be compared on the same data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.calibration.multi_pose.poses import CalibrationPoses


@dataclass(frozen=True)
class ReferenceMode:
    """pose_index: index of the pose in the full calibration table."""

    pose_index: int = 0
    name: str = 'reference'

    def pose_weights(self, knee_pose: np.ndarray, poses: CalibrationPoses) -> np.ndarray:
        """(K,) 1 for the chosen pose, 0 for the others (all 0 if the table does not contain it)."""
        return (poses.pose_index == self.pose_index).astype(float)

    def reference_frame(self, segment: str, knee_pose: np.ndarray, poses: CalibrationPoses) -> np.ndarray:
        """(4, 4) B0 of the chosen pose; NaN if the table does not contain it."""
        positions = np.flatnonzero(poses.pose_index == self.pose_index)
        if len(positions) == 0:
            return np.full((4, 4), np.nan)
        return poses.reference_frames[segment][positions[0]]
