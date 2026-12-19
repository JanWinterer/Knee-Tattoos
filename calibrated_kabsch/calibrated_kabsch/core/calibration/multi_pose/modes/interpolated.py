"""Mode 'interp' (B-interp): B0 interpolated over knee flexion between the two neighbouring calibration poses.

The poses are put in order of flexion. For the current flexion the two poses on either side are found and
B0 is interpolated between their B0_k: Slerp for the rotation, a straight line for the translation (the
bone frames have their origin at the knee, so that is interpolation of the knee origin). Below the lowest
or above the highest calibration flexion the end pose's B0 is used (no extrapolation). Poses at the same
flexion are averaged first.

It needs an order, so it always uses flexion; the other distances have no order. With a general distance
the 'weighted' mode does the same job.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration.multi_pose.poses import CalibrationPoses
from calibrated_kabsch.core.rigid_transforms import interpolate_pose, mean_pose

# calibration flexions closer than this (deg) count as the same flexion and are averaged
SAME_FLEXION_DEG = 1e-6


@dataclass(frozen=True)
class InterpolatedMode:
    name: str = 'interp'

    def pose_weights(self, knee_pose: np.ndarray, poses: CalibrationPoses) -> np.ndarray:
        """(K,) share of each pose in the interpolation: 1 - fraction for the pose below the current flexion,
        fraction for the one above, shared equally by poses at the same flexion. It says which poses are
        used and how much; the B0 itself comes from Slerp, not from a weighted mean."""
        flexion_now = float(np.asarray(knee_angles.decompose(knee_pose, poses.side)['flexion_deg']).reshape(-1)[0])
        flexions = np.unique(poses.flexion_deg)  # sorted; poses closer than SAME_FLEXION_DEG count as one
        groups = [flexions[0]] + [f for previous, f in itertools.pairwise(flexions) if f - previous > SAME_FLEXION_DEG]
        groups = np.array(groups)
        shares = np.zeros(len(groups))
        if flexion_now <= groups[0]:
            shares[0] = 1.0
        elif flexion_now >= groups[-1]:
            shares[-1] = 1.0
        else:
            upper = int(np.searchsorted(groups, flexion_now))
            fraction = (flexion_now - groups[upper - 1]) / (groups[upper] - groups[upper - 1])
            shares[upper - 1], shares[upper] = 1.0 - fraction, fraction
        group_of_pose = np.array([int(np.argmin(np.abs(groups - f))) for f in poses.flexion_deg])
        members = np.bincount(group_of_pose, minlength=len(groups))
        return shares[group_of_pose] / members[group_of_pose]

    def reference_frame(self, segment: str, knee_pose: np.ndarray, poses: CalibrationPoses) -> np.ndarray:
        """(4, 4) B0 interpolated at the flexion of knee_pose."""
        flexion_now = float(np.asarray(knee_angles.decompose(knee_pose, poses.side)['flexion_deg']).reshape(-1)[0])
        flexions, frames = flexion_table(poses.flexion_deg, poses.reference_frames[segment])
        if flexion_now <= flexions[0]:
            return frames[0]
        if flexion_now >= flexions[-1]:
            return frames[-1]
        upper = int(np.searchsorted(flexions, flexion_now))  # first calibration flexion above the current one
        fraction = (flexion_now - flexions[upper - 1]) / (flexions[upper] - flexions[upper - 1])
        return interpolate_pose(frames[upper - 1], frames[upper], fraction)


def flexion_table(flexion_deg: np.ndarray, reference_frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calibration flexions in increasing order with their B0, poses at the same flexion averaged.

    Args:
        flexion_deg: (K,) flexion of each pose, deg.
        reference_frames: (K, 4, 4) B0 of each pose.

    Returns:
        (flexions (G,), frames (G, 4, 4)) with G <= K distinct flexions.
    """
    order = np.argsort(flexion_deg, kind='stable')
    flexions, frames = [], []
    group = [order[0]]
    for index in order[1:]:
        if flexion_deg[index] - flexion_deg[group[0]] <= SAME_FLEXION_DEG:
            group.append(index)
            continue
        flexions.append(float(np.mean(flexion_deg[group])))
        frames.append(mean_pose(reference_frames[group]))
        group = [index]
    flexions.append(float(np.mean(flexion_deg[group])))
    frames.append(mean_pose(reference_frames[group]))
    return np.array(flexions), np.stack(frames)
