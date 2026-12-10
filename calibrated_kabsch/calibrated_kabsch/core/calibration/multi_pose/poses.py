"""CalibrationPoses: the table of calibration poses that every mode reads.

For each calibration pose k and segment:

    M_k   = motion of the segment's tattoos from the reference snapshot P0 to pose k (Kabsch)
    B_k   = bone frame at pose k (oracle: ground truth; later: landmark touches)
    B0_k  = inv(M_k) @ B_k      the bone frame as seen from pose k, in P0's coordinates

Without skin artefact every B0_k is the same. How they differ is the part of the skin artefact that moves
all of a segment's tattoos together, at that pose.

Each pose also gets a knee pose T_k (tibia in femur coordinates) and its flexion. These are computed the way
the estimator computes its first pass on a new frame, with the average B0 of the table:

    T_k = inv(M_k[FEMUR] @ avg B0[FEMUR]) @ (M_k[TIBIA] @ avg B0[TIBIA])

so that "how close is this frame to pose k" compares an estimate with an estimate of the same kind, both
carrying the same bias of the average B0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import inv_T, mean_pose
from calibrated_kabsch.core.segments import SEGMENTS


@dataclass(frozen=True)
class CalibrationPoses:
    """K calibration poses.

    side: 'right' or 'left' (for the flexion of the knee poses).
    motions: segment -> (K, 4, 4) M_k.
    reference_frames: segment -> (K, 4, 4) B0_k.
    knee_poses: (K, 4, 4) T_k, see the module docstring.
    flexion_deg: (K,) flexion of each T_k, deg.
    pose_index: (K,) index of each pose in the full table (a subset keeps the original numbers).
    labels: (K,) names of the poses, for reports.
    """
    side: str
    motions: dict
    reference_frames: dict
    knee_poses: np.ndarray
    flexion_deg: np.ndarray
    pose_index: np.ndarray
    labels: tuple

    def __len__(self) -> int:
        return len(self.pose_index)

    def average_reference_frame(self, segment: str) -> np.ndarray:
        """(4, 4) average of the segment's B0_k (rotation mean and mean translation)."""
        return mean_pose(self.reference_frames[segment])

    def subset(self, keep: np.ndarray | list[int]) -> CalibrationPoses:
        """The table with only the poses at positions keep (0-based positions in this table). The knee poses
        are computed again with the average B0 of the subset, as the estimator would."""
        keep = np.asarray(keep, dtype=int)
        return poses_from_reference_frames({seg: self.motions[seg][keep] for seg in SEGMENTS},
                                           {seg: self.reference_frames[seg][keep] for seg in SEGMENTS},
                                           self.side, tuple(self.labels[i] for i in keep), self.pose_index[keep])

    def knee_pose_with_average(self, motions: dict) -> np.ndarray:
        """(4, 4) knee pose the estimator's first pass gives for segment motions {segment: (4, 4) M}, using
        this table's average B0."""
        femur = motions['FEMUR'] @ self.average_reference_frame('FEMUR')
        tibia = motions['TIBIA'] @ self.average_reference_frame('TIBIA')
        return inv_T(femur) @ tibia


def poses_from_reference_frames(motions: dict, reference_frames: dict, side: str, labels: tuple,
                                pose_index: np.ndarray | None = None) -> CalibrationPoses:
    """The table from M_k and B0_k per segment ((K, 4, 4) each); computes the knee poses and flexions."""
    n_poses = len(motions['FEMUR'])
    average = {seg: mean_pose(reference_frames[seg]) for seg in SEGMENTS}
    knee_poses = inv_T(motions['FEMUR'] @ average['FEMUR']) @ (motions['TIBIA'] @ average['TIBIA'])
    flexion_deg = np.asarray(knee_angles.decompose(knee_poses, side)['flexion_deg'], dtype=float)
    return CalibrationPoses(side=side, motions={seg: np.asarray(motions[seg], float) for seg in SEGMENTS},
                            reference_frames={seg: np.asarray(reference_frames[seg], float) for seg in SEGMENTS},
                            knee_poses=knee_poses, flexion_deg=flexion_deg,
                            pose_index=np.arange(n_poses) if pose_index is None else np.asarray(pose_index, int),
                            labels=tuple(labels))


def build_poses(motions: dict, bone_frames: dict, side: str, labels: tuple) -> CalibrationPoses:
    """The table from M_k and B_k per segment ((K, 4, 4) each): B0_k = inv(M_k) @ B_k."""
    reference_frames = {seg: inv_T(np.asarray(motions[seg], float)) @ np.asarray(bone_frames[seg], float)
                        for seg in SEGMENTS}
    return poses_from_reference_frames(motions, reference_frames, side, labels)
