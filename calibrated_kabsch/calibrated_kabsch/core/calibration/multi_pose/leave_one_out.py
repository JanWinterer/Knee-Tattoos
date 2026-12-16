"""Leave-one-pose-out check: how well does each mode predict a calibration pose it has not seen?

For each held-out pose k: remove it from the table, compute the knee pose the estimator's first pass would
give at pose k with the smaller table's average B0, ask the mode for B0 there, and compare with the B0_k
that pose k actually has:

    rotation error     angle between predicted and actual B0_k, deg
    translation error  distance between their origins, mm (the origins sit at the knee, so this is how far
                       the knee centre would move)

The score of a mode is the mean of both errors over the held-out poses and both segments. It uses only the
calibration data, so it can choose a mode before any trial frame is seen (selectors/).

held_out:
    'inner'  only poses whose flexion lies strictly between the lowest and the highest calibration flexion,
             so no mode has to extrapolate (the design's check: predict the middle pose from the outer ones).
             With 2 poses nothing can be held out and every score is empty.
    'all'    every pose (needs at least 2); end poses then test extrapolation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.calibration.multi_pose.poses import CalibrationPoses
from calibrated_kabsch.core.rigid_transforms import rot_error_deg
from calibrated_kabsch.core.segments import SEGMENTS

HELD_OUT_CHOICES = ('inner', 'all')


@dataclass(frozen=True)
class LeaveOneOutScore:
    """Score of one mode.

    rotation_deg, translation_mm: mean prediction error over the predicted poses and both segments (NaN if
        none was predicted).
    n_predicted: number of held-out poses the mode gave a frame for.
    per_pose: ((pose index, rotation deg, translation mm), ...) per predicted pose, mean over both segments.
    """

    rotation_deg: float
    translation_mm: float
    n_predicted: int
    per_pose: tuple = ()

    def to_dict(self) -> dict:
        return {
            'rotation_deg': self.rotation_deg,
            'translation_mm': self.translation_mm,
            'n_predicted': self.n_predicted,
            'per_pose': [list(row) for row in self.per_pose],
        }


def held_out_positions(poses: CalibrationPoses, held_out: str) -> list[int]:
    """Positions in the table of the poses to hold out, one at a time."""
    if held_out not in HELD_OUT_CHOICES:
        raise ValueError(f'held_out must be one of {HELD_OUT_CHOICES}, got {held_out!r}.')
    if len(poses) < 2:
        return []
    if held_out == 'all':
        return list(range(len(poses)))
    lowest, highest = poses.flexion_deg.min(), poses.flexion_deg.max()
    return [i for i, flexion in enumerate(poses.flexion_deg) if lowest < flexion < highest]


def leave_one_out_scores(poses: CalibrationPoses, modes: dict, held_out: str = 'inner') -> dict[str, LeaveOneOutScore]:
    """Score of every mode in modes (name -> mode object)."""
    errors = {name: [] for name in modes}  # name -> [(pose index, rotation deg, translation mm)]
    for position in held_out_positions(poses, held_out):
        others = poses.subset([i for i in range(len(poses)) if i != position])
        query = others.knee_pose_with_average({seg: poses.motions[seg][position] for seg in SEGMENTS})
        for name, mode in modes.items():
            rotation, translation = [], []
            for seg in SEGMENTS:
                predicted = mode.reference_frame(seg, query, others)
                if not np.all(np.isfinite(predicted)):
                    break
                actual = poses.reference_frames[seg][position]
                rotation.append(rot_error_deg(predicted[:3, :3], actual[:3, :3]))
                translation.append(float(np.linalg.norm(predicted[:3, 3] - actual[:3, 3])) * 1000.0)
            else:  # both segments predicted
                errors[name].append(
                    (int(poses.pose_index[position]), float(np.mean(rotation)), float(np.mean(translation)))
                )
    scores = {}
    for name, rows in errors.items():
        if rows:
            rows_array = np.array([row[1:] for row in rows])
            scores[name] = LeaveOneOutScore(
                float(rows_array[:, 0].mean()), float(rows_array[:, 1].mean()), len(rows), tuple(rows)
            )
        else:
            scores[name] = LeaveOneOutScore(float('nan'), float('nan'), 0)
    return scores
