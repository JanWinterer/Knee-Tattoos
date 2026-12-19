"""MultiPoseCalibration: a Calibration whose bone frame B0 depends on the current knee pose.

The estimator asks it twice per frame (core/estimate.py):

    reference(seg)                 -> (P0, average B0)        first pass: a knee pose to look up with
    reference(seg, knee_pose=T)    -> (P0, B0 for that pose)  second pass: the active mode's answer

P0 is the same in both passes (the reference pose's snapshot), so the tattoo fit is not repeated; only the
bone frame changes. The base class fields hold P0 and the average B0, so code that reads calib.B0 directly
gets B-avg.

It keeps every mode built from its configuration plus the leave-one-pose-out score of each, and which one
is active. with_config and with_mode give a copy with other settings or another mode object, without
calibrating again, so variants can be compared on exactly the same calibration.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration.base import Calibration
from calibrated_kabsch.core.calibration.multi_pose.config import AUTO, BuildContext, MultiPoseConfig
from calibrated_kabsch.core.calibration.multi_pose.distances import FlexionDistance
from calibrated_kabsch.core.calibration.multi_pose.leave_one_out import LeaveOneOutScore, leave_one_out_scores
from calibrated_kabsch.core.calibration.multi_pose.poses import CalibrationPoses, poses_from_reference_frames
from calibrated_kabsch.core.segments import SEGMENTS


@dataclass
class MultiPoseCalibration(Calibration):
    """Calibration from several poses.

    poses: the table (poses.py).
    config: the settings the modes were built from.
    context: what building the modes needed (side, tibia points for point_displacement).
    modes: mode name -> mode object (every mode, plus any added with with_mode).
    mode_name: the active mode ('auto' resolved to the selector's choice).
    loo_scores: mode name -> LeaveOneOutScore.
    pose_frames: frames each calibration pose was taken from (for reports).
    """

    poses: CalibrationPoses | None = None
    config: MultiPoseConfig = field(default_factory=MultiPoseConfig)
    context: BuildContext | None = None
    modes: dict = field(default_factory=dict)
    mode_name: str = 'avg'
    loo_scores: dict = field(default_factory=dict)
    pose_frames: tuple = ()

    @property
    def depends_on_pose(self) -> bool:
        return True

    @property
    def active_mode(self):
        return self.modes[self.mode_name]

    @property
    def label(self) -> str:
        chosen = f'auto -> {self.mode_name}' if self.config.mode == AUTO else self.mode_name
        return f'{super().label} · multi-pose calibration, {len(self.poses)} poses, mode {chosen}'

    def reference(self, seg: str, knee_pose: np.ndarray | None = None) -> tuple[dict[int, np.ndarray], np.ndarray]:
        """(P0, B0) of one segment: the average B0 without a knee pose, else the active mode's B0 for it."""
        if knee_pose is None:
            return self.P0[seg], self.B0[seg]
        return self.P0[seg], self.active_mode.reference_frame(seg, knee_pose, self.poses)

    def describe(self, knee_pose: np.ndarray) -> dict:
        """Where the knee pose is relative to the calibration poses, by flexion (for the results table).

        Returns:
            nearest_calibration_pose: index of the calibration pose with the closest flexion.
            flexion_to_nearest_pose_deg: |flexion difference| to it, deg.
            outside_calibrated_flexion: True below the lowest or above the highest calibration flexion.
        """
        differences = FlexionDistance(self.side).between(knee_pose, self.poses.knee_poses)
        closest = int(np.argmin(differences))
        flexion_now = float(np.asarray(knee_angles.decompose(knee_pose, self.side)['flexion_deg']).reshape(-1)[0])
        return {
            'nearest_calibration_pose': int(self.poses.pose_index[closest]),
            'flexion_to_nearest_pose_deg': float(differences[closest]),
            'outside_calibrated_flexion': bool(
                flexion_now < self.poses.flexion_deg.min() or flexion_now > self.poses.flexion_deg.max()
            ),
        }

    def with_config(self, config: MultiPoseConfig) -> MultiPoseCalibration:
        """A copy with modes, scores and the active mode rebuilt from another configuration. The poses are
        kept, so no calibration is repeated. The reference pose cannot change this way (P0 would change)."""
        if config.reference_pose != self.config.reference_pose:
            raise ValueError('with_config cannot change reference_pose; calibrate again for another P0.')
        modes, mode_name, scores = choose_mode(config, self.context, self.poses)
        return dataclasses.replace(self, config=config, modes=modes, mode_name=mode_name, loo_scores=scores)

    def with_mode(self, mode, name: str | None = None) -> MultiPoseCalibration:
        """A copy whose active mode is the given object (any object with reference_frame(seg, knee_pose,
        poses)), stored under name (default: mode.name). Its leave-one-pose-out score is added."""
        name = name or mode.name
        modes = {**self.modes, name: mode}
        scores = {**self.loo_scores, **leave_one_out_scores(self.poses, {name: mode}, self.config.loo_held_out)}
        return dataclasses.replace(self, modes=modes, mode_name=name, loo_scores=scores)

    def to_dict(self) -> dict:
        data = super().to_dict()
        data['multi_pose'] = {
            'config': self.config.to_dict(),
            'mode_name': self.mode_name,
            'labels': list(self.poses.labels),
            'pose_frames': [list(map(int, frames)) for frames in self.pose_frames],
            'flexion_deg': self.poses.flexion_deg.tolist(),
            'motions': {seg: self.poses.motions[seg].tolist() for seg in SEGMENTS},
            'reference_frames': {seg: self.poses.reference_frames[seg].tolist() for seg in SEGMENTS},
            'tibia_points_m': np.asarray(self.context.tibia_points_m).tolist(),
            'loo_scores': {name: score.to_dict() for name, score in self.loo_scores.items()},
        }
        return data


def choose_mode(
    config: MultiPoseConfig, context: BuildContext, poses: CalibrationPoses
) -> tuple[dict, str, dict[str, LeaveOneOutScore]]:
    """Every mode of the configuration, the active mode's name, and every mode's leave-one-pose-out score."""
    modes = config.build_modes(context)
    scores = leave_one_out_scores(poses, modes, config.loo_held_out)
    mode_name = config.build_selector().choose(scores) if config.mode == AUTO else config.mode
    return modes, mode_name, scores


def load_multi_pose(path: str | Path) -> MultiPoseCalibration:
    """Read a multi-pose calibration written by core.calibration.save. Modes and scores are rebuilt from the
    saved configuration and table (the saved scores are for reading only)."""
    data = json.loads(Path(path).read_text())
    if 'multi_pose' not in data:
        raise ValueError(f'{path} is not a multi-pose calibration.')
    stored = data['multi_pose']
    config = MultiPoseConfig.from_dict(stored['config'])
    poses = poses_from_reference_frames(
        {seg: np.array(stored['motions'][seg]) for seg in SEGMENTS},
        {seg: np.array(stored['reference_frames'][seg]) for seg in SEGMENTS},
        data['side'],
        tuple(stored['labels']),
    )
    context = BuildContext(side=data['side'], tibia_points_m=np.array(stored['tibia_points_m']))
    modes, mode_name, scores = choose_mode(config, context, poses)
    return MultiPoseCalibration(
        P0={seg: {int(mid): np.array(p) for mid, p in pts.items()} for seg, pts in data['P0'].items()},
        B0={seg: np.array(B) for seg, B in data['B0'].items()},
        frame_source=data['frame_source'],
        side=data['side'],
        calib_frame=int(data['calib_frame']),
        method=data.get('method', 'multi_pose'),
        poses=poses,
        config=config,
        context=context,
        modes=modes,
        mode_name=stored['mode_name'] if stored.get('mode_name') in modes else mode_name,
        loo_scores=scores,
        pose_frames=tuple(tuple(frames) for frames in stored.get('pose_frames', [])),
    )
