"""Training targets of the learned correction (MASTER_PLAN 1): y = se3_log(inv(K) @ B_true), per frame and segment.

K is the Kabsch bone pose of core/estimate.py (B = M @ B0) under the oracle calibration on the reference hold:
P0 is the median tattoo position over the calibration trial's calib_frames, B0 the true bone frame at the
first of them (as pipeline.oracle_from_trial). A trial calibrates on itself by default; a motion shard
calibrates on its body's holds shard, whose calib_frames are the reference hold (same tattoos, same camera).

points: 'tracked' takes trial.markers (what the camera reports), 'true' the true tattoo centres (truth.points).
y per segment is (P, 6): rotation vector (rad), then translation part (m) (core/correction/se3.py), so
K @ se3_exp(y) is the true bone frame. A frame the estimator cannot fit gets NaN and its status.

Uses ground truth, so it lives in learning/. Calibration is the oracle: results are TRACKING-ONLY.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.calibration import Calibration, calibrate_oracle, median_snapshot
from calibrated_kabsch.core.correction.se3 import se3_log
from calibrated_kabsch.core.estimate import EstimatorConfig, estimate_frame
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.learning.features import first_pass_flexion

POINTS = ('tracked', 'true')
COMPONENTS = ('rx', 'ry', 'rz', 'tx', 'ty', 'tz')  # y: rotation vector (rad), translation part (m)


@dataclass(frozen=True)
class Targets:
    """Targets of one trial. Every array has one row per entry of frames."""

    frames: list[int]
    status: list[str]  # estimator status per frame ('OK' or why it failed)
    K: dict[str, np.ndarray]  # segment -> (P, 4, 4) Kabsch bone pose, NaN where the frame failed
    B_true: dict[str, np.ndarray]  # segment -> (P, 4, 4) true bone frame
    y: dict[str, np.ndarray]  # segment -> (P, 6) target, NaN where the frame failed
    side: str
    rms_mm: dict[str, np.ndarray] | None = None  # segment -> (P,) Kabsch fit rms residual (mm), NaN where it failed

    @property
    def T_FT(self) -> np.ndarray:
        """(P, 4, 4) the plain Kabsch knee pose inv(K_femur) @ K_tibia (the estimator's output)."""
        return inv_T(self.K['FEMUR']) @ self.K['TIBIA']

    @property
    def flexion_deg(self) -> np.ndarray:
        """(P,) plain Kabsch flexion, the first-pass flexion a correction can be evaluated at."""
        return first_pass_flexion(self.K, self.side)


def point_set(trial: Trial, points: str) -> dict:
    """{frame: {id: (3,)}}: trial.markers ('tracked') or every true tattoo centre ('true')."""
    if points == 'tracked':
        return trial.markers
    if points == 'true':
        if trial.truth is None or trial.truth.points is None:
            raise ValueError(f'trial {trial.name!r} has no true tattoo positions')
        return {frame: dict(trial.truth.points.get(frame, {})) for frame in trial.frames}
    raise ValueError(f'points {points!r}, expected one of {POINTS}')


def reference_calibration(trial: Trial, points: str = 'tracked') -> Calibration:
    """Oracle calibration on trial's reference hold (its calib_frames): P0 the median over those frames, B0 the
    true bone frames at the first one. A recorded snapshot (trial.calib_snapshot) is used for tracked points."""
    if trial.truth is None:
        raise ValueError(f'targets need truth; trial {trial.name!r} has none')
    f0 = trial.calib_frames[0]
    snapshot = trial.calib_snapshot if points == 'tracked' else None
    if snapshot is None:
        snapshot = median_snapshot(point_set(trial, points), trial.calib_frames)
    return calibrate_oracle(snapshot, trial.segment_map, trial.truth.B_F[f0], trial.truth.B_T[f0], trial.side, f0)


def trial_targets(
    trial: Trial,
    calibration_trial: Trial | None = None,
    points: str = 'tracked',
    config: EstimatorConfig | None = None,
) -> Targets:
    """Targets of every frame of trial, calibrated on calibration_trial's reference hold (default: trial).

    Args:
        trial: a trial with truth (bone frames, and tattoo centres for points='true').
        calibration_trial: same body, tattoos and camera, e.g. the body's holds shard; None uses trial.
        points: 'tracked' or 'true', for the calibration and for every frame.
        config: the estimator settings; None is the plain Kabsch fit.
    """
    config = config if config is not None else EstimatorConfig()
    source = calibration_trial if calibration_trial is not None else trial
    if source.side != trial.side:
        raise ValueError(
            f'calibration trial {source.name!r} is a {source.side} knee, {trial.name!r} a {trial.side} one'
        )
    if trial.truth is None:
        raise ValueError(f'targets need truth; trial {trial.name!r} has none')
    calib = reference_calibration(source, points)
    frames = trial.frames
    observed = point_set(trial, points)
    results = [estimate_frame(observed.get(frame, {}), trial.segment_map, calib, config) for frame in frames]
    status = [r.status for r in results]
    failed = np.array([s != 'OK' for s in status])
    true = {'FEMUR': trial.truth.B_F[frames], 'TIBIA': trial.truth.B_T[frames]}
    K, y, rms = {}, {}, {}
    for seg in SEGMENTS:
        rms[seg] = np.array([r.rms_mm[seg] for r in results], dtype=float)
        K[seg] = np.stack([r.B[seg] for r in results]) if results else np.zeros((0, 4, 4))
        K[seg][failed] = np.nan  # a failed frame: no pose, even if this segment's fit worked
        y[seg] = se3_log(inv_T(K[seg]) @ true[seg])
    return Targets(frames=list(frames), status=status, K=K, B_true=true, y=y, side=trial.side, rms_mm=rms)
