"""Training targets of the learned correction: y = se3_log(inv(K) @ B_true), per frame and segment, and the errors
of a knee pose against the truth.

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
from functools import cached_property

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.correction.hip import KneeHipBand, hip_flexion
from calibrated_kabsch.core.correction.se3 import se3_log
from calibrated_kabsch.core.estimate import EstimatorConfig, estimate_frame
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.holds import point_set, reference_calibration
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.learning.features import first_pass_flexion

DOFS = ('flexion_deg', 'varus_deg')  # the DOFs every results table reports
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
    femur_reference: np.ndarray | None = None  # (4, 4) the femur of the reference hold, where the hip flexion is 0

    @property
    def T_FT(self) -> np.ndarray:
        """(P, 4, 4) the plain Kabsch knee pose inv(K_femur) @ K_tibia (the estimator's output)."""
        return inv_T(self.K['FEMUR']) @ self.K['TIBIA']

    @cached_property
    def flexion_deg(self) -> np.ndarray:
        """(P,) plain Kabsch flexion, the first-pass flexion a correction can be evaluated at."""
        return first_pass_flexion(self.K, self.side)

    @cached_property
    def knee_hip_deg(self) -> np.ndarray:
        """(P, 2) first-pass knee and hip flexion, both from the plain Kabsch poses."""
        return np.column_stack([self.flexion_deg, hip_flexion(self.K['FEMUR'], self.femur_reference)])

    @cached_property
    def true_hip_deg(self) -> np.ndarray:
        return hip_flexion(self.B_true['FEMUR'], self.femur_reference)

    @cached_property
    def true_angles(self) -> dict[str, np.ndarray]:
        """DOF -> (P,) true clinical value (deg, mm)."""
        true = knee_angles.decompose(inv_T(self.B_true['FEMUR']) @ self.B_true['TIBIA'], self.side)
        return {dof: np.asarray(true[dof], dtype=float) for dof in knee_angles.DOF}


def ok_rows(targets: Targets) -> np.ndarray:
    """(P,) True where the frame was fitted and its flexion and targets are finite."""
    finite = np.isfinite(targets.flexion_deg)
    for seg in SEGMENTS:
        finite &= np.isfinite(targets.y[seg]).all(axis=1)
    return finite & np.array([s == 'OK' for s in targets.status])


def knee_errors(T_FT: np.ndarray, targets: Targets) -> dict[str, np.ndarray]:
    """DOF -> (P,) estimated minus true value (deg, mm) of these knee poses (P, 4, 4)."""
    est = knee_angles.decompose(T_FT, targets.side)
    return {dof: np.asarray(est[dof]) - targets.true_angles[dof] for dof in knee_angles.DOF}


def inputs_for(model, targets: Targets) -> np.ndarray:
    """The first-pass angles this correction is a function of: knee (P,), or knee and hip (P, 2)."""
    return targets.knee_hip_deg if isinstance(model.band, KneeHipBand) else targets.flexion_deg


def corrected_knee(model, targets: Targets) -> np.ndarray:
    """(P, 4, 4) knee pose from the corrected bone poses K @ se3_exp(prediction at the first-pass angles)."""
    B = model.correct(targets.K, inputs_for(model, targets))
    return inv_T(B['FEMUR']) @ B['TIBIA']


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
    femur = calib.reference('FEMUR')[1]
    return Targets(list(frames), status, K, true, y, trial.side, rms, femur)
