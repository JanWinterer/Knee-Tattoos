"""Where the holds come from (M11): the HoldSource protocol and the simulator source.

A hold source gives the base calibration (P0 and B0 at the reference hold) and the holds (core/correction/holds.py)
of one patient. SimulatorHoldSource reads a holds shard: its calib_poses are the holds (the first is the reference
hold), the true bone poses are the measured ones and the nominal flexion of a hold is its mean true flexion. Both
come from ground truth, so everything calibrated with it is CALIB_ORACLE and TRACKING-ONLY.

reference_calibration (moved here from learning/targets.py, unchanged) is the oracle calibration on a trial's
reference hold: the training targets of the correction and the simulator hold source use the same one.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration import Calibration, calibrate_oracle, median_snapshot
from calibrated_kabsch.core.correction.holds import Hold
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.segments import SegmentMap
from calibrated_kabsch.data.trial import Trial

POINTS = ('tracked', 'true')
SIMULATOR_SOURCE = 'simulator: true bone poses (CALIB_ORACLE)'


class HoldSource(Protocol):
    """One patient's holds and the calibration at the reference hold, in the same coordinates as the trial."""

    side: str
    segment_map: SegmentMap

    def calibration(self) -> Calibration: ...

    def holds(self) -> list[Hold]: ...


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


class SimulatorHoldSource:
    """The holds of a holds shard (module docstring); trial: the shard as a Trial (dataset.trial_from_shard)."""

    def __init__(self, trial: Trial):
        if trial.truth is None or not trial.calib_poses:
            raise ValueError(f'{trial.name!r}: a simulator hold source needs truth and calib_poses (a holds shard)')
        self.trial = trial
        self.side = trial.side
        self.segment_map = trial.segment_map

    def calibration(self) -> Calibration:
        """The oracle calibration on the reference hold (tracked points), as the training targets use."""
        return reference_calibration(self.trial)

    def holds(self) -> list[Hold]:
        t, truth = self.trial, self.trial.truth
        T_true = inv_T(truth.B_F) @ truth.B_T
        flexion = np.asarray(knee_angles.decompose(T_true, t.side)['flexion_deg'])
        out = []
        for index, frames in enumerate(t.calib_poses):
            frames = [int(f) for f in frames]
            out.append(
                Hold(
                    index=index,
                    frames=tuple(frames),
                    nominal_flexion_deg=float(flexion[frames].mean()),
                    markers=tuple(dict(t.markers.get(f, {})) for f in frames),
                    bone={'FEMUR': truth.B_F[frames], 'TIBIA': truth.B_T[frames]},
                    source=SIMULATOR_SOURCE,
                    oracle=True,
                )
            )
        return out
