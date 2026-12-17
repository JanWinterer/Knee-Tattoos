"""Regression cases: today's oracle and multi-pose runs on two stand-in trials, rebuilt from scratch.

The cases mirror calibrated_kabsch/scripts/compare_multi_pose.py on the stand-in body (no SKEL models):
    holds         calibration_holds motion (0/30/60/90 deg), the calibration trial of the multi-pose runs
    exam          exam motion, hip flexing by half the knee flexion
    exam_fixed_hip exam motion, hip still
Each 6-DOF npz is made like scripts/make_skel6dof.py does (augment_to_6dof, then the default STA field,
seed 0) and turned into a dense skin-vertex trial (data/skel.dense_trial, 12 markers per segment).

Runs per evaluation trial: 'oracle' (single pose, calibrated on the trial itself) and 'multi_pose_interp'
(multi_pose_oracle, mode interp, calibrated on the holds trial). The reference estimates.csv of every run
lives in data/<trial>/<run>/estimates.csv, recorded by record.py on the Mac before any code change.

Labels: synthetic stand-in body, ASSUMED STA amplitudes, TRACKING-ONLY (oracle calibration).
"""

from __future__ import annotations

import dataclasses
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from calibrated_kabsch import pipeline
from calibrated_kabsch.core.calibration.multi_pose import MultiPoseConfig
from calibrated_kabsch.data import io
from calibrated_kabsch.data.skel import dense_trial
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim import motion_presets, sta_field
from calibrated_kabsch.sim.skel6dof import augment_to_6dof, save_npz
from calibrated_kabsch.sim.standin import make_standin_npz

DATA = Path(__file__).resolve().parent / 'data'
SIDE = 'right'
N_PER_SEGMENT = 12
STA_CONFIG = REPO / 'configs' / 'sta_default.json'

MOTIONS = {
    'holds': motion_presets.calibration_holds,
    'exam': motion_presets.exam,
    'exam_fixed_hip': lambda: motion_presets.exam(hip_per_knee=0.0),
}
EVALUATION_TRIALS = ('exam', 'exam_fixed_hip')
RUNS = {
    'oracle': (pipeline.RunConfig(), False),  # (config, calibrate on the holds trial)
    'multi_pose_interp': (
        pipeline.RunConfig(calibration='multi_pose_oracle', multi_pose=MultiPoseConfig(mode='interp')),
        True,
    ),
}


def _six_dof_npz(name: str, folder: Path) -> Path:
    """Stand-in export posed with the motion, made 6-DOF, with the default STA field (seed from the config)."""
    table = MOTIONS[name]()
    export = make_standin_npz(SIDE, folder / f'skel_export_{name}_standin_{SIDE}.npz', motion=table, compressed=False)
    data = augment_to_6dof(io.load_npz(export), table, SIDE)
    data = sta_field.apply_sta(data, table, sta_field.load_config(STA_CONFIG), SIDE)
    return save_npz(data, folder / f'skel6dof_{name}_standin_{SIDE}_seed0.npz', compressed=False)


def build_trials() -> dict:
    """The holds trial (with calib_poses) and the two evaluation trials, by name."""
    with tempfile.TemporaryDirectory() as tmp:
        trials = {name: dense_trial(_six_dof_npz(name, Path(tmp)), n_per_segment=N_PER_SEGMENT) for name in MOTIONS}
    groups = motion_presets.calibration_hold_frames()
    trials['holds'] = dataclasses.replace(trials['holds'], calib_poses=groups, calib_frames=list(groups[0]))
    return trials


def run_cases() -> Iterator[tuple[str, str, pd.DataFrame]]:
    """(trial name, run name, estimates table) for every regression run."""
    trials = build_trials()
    for trial_name in EVALUATION_TRIALS:
        for run_name, (config, on_holds) in RUNS.items():
            result = pipeline.run(trials[trial_name], config, calibration_trial=trials['holds'] if on_holds else None)
            yield trial_name, run_name, result.estimates


def reference_path(trial_name: str, run_name: str) -> Path:
    return DATA / trial_name / run_name / 'estimates.csv'
