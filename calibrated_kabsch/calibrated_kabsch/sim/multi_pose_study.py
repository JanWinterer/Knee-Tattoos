"""The multi-pose calibration study: its synthetic trials and the variants it compares.

Shared by calibrated_kabsch/scripts/compare_multi_pose.py (tables and figures) and
calibrated_kabsch/scripts/make_multi_pose_viewer.py (interactive page), so both use the same data and the
same variant list. Make the data first (docs/MULTI_POSE_CALIBRATION.md, "Data").

Every trial is a dense skin-vertex trial (data/skel.dense_trial, same seed, so the same skin vertices in
every trial). The calibration poses are the holds (sim/motion_presets.calibration_hold_frames); the
reference pose is the 0 deg hold, which is also the single-pose oracle calibration window.

Synthetic data (SKEL skinning plus the ASSUMED STA field of configs/sta_default.json): results are tests of
the method, not evidence about real tissue. Every bandwidth and scale here is a test setting, not a tuned value.

CALIBRATION_NPZ and EVALUATION_NPZ are the scripts' default inputs in output/skel6dof/; build_trials takes
any paths.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from calibrated_kabsch.core.calibration.multi_pose import MultiPoseConfig
from calibrated_kabsch.core.calibration.multi_pose.config import AUTO
from calibrated_kabsch.data.skel import dense_trial
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.motion_presets import calibration_hold_frames

SKEL6DOF = REPO / 'output' / 'skel6dof'
CALIBRATION_NPZ = SKEL6DOF / 'skel6dof_calibration_holds_male_right_seed0.npz'
EVALUATION_NPZ = [
    SKEL6DOF / 'skel6dof_exam_male_right_seed0.npz',
    SKEL6DOF / 'skel6dof_exam_fixed_hip_male_right_seed0.npz',
]

# Test settings, not tuned values. Bandwidths are in the units of each distance.
BANDWIDTHS = {
    'flexion': (5.0, 10.0, 20.0, 40.0),  # deg
    'rotation_geodesic': (5.0, 10.0, 20.0, 40.0),  # deg
    'point_displacement': (15.0, 30.0, 60.0, 120.0),  # mm, shank tattoos ~0.2 m from the knee
    'weighted_dof': (0.5, 1.0, 2.0, 4.0),  # scale units
}
# weighted_dof: 10 deg of flexion counts as much as 2 deg of varus/valgus or internal/external rotation.
DOF_SCALES = {'flexion_deg': 10.0, 'varus_deg': 2.0, 'ie_deg': 2.0}
# Rest-pose tolerance between trials, metres: the same export settings and seed give the same frame 0.
SAME_REST_POSE_M = 1e-9


def build_variants() -> dict[str, MultiPoseConfig]:
    """Every variant compared, by name: reference, avg, interp, nearest with each distance, weighted with each
    distance and kernel setting, and auto with each selector metric."""
    base = MultiPoseConfig(dof_scales=DOF_SCALES)
    configs = [
        dataclasses.replace(base, mode='reference'),
        dataclasses.replace(base, mode='avg'),
        dataclasses.replace(base, mode='interp'),
    ]
    for distance, bandwidths in BANDWIDTHS.items():
        configs.append(dataclasses.replace(base, mode='nearest', distance=distance))
        configs += [
            dataclasses.replace(base, mode='weighted', distance=distance, kernel='gaussian', kernel_bandwidth=bandwidth)
            for bandwidth in bandwidths
        ]
        configs.append(dataclasses.replace(base, mode='weighted', distance=distance, kernel='inverse_distance'))
    # auto picks between the candidates with the distance and kernel of base (flexion, gaussian 20)
    configs += [
        dataclasses.replace(base, mode=AUTO, selector='lowest_loo_error', selector_metric=metric)
        for metric in ('translation_mm', 'rotation_deg')
    ]
    return {variant_name(config): config for config in configs}


def variant_name(config: MultiPoseConfig) -> str:
    """The config's label, plus the selector metric for auto and the scales for weighted_dof."""
    name = config.label()
    if config.mode == AUTO:
        name += f' {config.selector_metric}'
    if config.distance == 'weighted_dof' and config.mode in ('nearest', 'weighted'):
        name += ' [' + ', '.join(f'{k} {v:g}' for k, v in config.dof_scales.items()) + ']'
    return name


def build_trials(
    calibration_npz: Path, evaluation_npz: list[Path], n_per_segment: int
) -> tuple[Trial, dict[str, Trial]]:
    """The calibration trial (its hold frames as calib_poses) and the evaluation trials by name, in the order
    of evaluation_npz, then the calibration trial itself as '<name>_circular' (a check only: calibrated and
    evaluated on the same frames).

    Raises ValueError if the calibration trial is shorter than the calibration_holds preset, two trials share
    a name, or an evaluation trial has other tattoos (check_same_tattoos).
    """
    holds = dense_trial(calibration_npz, n_per_segment=n_per_segment)
    groups = calibration_hold_frames()
    if groups[-1][-1] >= len(holds.frames):
        raise ValueError(
            f'{calibration_npz.name} has {len(holds.frames)} frames, fewer than the calibration_holds '
            'preset; make it with that preset (docs/MULTI_POSE_CALIBRATION.md, "Data").'
        )
    holds = dataclasses.replace(holds, calib_poses=groups, calib_frames=list(groups[0]))
    evaluation = {}
    for npz in evaluation_npz:
        trial = dense_trial(npz, n_per_segment=n_per_segment)
        check_same_tattoos(holds, trial)
        if trial.name in evaluation or trial.name == holds.name:
            raise ValueError(f'{npz.name}: trial name {trial.name!r} is used twice')
        evaluation[trial.name] = trial
    circular = dataclasses.replace(
        holds,
        name=f'{holds.name}_circular',
        notes=holds.notes + ['evaluated on the calibration frames themselves (circular)'],
    )
    evaluation[circular.name] = circular
    return holds, evaluation


def check_same_tattoos(calibration: Trial, evaluation: Trial) -> None:
    """Calibrating on one trial and evaluating on another needs the same tattoo ids at the same places in
    frame 0. Raises ValueError otherwise."""
    first_c, first_e = calibration.markers[calibration.frames[0]], evaluation.markers[evaluation.frames[0]]
    if calibration.segment_map != evaluation.segment_map or first_c.keys() != first_e.keys():
        raise ValueError(f'{evaluation.name}: other tattoo ids than {calibration.name}')
    largest = max(float(np.abs(first_c[m] - first_e[m]).max()) for m in first_c)
    if largest > SAME_REST_POSE_M:
        raise ValueError(
            f'{evaluation.name}: frame 0 differs from {calibration.name} by {largest * 1000:.3g} mm; '
            'the trials must share the rest pose (same export settings, same seed).'
        )
