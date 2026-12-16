"""The multi-pose study builders shared by compare_multi_pose.py and make_multi_pose_viewer.py.

Trials are built from stand-in 6-DOF npz files (synthetic stand-in body, no SKEL, no STA field)."""

import dataclasses

import pytest

from calibrated_kabsch.data import io
from calibrated_kabsch.sim import motion_presets, multi_pose_study
from calibrated_kabsch.sim.skel6dof import augment_to_6dof, save_npz
from calibrated_kabsch.sim.standin import make_standin_npz

N_PER_SEGMENT = 6
# Names the two scripts pick from the variants (FIGURE_VARIANTS and MAIN_VARIANTS).
NAMES_USED_BY_SCRIPTS = (
    'reference(pose 0)',
    'avg',
    'nearest(flexion)',
    'interp(flexion)',
    'weighted(flexion, gaussian 20)',
    'weighted(point_displacement, gaussian 60)',
    'auto(lowest_loo_error) translation_mm',
)


def six_dof_npz(folder, name, table):
    export = make_standin_npz('right', folder / f'skel_export_{name}_standin_right.npz', motion=table)
    return save_npz(
        augment_to_6dof(io.load_npz(export), table, 'right'), folder / f'skel6dof_{name}_standin_right_seed0.npz'
    )


@pytest.fixture(scope='module')
def npz_files(tmp_path_factory):
    folder = tmp_path_factory.mktemp('study')
    return {
        'holds': six_dof_npz(folder, 'holds', motion_presets.calibration_holds()),
        'exam': six_dof_npz(folder, 'exam', motion_presets.exam()),
        'short': six_dof_npz(folder, 'short', motion_presets.knee_bend()),
    }


def test_variants_have_unique_names_matching_their_configs():
    variants = multi_pose_study.build_variants()
    # reference, avg, interp; per distance nearest, inverse_distance and one gaussian per bandwidth; two auto
    expected = 3 + sum(2 + len(b) for b in multi_pose_study.BANDWIDTHS.values()) + 2
    assert len(variants) == expected
    for name, config in variants.items():
        assert name == multi_pose_study.variant_name(config)
        assert config.dof_scales == multi_pose_study.DOF_SCALES
    assert set(NAMES_USED_BY_SCRIPTS) <= set(variants)


def test_variant_name_adds_selector_metric_and_dof_scales():
    variants = multi_pose_study.build_variants()
    assert 'auto(lowest_loo_error) rotation_deg' in variants
    weighted_dof = [name for name in variants if 'weighted_dof' in name]
    assert weighted_dof and all(name.endswith('[flexion_deg 10, varus_deg 2, ie_deg 2]') for name in weighted_dof)


def test_build_trials_sets_hold_poses_and_appends_the_circular_trial(npz_files):
    holds, evaluation = multi_pose_study.build_trials(npz_files['holds'], [npz_files['exam']], N_PER_SEGMENT)
    groups = motion_presets.calibration_hold_frames()
    assert holds.calib_poses == groups
    assert holds.calib_frames == list(groups[0])
    names = list(evaluation)
    assert len(names) == 2 and names[1] == f'{holds.name}_circular'
    circular = evaluation[names[1]]
    assert circular.frames == holds.frames and circular.calib_poses == groups
    assert circular.notes[-1] == 'evaluated on the calibration frames themselves (circular)'


def test_build_trials_rejects_a_calibration_trial_shorter_than_the_holds(npz_files):
    with pytest.raises(ValueError, match='fewer than the calibration_holds'):
        multi_pose_study.build_trials(npz_files['short'], [npz_files['exam']], N_PER_SEGMENT)


def test_build_trials_rejects_a_trial_name_used_twice(npz_files):
    with pytest.raises(ValueError, match='used twice'):
        multi_pose_study.build_trials(npz_files['holds'], [npz_files['exam'], npz_files['exam']], N_PER_SEGMENT)


def test_check_same_tattoos_rejects_moved_or_other_tattoos(npz_files):
    holds, evaluation = multi_pose_study.build_trials(npz_files['holds'], [npz_files['exam']], N_PER_SEGMENT)
    exam = next(iter(evaluation.values()))
    first = exam.frames[0]
    marker_id = next(iter(exam.markers[first]))

    moved = {**exam.markers, first: {**exam.markers[first], marker_id: exam.markers[first][marker_id] + 1e-6}}
    with pytest.raises(ValueError, match='frame 0 differs'):
        multi_pose_study.check_same_tattoos(holds, dataclasses.replace(exam, markers=moved))

    fewer = {**exam.markers, first: {m: p for m, p in exam.markers[first].items() if m != marker_id}}
    with pytest.raises(ValueError, match='other tattoo ids'):
        multi_pose_study.check_same_tattoos(holds, dataclasses.replace(exam, markers=fewer))
