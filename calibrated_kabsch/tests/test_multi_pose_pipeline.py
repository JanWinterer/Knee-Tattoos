"""Multi-pose calibration through the pipeline, the command line and saved trials: the 'multi_pose_oracle'
calibration, calibrating on another trial, run names, flag parsing and trial.json round trip of calib_poses."""

import dataclasses
import json

import numpy as np
import pytest

from calibrated_kabsch import cli, paths, pipeline
from calibrated_kabsch.commands import run
from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration.multi_pose import MultiPoseCalibration, MultiPoseConfig
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.sim import scenario

DOF = list(knee_angles.DOF)


@pytest.fixture(scope='module')
def trial():
    """Scenario trial with three calibration poses: the still start (0 deg), the 90 deg hold and the
    20 deg hold, each the frames where the true flexion sits at that value."""
    base = scenario.to_trial(scenario.simulate(n_per_segment=8))
    knee = base.truth.knee_deg
    poses = []
    for target in (0.0, 90.0, 20.0):
        frames = [int(f) for f in np.flatnonzero(np.abs(knee - target) < 1e-6)]
        run_start = frames[0]  # first contiguous run only
        contiguous = [f for i, f in enumerate(frames) if f - run_start == i]
        poses.append(contiguous)
    poses[0] = list(base.calib_frames)  # the still start doubles as the single-pose calibration window
    return dataclasses.replace(base, calib_poses=poses)


def _max_difference(a, b):
    return float(np.nanmax(np.abs(a[DOF].to_numpy() - b[DOF].to_numpy())))


# --- pipeline -----------------------------------------------------------------------------------------------------


def test_multi_pose_oracle_runs_and_reports_the_poses(trial):
    config = pipeline.RunConfig(calibration='multi_pose_oracle', multi_pose=MultiPoseConfig(mode='interp'))
    result = pipeline.run(trial, config)
    assert isinstance(result.calib, MultiPoseCalibration)
    assert len(result.calib.poses) == 3 and result.calib.mode_name == 'interp'
    assert 'multi-pose calibration, 3 poses, mode interp' in result.label
    assert result.calib.poses.labels[1].startswith('90 deg, frames ')
    for column in ('flexion_first_pass_deg', 'nearest_calibration_pose', 'outside_calibrated_flexion'):
        assert column in result.estimates.columns
    assert set(result.errors) == {'estimation', 'tracking', 'total'}


def test_reference_mode_on_the_single_pose_window_equals_the_oracle(trial):
    """Pose 0 is the oracle's calibration window, so the 'reference' mode must give the oracle's estimates."""
    oracle = pipeline.run(trial)
    reference = pipeline.run(
        trial, pipeline.RunConfig(calibration='multi_pose_oracle', multi_pose=MultiPoseConfig(mode='reference'))
    )
    assert _max_difference(oracle.estimates, reference.estimates) < 1e-9
    assert _max_difference(oracle.estimates_clean, reference.estimates_clean) < 1e-9


def test_multi_pose_oracle_needs_calib_poses(trial):
    without = dataclasses.replace(trial, calib_poses=None)
    with pytest.raises(ValueError, match='needs trial.calib_poses'):
        pipeline.run(without, pipeline.RunConfig(calibration='multi_pose_oracle'))


def test_multi_pose_oracle_needs_truth(trial):
    without = dataclasses.replace(trial, truth=None)
    with pytest.raises(ValueError, match='needs truth'):
        pipeline.run(without, pipeline.RunConfig(calibration='multi_pose_oracle'))


def test_calibrating_on_a_copy_of_the_trial_gives_the_same_run(trial):
    config = pipeline.RunConfig(calibration='multi_pose_oracle', multi_pose=MultiPoseConfig(mode='nearest'))
    same = pipeline.run(trial, config)
    copy = dataclasses.replace(trial, name='calibration_copy')
    other = pipeline.run(trial, config, calibration_trial=copy)
    assert _max_difference(same.estimates, other.estimates) == 0.0
    assert other.label.endswith(' · calibrated on calibration_copy')
    assert 'calibrated on' not in same.label


def test_calibration_trial_on_the_other_knee_is_refused(trial):
    left = dataclasses.replace(trial, side='left', name='left_knee')
    with pytest.raises(ValueError, match='is a left knee'):
        pipeline.run(trial, pipeline.RunConfig(), calibration_trial=left)


def test_calibration_trial_without_truth_points_gives_total_error_only(trial):
    truth = dataclasses.replace(trial.truth, points=None)
    source = dataclasses.replace(trial, truth=truth, name='calibration_without_points')
    result = pipeline.run(trial, pipeline.RunConfig(calibration='multi_pose_oracle'), calibration_trial=source)
    assert set(result.errors) == {'total'}


def test_run_json_lists_the_poses_and_scores(trial, tmp_path):
    config = pipeline.RunConfig(calibration='multi_pose_oracle', multi_pose=MultiPoseConfig(mode='avg'))
    out = pipeline.write(pipeline.run(trial, config), tmp_path / 'run')
    meta = json.loads((out / 'run.json').read_text())
    calibration = meta['calibration']
    assert calibration['method'] == 'multi_pose' and calibration['mode'] == 'avg'
    assert len(calibration['poses']) == 3
    assert meta['config']['multi_pose']['mode'] == 'avg'
    assert (out / 'calib.json').exists()


# --- saved trials -------------------------------------------------------------------------------------------------


def test_trial_json_keeps_calib_poses(trial, tmp_path):
    back = trial_io.load(trial_io.save(trial, tmp_path / 'with_poses'))
    assert back.calib_poses == trial.calib_poses
    none = trial_io.load(trial_io.save(dataclasses.replace(trial, calib_poses=None), tmp_path / 'without'))
    assert none.calib_poses is None


# --- command line -------------------------------------------------------------------------------------------------


def test_parse_frame_groups():
    assert run.parse_frame_groups('0-2; 10-11;7') == [[0, 1, 2], [10, 11], [7]]
    for bad in ('', '3-1', '1-2;;4', 'a-b', '1-2-3'):
        with pytest.raises(ValueError):
            run.parse_frame_groups(bad)


def test_multi_pose_flags_override_a_file(tmp_path):
    assert run.multi_pose_config_from_arguments() == MultiPoseConfig()
    path = MultiPoseConfig(mode='weighted', kernel_bandwidth=40.0).to_json(tmp_path / 'multi_pose.json')
    config = run.multi_pose_config_from_arguments(path, pose_distance='point_displacement', kernel_bandwidth=None)
    assert config.mode == 'weighted' and config.kernel_bandwidth == 40.0 and config.distance == 'point_displacement'
    with pytest.raises(ValueError, match='kernel_bandwidth must be a number above 0'):
        run.multi_pose_config_from_arguments(kernel_bandwidth=0.0)
    with pytest.raises(ValueError, match='unknown multi-pose flags'):
        run.multi_pose_config_from_arguments(bandwidth=3.0)


def test_run_names_keep_multi_pose_settings_apart(trial):
    def name(multi_pose, calibration_trial=None):
        config = pipeline.RunConfig(calibration='multi_pose_oracle', multi_pose=multi_pose)
        return run.default_run_name(config, calibration_trial)

    weighted = name(MultiPoseConfig(mode='weighted'))
    assert weighted.startswith('multi_pose_oracle_weighted-flexion-gaussian-20-')
    assert weighted != name(MultiPoseConfig(mode='weighted', kernel_bandwidth=10.0))
    assert name(MultiPoseConfig(mode='avg')) != name(MultiPoseConfig(mode='avg', loo_held_out='all'))
    assert 'calibrated-on' not in name(MultiPoseConfig())
    assert name(MultiPoseConfig(), dataclasses.replace(trial, name='holds')).endswith('_calibrated-on-holds')
    assert run.default_run_name(pipeline.RunConfig()) == 'oracle'  # single-pose names unchanged
    for character in ' (),/':
        assert character not in weighted


def test_command_line_run_with_calibration_trial_and_poses(trial, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'RUNS', tmp_path / 'runs')
    evaluation = trial_io.save(dataclasses.replace(trial, calib_poses=None, name='exam'), tmp_path / 'exam')
    holds = trial_io.save(dataclasses.replace(trial, calib_poses=None, name='holds'), tmp_path / 'holds')
    groups = ';'.join(f'{frames[0]}-{frames[-1]}' for frames in trial.calib_poses)
    cli.main(
        [
            'run',
            '--trial',
            str(evaluation),
            '--calibration',
            'multi_pose_oracle',
            '--multi-pose-mode',
            'interp',
            '--calibration-trial',
            str(holds),
            '--calib-poses',
            groups,
            '--name',
            'cli_run',
        ]
    )
    run_folder = tmp_path / 'runs' / 'exam' / 'cli_run'
    assert not list(run_folder.glob('*.png'))  # the CLI writes numbers only; figures come from knee_viz
    meta = json.loads((run_folder / 'run.json').read_text())
    assert meta['calibration']['mode'] == 'interp' and len(meta['calibration']['poses']) == 3
    assert meta['label'].endswith('calibrated on holds')


def test_command_line_refuses_multi_pose_flags_without_multi_pose_calibration(trial, tmp_path):
    folder = trial_io.save(trial, tmp_path / 'exam')
    with pytest.raises(SystemExit, match='not multi_pose_oracle'):
        cli.main(['run', '--trial', str(folder), '--multi-pose-mode', 'avg'])
    with pytest.raises(SystemExit, match='multi-pose settings'):
        cli.main(
            [
                'run',
                '--trial',
                str(folder),
                '--calibration',
                'multi_pose_oracle',
                '--kernel-bandwidth',
                '-1',
            ]
        )


# --- comparison script --------------------------------------------------------------------------------------------


def test_comparison_script_variants_are_valid_and_distinct():
    import importlib.util

    path = paths.REPO / 'scripts' / 'studies' / 'compare_multi_pose.py'
    spec = importlib.util.spec_from_file_location('compare_multi_pose', path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    variants = script.build_variants()
    assert len({json.dumps(config.to_dict(), sort_keys=True) for config in variants.values()}) == len(variants)
    assert set(script.FIGURE_VARIANTS) <= set(variants)
    assert {config.mode for config in variants.values()} == {
        'reference',
        'avg',
        'nearest',
        'weighted',
        'interp',
        'auto',
    }
