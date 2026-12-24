"""Run folder files (data/run_folder.py): pipeline.write writes them and read() gives the same numbers back.

Synthetic scenario trial (sim/scenario.py), so truth, true tattoo positions and the error split all exist.
"""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch import pipeline
from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data import run_folder
from calibrated_kabsch.sim import scenario


@pytest.fixture(scope='module')
def trial():
    return scenario.to_trial(scenario.simulate(n_per_segment=8))


@pytest.fixture(scope='module')
def result(trial):
    return pipeline.run(trial)


def test_tables_come_back_exactly(result, tmp_path):
    pipeline.write(result, tmp_path)
    run = run_folder.read(tmp_path)
    pd.testing.assert_frame_equal(run.estimates, result.estimates, check_dtype=False)
    assert set(run.errors) == {'estimation', 'tracking', 'total'}
    for source, errors in result.errors.items():
        pd.testing.assert_frame_equal(run.errors[source], errors, check_dtype=False)
    median_mm, max_mm = result.marker_err_mm
    np.testing.assert_array_equal(run.marker_errors['median_mm'], median_mm)
    np.testing.assert_array_equal(run.marker_errors['max_mm'], max_mm)
    assert run.calib['P0'].keys() == result.calib.P0.keys()


def test_truth_table_holds_the_true_pose_of_each_estimated_frame(result, trial, tmp_path):
    pipeline.write(result, tmp_path)
    truth = run_folder.read(tmp_path).truth
    np.testing.assert_array_equal(truth['frame'], trial.frames)
    np.testing.assert_array_equal(truth['knee_deg'], np.asarray(trial.truth.knee_deg, dtype=float)[trial.frames])
    true_dof = knee_angles.decompose(trial.truth.T_FT[trial.frames], trial.side)
    for key in knee_angles.DOF:
        np.testing.assert_array_equal(truth[key], true_dof[key])


def test_run_json_names_the_trial_source_and_tattoo_counts(result, trial, tmp_path):
    pipeline.write(result, tmp_path)
    meta = run_folder.read(tmp_path).meta
    assert meta['trial_source'] == trial.source
    expected = {seg: sum(s == seg for s, _ in trial.segment_map.values()) for seg in SEGMENTS}
    assert meta['tattoos_per_segment'] == expected == {'FEMUR': 8, 'TIBIA': 8}


def test_bone_frames_are_the_estimates_and_nan_where_a_frame_failed(trial, tmp_path):
    lost = trial.frames[-1]  # after the calibration frames
    markers = {**trial.markers, lost: {}}
    result = pipeline.run(dataclasses.replace(trial, markers=markers))
    pipeline.write(result, tmp_path)
    bones = run_folder.read_bone_frames(tmp_path)
    np.testing.assert_array_equal(bones['frame'], trial.frames)
    assert bones['B_F'].shape == bones['B_T'].shape == (len(trial.frames), 4, 4)
    assert result.results[-1].status != 'OK'
    assert np.isnan(bones['B_F'][-1]).all() and np.isnan(bones['B_T'][-1]).all()
    np.testing.assert_array_equal(bones['B_F'][0], result.results[0].B['FEMUR'])
    np.testing.assert_array_equal(bones['B_T'][0], result.results[0].B['TIBIA'])


def test_without_true_points_there_is_no_marker_error_table(trial, tmp_path):
    no_points = dataclasses.replace(trial, truth=dataclasses.replace(trial.truth, points=None))
    pipeline.write(pipeline.run(no_points), tmp_path)
    run = run_folder.read(tmp_path)
    assert set(run.errors) == {'total'} and run.marker_errors is None and run.truth is not None


def test_without_knee_angle_the_truth_table_has_no_knee_column(trial, tmp_path):
    no_knee = dataclasses.replace(trial, truth=dataclasses.replace(trial.truth, knee_deg=None))
    pipeline.write(pipeline.run(no_knee), tmp_path)
    assert 'knee_deg' not in run_folder.read(tmp_path).truth


def test_without_truth_only_the_estimates_are_written(trial, tmp_path):
    exam = dataclasses.replace(trial, truth=None, name='exam')
    pipeline.write(pipeline.run(exam, calibration_trial=trial), tmp_path)  # calibrated on a trial with truth
    run = run_folder.read(tmp_path)
    assert run.truth is None and run.errors == {} and run.marker_errors is None
    assert not (tmp_path / run_folder.SUMMARY).exists()


def test_read_refuses_a_folder_without_run_json(tmp_path):
    with pytest.raises(FileNotFoundError, match='not a run folder'):
        run_folder.read(tmp_path)


def test_read_refuses_an_older_run_folder(result, tmp_path):
    """Without the figure inputs, a run with truth would look like one without: refuse instead."""
    pipeline.write(result, tmp_path)
    meta = json.loads((tmp_path / run_folder.RUN_JSON).read_text())
    del meta['trial_source'], meta['format_version']  # as the first version wrote it
    (tmp_path / run_folder.RUN_JSON).write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='older run folder'):
        run_folder.read(tmp_path)


def test_run_json_has_the_format_version(result, tmp_path):
    pipeline.write(result, tmp_path)
    assert json.loads((tmp_path / run_folder.RUN_JSON).read_text())['format_version'] == run_folder.FORMAT_VERSION
    assert run_folder.read(tmp_path).format_version == run_folder.FORMAT_VERSION == 1


def test_an_unnumbered_folder_from_m2_to_m3b_reads_as_format_1(result, tmp_path):
    pipeline.write(result, tmp_path)
    meta = json.loads((tmp_path / run_folder.RUN_JSON).read_text())
    del meta['format_version']
    (tmp_path / run_folder.RUN_JSON).write_text(json.dumps(meta))
    assert run_folder.read(tmp_path).format_version == 1


def test_read_refuses_a_newer_format(result, tmp_path):
    """A layout this code does not know is refused, never read as the old one."""
    pipeline.write(result, tmp_path)
    meta = json.loads((tmp_path / run_folder.RUN_JSON).read_text())
    meta['format_version'] = run_folder.FORMAT_VERSION + 1
    (tmp_path / run_folder.RUN_JSON).write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='run folder format 2, this code reads up to 1; update calibrated_kabsch'):
        run_folder.read(tmp_path)


def test_trial_folder_is_stored_absolute(result, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pipeline.write(result, tmp_path / 'run', trial_folder='trials/demo')
    assert run_folder.read(tmp_path / 'run').meta['trial_folder'] == str((tmp_path / 'trials' / 'demo').resolve())


def test_a_second_run_in_the_same_folder_leaves_no_stale_table(trial, result, tmp_path):
    """The first run has the error split; the second has no truth. Its folder must not show the first run's
    truth, error and marker tables. Files that pipeline.write does not own (figures) stay."""
    pipeline.write(result, tmp_path)
    assert (tmp_path / run_folder.TRUTH).exists() and (tmp_path / run_folder.errors_file('tracking')).exists()
    (tmp_path / 'dof.png').write_bytes(b'figure')
    exam = dataclasses.replace(trial, truth=None, name='exam')
    pipeline.write(pipeline.run(exam, calibration_trial=trial), tmp_path)
    run = run_folder.read(tmp_path)
    assert run.truth is None and run.errors == {} and run.marker_errors is None
    left = {path.name for path in tmp_path.iterdir()}
    assert left == {'run.json', 'calib.json', 'estimates.csv', 'bone_frames.npz', 'diagnostics.npz', 'dof.png'}
