"""knee_viz report: the figures drawn from a run folder (pipeline.write), without the RunResult in memory.

Synthetic scenario trial (sim/scenario.py): truth, true tattoo positions and the error split all exist.
"""

import dataclasses
import logging

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch import pipeline
from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.core.robust.presets import PRESETS
from calibrated_kabsch.data import run_folder
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.sim import scenario
from knee_viz.plots import run as plots
from knee_viz.report import GENERIC_NOTES, calibrated_ids, write_report, x_axis


@pytest.fixture(scope='module')
def trial():
    return scenario.to_trial(scenario.simulate(n_per_segment=8))


def write_run(trial, folder, config=pipeline.RunConfig(), calibration_trial=None):
    return pipeline.write(pipeline.run(trial, config, calibration_trial), folder)


def test_split_run_gets_dof_and_errors(trial, tmp_path):
    written = write_report(write_run(trial, tmp_path))
    assert written == [tmp_path / 'dof.png', tmp_path / 'errors.png']
    assert all(path.stat().st_size > 10_000 for path in written)


def test_figures_equal_the_ones_drawn_from_memory(trial, tmp_path):
    """Drawn from the files, dof.png and errors.png have the same bytes as when drawn from the RunResult in
    memory, the way calibrated_kabsch.report.write did before M2."""
    result = pipeline.run(trial)
    folder = pipeline.write(result, tmp_path / 'run')
    write_report(folder)
    x, xlabel = np.asarray(trial.truth.knee_deg, dtype=float)[trial.frames], 'true knee flexion (deg)'
    true_df = pd.DataFrame(knee_angles.decompose(trial.truth.T_FT[trial.frames], trial.side))
    plots.plot_dof(result.estimates, true_df, tmp_path / 'dof.png', label=result.label, x=x, xlabel=xlabel)
    est, (median_mm, max_mm) = result.estimates, result.marker_err_mm
    plots.plot_error_budget(
        x,
        xlabel,
        result.errors,
        median_mm,
        max_mm,
        est['n_markers_femur'],
        est['n_markers_tibia'],
        tmp_path / 'errors.png',
        f'{trial.source.split(",")[0]}: skin drift vs camera tracking',
        result.label,
        notes=GENERIC_NOTES,
        n_max=8 + 2,
        n_rejected_femur=est.get('n_rejected_femur'),
        n_rejected_tibia=est.get('n_rejected_tibia'),
    )
    for name in ('dof.png', 'errors.png'):
        assert (folder / name).read_bytes() == (tmp_path / name).read_bytes(), name


def test_robust_run_draws(trial, tmp_path):
    """Moved from tests/core/robust/test_robust_cli.py. The scenario has no outliers, so nothing is rejected
    here; plots/test_run.py draws non-zero rejected counts."""
    config = pipeline.RunConfig(estimator=EstimatorConfig(robust=PRESETS['full_huber']))
    assert tmp_path / 'errors.png' in write_report(write_run(trial, tmp_path, config))


def test_run_without_true_points_gets_dof_only(trial, tmp_path):
    no_points = dataclasses.replace(trial, truth=dataclasses.replace(trial.truth, points=None))
    assert write_report(write_run(no_points, tmp_path)) == [tmp_path / 'dof.png']


def test_run_without_truth_gets_no_figures(trial, tmp_path):
    exam = dataclasses.replace(trial, truth=None, name='exam')
    folder = write_run(exam, tmp_path, calibration_trial=trial)  # calibrated on a trial with truth
    assert write_report(folder) == []
    assert not list(folder.glob('*.png'))


def test_x_axis_is_true_flexion_else_time(trial, tmp_path):
    x, label = x_axis(run_folder.read(write_run(trial, tmp_path / 'knee')))
    np.testing.assert_array_equal(x, np.asarray(trial.truth.knee_deg, dtype=float)[trial.frames])
    assert label == 'true knee flexion (deg)'
    no_knee = dataclasses.replace(trial, truth=dataclasses.replace(trial.truth, knee_deg=None))
    x, label = x_axis(run_folder.read(write_run(no_knee, tmp_path / 'time')))
    np.testing.assert_array_equal(x, [trial.time_s(f) for f in trial.frames])
    assert label == 'time (s)'


def test_calibrated_ids_cover_every_segment():
    calib = {'P0': {'FEMUR': {'3': [0, 0, 0], '7': [0, 0, 0]}, 'TIBIA': {'12': [0, 0, 0]}}}
    assert calibrated_ids(calib) == {3, 7, 12}


def test_a_trial_folder_that_is_not_rendered_gets_the_generic_figures_only(trial, tmp_path, caplog):
    trial_folder = trial_io.save(trial, tmp_path / 'trial')
    folder = pipeline.write(pipeline.run(trial), tmp_path / 'run', trial_folder)
    with caplog.at_level(logging.WARNING):
        assert write_report(folder) == [folder / 'dof.png', folder / 'errors.png']
    assert not caplog.records


def test_a_missing_trial_folder_is_reported(trial, tmp_path, caplog):
    folder = pipeline.write(pipeline.run(trial), tmp_path / 'run', tmp_path / 'moved_away')
    with caplog.at_level(logging.WARNING):
        assert write_report(folder) == [folder / 'dof.png', folder / 'errors.png']
    assert 'not found' in caplog.text
