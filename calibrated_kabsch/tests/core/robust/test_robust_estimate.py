"""The robust fit inside the estimator: off means identical (test 1), too many rejected (test 6), every
combination of parts (test 8b), and the settings reaching run.json."""
import itertools
import json
import os

import numpy as np
import pytest

from calibrated_kabsch import pipeline
from calibrated_kabsch.core import calibration as calibrate
from calibrated_kabsch.core import estimate
from calibrated_kabsch.core.robust import RobustConfig
from calibrated_kabsch.core.robust.presets import PRESETS
from calibrated_kabsch.core.segment_fit import fit_segment, fit_segment_with_info
from calibrated_kabsch.core.segments import usable_points
from calibrated_kabsch.sim import synth

from robust_test_data import load_off_baseline, make_cluster, moved_cluster, some_motion

VALID_STATUSES = {'OK', 'TOO_FEW', 'COLLINEAR', 'TOO_FEW_AFTER_GATE', 'COLLINEAR_AFTER_GATE'}
NEW_COLUMNS = ['n_rejected_femur', 'n_rejected_tibia', 'rms_kept_femur_mm', 'rms_kept_tibia_mm']
# With CI=true (GitHub Actions, Linux LAPACK) test 1 allows 1e-9 absolute on numeric columns; locally it stays
# bit for bit. Same switch as tests/regression/test_regression.py.
ON_CI = os.environ.get('CI', '').lower() == 'true'
CI_ATOL = 1e-9


@pytest.fixture(scope='module')
def off_baseline():
    return load_off_baseline()


# --- test 1: off means identical -----------------------------------------------------------------------------

@pytest.mark.parametrize('config', [estimate.EstimatorConfig(),
                                    estimate.EstimatorConfig(robust=RobustConfig()),
                                    estimate.EstimatorConfig(robust=PRESETS['off'])],
                         ids=['default', 'explicit_off', 'preset_off'])
def test_off_gives_the_old_output_bit_for_bit(off_baseline, config):
    """The stored output was made by the estimator before core/robust/ existed (data/make_off_baseline.py).

    Bit-exact holds on the machine and numpy/LAPACK build that recorded it; another LAPACK build may differ
    in the last bit of the SVD. If only this test fails on a new machine, by about 1e-15, that is the reason.
    """
    markers, segment_map, calib, expected = off_baseline
    table = estimate.estimate_sequence(markers, segment_map, calib, config)
    for column, values in expected.items():
        if ON_CI and column != 'status':
            np.testing.assert_allclose(table[column].to_numpy(float), values, rtol=0.0, atol=CI_ATOL, equal_nan=True,
                                       err_msg=column)
        else:
            assert np.array_equal(table[column].to_numpy(), values, equal_nan=column != 'status'), column
    assert (table['n_rejected_femur'] == 0).all() and (table['n_rejected_tibia'] == 0).all()
    np.testing.assert_array_equal(table['rms_kept_femur_mm'], table['rms_femur_mm'])


def test_fit_segment_keeps_its_four_tuple():
    cluster = make_cluster(8)
    P0 = dict(enumerate(cluster))
    Pt = dict(enumerate(moved_cluster(cluster, some_motion())))
    M, n, rms, status = fit_segment(P0, Pt)
    assert status == 'OK' and n == 8
    M_off, *_ = fit_segment(P0, Pt, robust=RobustConfig())
    np.testing.assert_array_equal(M, M_off)


# --- test 6: too many rejected -------------------------------------------------------------------------------

def _calibration_with_clusters(femur_points: np.ndarray, tibia_points: np.ndarray):
    """Calibration with identity bone frames and the segment map for these points (ids 100+, 200+)."""
    P0 = {'FEMUR': {100 + i: p for i, p in enumerate(femur_points)},
          'TIBIA': {200 + i: p for i, p in enumerate(tibia_points)}}
    segment_map = synth.segment_map_for(len(femur_points), len(tibia_points))
    calib = calibrate.Calibration(P0, {'FEMUR': np.eye(4), 'TIBIA': np.eye(4)}, 'oracle', 'right', 0)
    return calib, segment_map


def test_too_few_after_gate_in_the_estimator():
    femur, tibia = make_cluster(4, seed=3), make_cluster(4, seed=4)
    calib, segment_map = _calibration_with_clusters(femur, tibia)
    motion = some_motion()
    femur_now = moved_cluster(femur, motion, displaced={1: motion[:3, :3] @ np.array([0.0, 0.0, 0.02])})
    frame = {100 + i: p for i, p in enumerate(femur_now)} | {200 + i: p for i, p in enumerate(tibia)}
    config = estimate.EstimatorConfig(min_markers=4, robust=PRESETS['pregate_only'])
    result = estimate.estimate_frame(frame, segment_map, calib, config)
    assert result.status == 'TOO_FEW_AFTER_GATE'
    assert np.isnan(result.T_FT).all()
    assert result.n_rejected['FEMUR'] == 1 and result.rejected_ids['FEMUR'] == (101,)
    assert result.n_used['FEMUR'] == 4 and np.isnan(result.rms_mm['FEMUR'])
    plain = estimate.estimate_frame(frame, segment_map, calib, estimate.EstimatorConfig(min_markers=4))
    assert plain.status == 'OK'  # the plain fit has no gate, so it never fails this way


def test_collinear_after_gate_in_the_estimator():
    line = np.array([[0.0, 0.0, 0.10], [0.0, 0.0, 0.15], [0.0, 0.0, 0.20], [0.0, 0.0, 0.25]])
    femur = np.vstack([line, [[0.05, 0.0, 0.17]]])
    tibia = make_cluster(4, seed=4)
    calib, segment_map = _calibration_with_clusters(femur, tibia)
    motion = some_motion()
    femur_now = moved_cluster(femur, motion, displaced={4: motion[:3, :3] @ np.array([0.0, 0.0, 0.03])})
    frame = {100 + i: p for i, p in enumerate(femur_now)} | {200 + i: p for i, p in enumerate(tibia)}
    result = estimate.estimate_frame(frame, segment_map, calib, estimate.EstimatorConfig(robust=PRESETS['pregate_only']))
    assert result.status == 'COLLINEAR_AFTER_GATE' and np.isnan(result.T_FT).all()


# --- test 8b: every combination ------------------------------------------------------------------------------

COMBINATIONS = [RobustConfig(use_distance_pregate=pregate, use_residual_gate=residual_gate, weight_function=weights)
                for pregate, residual_gate, weights in itertools.product((False, True), (False, True),
                                                                         ('none', 'huber', 'tukey'))]


def test_twelve_combinations():
    assert len(COMBINATIONS) == 12 and len(set(COMBINATIONS)) == 12


@pytest.mark.parametrize('config', COMBINATIONS, ids=lambda c: '+'.join(c.parts_on) or 'off')
def test_every_combination_runs_and_each_part_off_has_no_effect(off_baseline, config):
    markers, segment_map, calib, expected = off_baseline
    frame = int(np.argmax(expected['flexion_deg']))  # the most bent frame: most skin motion
    result = estimate.estimate_frame(markers[frame], segment_map, calib, estimate.EstimatorConfig(robust=config))
    assert result.status in VALID_STATUSES
    for segment in ('FEMUR', 'TIBIA'):
        P0, _ = calib.reference(segment)
        fit = fit_segment_with_info(P0, usable_points(markers[frame], segment_map, segment), robust=config)
        info = fit.robust_info
        if config.is_plain_kabsch:
            assert info is None
            continue
        assert info.parts_run == config.parts_on
        weights = np.array(list(info.weights.values()))
        if not config.use_distance_pregate:
            assert info.pregate_rejected_ids == ()
        if not config.use_residual_gate:
            assert info.residual_gate_rejected_ids == ()
        if config.weight_function == 'none':  # gates alone only keep (1) or drop (0)
            assert set(np.unique(weights)) <= {0.0, 1.0}
        if config.weight_function == 'huber' and not config.use_distance_pregate and not config.use_residual_gate:
            assert np.all(weights > 0.0) and info.rejected_ids == ()  # Huber alone never drops a tattoo


# --- run.json records the robust settings --------------------------------------------------------------------

def test_run_json_records_robust_settings(tmp_path):
    robust = PRESETS['full_huber']
    config = pipeline.RunConfig(estimator=estimate.EstimatorConfig(robust=robust))
    result = pipeline.run(synth.rigid_trial('flexion_deg', 0.5, n_frames=5), config)
    meta = json.loads((pipeline.write(result, tmp_path / 'run') / 'run.json').read_text())
    assert RobustConfig.from_dict(meta['config']['estimator']['robust']) == robust
    for column in NEW_COLUMNS:
        assert column in result.estimates.columns
