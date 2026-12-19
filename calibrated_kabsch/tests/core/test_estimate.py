"""Estimator tests on synthetic rigid data.

Each DOF moving alone, with zero noise, must give errors below 1e-6 on all six outputs while the whole leg
also moves. Too few or collinear markers must give NaN with the right status.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core import calibration as calibrate
from calibrated_kabsch.core import estimate
from calibrated_kabsch.core import knee_angles as jcs
from calibrated_kabsch.core import rigid_transforms as se3
from calibrated_kabsch.core.segment_fit import fit_segment
from calibrated_kabsch.sim import synth

AMPLITUDE = {'flexion_deg': 110.0, 'varus_deg': 10.0, 'ie_deg': 25.0, 'ml_mm': 8.0, 'ap_mm': 12.0, 'pd_mm': 6.0}


def moving_leg(n, rng):
    """Femur pose in the camera frame that drifts through space (the whole leg moves)."""
    start = se3.make_T(Rotation.random(random_state=1).as_matrix(), [0.1, -0.05, 0.8])
    out = []
    for k in range(n):
        step = se3.make_T(
            Rotation.from_rotvec(np.array([0.3, -0.2, 0.1]) * k / n).as_matrix(), np.array([0.05, 0.02, -0.03]) * k / n
        )
        out.append(step @ start)
    return np.stack(out)


def run(markers, segment_map, truth, side, calib_frame=0):
    calib = calibrate.calibrate_oracle(
        markers[calib_frame], segment_map, truth['B_F'][calib_frame], truth['B_T'][calib_frame], side, calib_frame
    )
    return estimate.estimate_sequence(markers, segment_map, calib)


@pytest.mark.parametrize('side', ['right', 'left'])
@pytest.mark.parametrize('dof', jcs.DOF)
def test_single_axis_zero_noise_exact(dof, side, rng):
    n = 15
    T_FT = synth.single_axis_motion(dof, AMPLITUDE[dof], n, side=side)
    markers, smap, truth = synth.observe(moving_leg(n, rng), T_FT, synth.make_clouds(8, seed=3))
    df = run(markers, smap, truth, side)
    assert (df['status'] == 'OK').all()
    true = jcs.decompose(T_FT, side)
    for k in jcs.DOF:
        err = np.abs(df[k].to_numpy() - true[k])
        assert err.max() < 1e-6, f'{dof} moving: error in {k} = {err.max():.2e}'
    assert np.allclose(df[dof].iloc[-1], AMPLITUDE[dof], atol=1e-6)


def test_combined_motion_with_calibration_mid_sequence(rng):
    n = 20
    t = np.linspace(0, 1, n)
    T_FT = np.stack([jcs.compose(100 * ti, 5 * np.sin(6 * ti), -15 * ti, 3 * ti, -6 * ti, 2 * ti) for ti in t])
    markers, smap, truth = synth.observe(moving_leg(n, rng), T_FT, synth.make_clouds(6, seed=4))
    df = run(markers, smap, truth, 'right', calib_frame=7)
    assert np.allclose(estimate.T_from_df(df), T_FT, atol=1e-9)


def test_noise_gives_small_nonzero_error(rng):
    n = 30
    T_FT = synth.single_axis_motion('flexion_deg', 90.0, n)
    markers, smap, truth = synth.observe(moving_leg(n, rng), T_FT, synth.make_clouds(12, seed=5), noise_mm=0.5)
    df = run(markers, smap, truth, 'right')
    err = np.abs(df['flexion_deg'].to_numpy() - np.linspace(0, 90, n))
    assert 0 < np.median(err) < 2.0


def _calib_two_segments():
    P0 = {
        'FEMUR': {1: np.zeros(3), 2: np.array([0.1, 0, 0]), 3: np.array([0, 0.1, 0])},
        'TIBIA': {11: np.zeros(3), 12: np.array([0.1, 0, 0]), 13: np.array([0, 0.1, 0])},
    }
    smap = {i: ('FEMUR', True) for i in (1, 2, 3)} | {i: ('TIBIA', True) for i in (11, 12, 13)}
    return calibrate.Calibration(P0, {'FEMUR': np.eye(4), 'TIBIA': np.eye(4)}, 'oracle', 'right', 0), smap


def test_too_few_gives_nan():
    calib, smap = _calib_two_segments()
    frame = {**calib.P0['FEMUR'], 11: np.zeros(3), 12: np.array([0.1, 0, 0])}  # tibia: 2 markers
    r = estimate.estimate_frame(frame, smap, calib)
    assert r.status == 'TOO_FEW'
    assert np.isnan(r.T_FT).all()
    assert r.n_used['TIBIA'] == 2


def test_collinear_gives_nan():
    P0 = {i: np.array([0.05 * i, 0, 0]) for i in range(4)}
    M, n, rms, status = fit_segment(P0, P0)
    assert status == 'COLLINEAR' and np.isnan(M).all()


def test_inadmissible_and_unknown_markers_are_skipped():
    calib, smap = _calib_two_segments()
    smap[3] = ('FEMUR', False)
    frame = {**calib.P0['FEMUR'], **calib.P0['TIBIA'], 99: np.ones(3)}
    r = estimate.estimate_frame(frame, smap, calib)
    assert r.n_used['FEMUR'] == 2 and r.status == 'TOO_FEW'


def test_calibration_roundtrip(tmp_path):
    calib, _ = _calib_two_segments()
    calibrate.save(calib, tmp_path / 'calib.json')
    back = calibrate.load(tmp_path / 'calib.json')
    assert back.frame_source == 'oracle' and back.side == 'right'
    assert np.allclose(back.P0['TIBIA'][12], calib.P0['TIBIA'][12])
    assert np.allclose(back.B0['FEMUR'], np.eye(4))


def test_estimator_config_thresholds():
    calib, smap = _calib_two_segments()
    frame = {**calib.P0['FEMUR'], **calib.P0['TIBIA']}
    assert estimate.estimate_frame(frame, smap, calib).status == 'OK'
    strict = estimate.EstimatorConfig(min_markers=4)
    assert estimate.estimate_frame(frame, smap, calib, strict).status == 'TOO_FEW'


def test_median_snapshot():
    markers = {0: {1: np.zeros(3)}, 1: {1: np.ones(3)}, 2: {1: np.full(3, 5.0), 2: np.ones(3)}}
    snap = calibrate.median_snapshot(markers, [0, 1, 2])
    assert np.allclose(snap[1], np.ones(3)) and np.allclose(snap[2], np.ones(3))
