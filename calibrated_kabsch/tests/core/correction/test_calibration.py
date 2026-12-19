"""CorrectionCalibration (core/correction/calibration.py) and the hold order (holds.py) on a hand-made knee: tattoos
on two rigid clusters, the tibia rotated about X; each hold measures a bone pose off the Kabsch pose by a known twist.
"""

import dataclasses

import numpy as np
import pytest

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration import Calibration
from calibrated_kabsch.core.correction import calibration as cc
from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.holds import Hold, order_holds
from calibrated_kabsch.core.correction.model import CorrectionModel
from calibrated_kabsch.core.correction.noise import PredictiveNoise
from calibrated_kabsch.core.correction.piecewise import PiecewiseLinearCorrection
from calibrated_kabsch.core.correction.residual import ResidualPrior
from calibrated_kabsch.core.correction.se3 import se3_exp
from calibrated_kabsch.core.correction.store import FittedCorrection
from calibrated_kabsch.core.estimate import estimate_frame, results_table
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T

SEGS = ('FEMUR', 'TIBIA')
ORDER = (90.0, 30.0, 60.0, 110.0, 15.0)
IDS = {'FEMUR': (1, 2, 3, 4, 5), 'TIBIA': (11, 12, 13, 14, 15)}
SEGMENT_MAP = {i: (seg, True) for seg, ids in IDS.items() for i in ids}
RNG = np.random.default_rng(3)
P0 = {
    seg: {i: RNG.normal(0.0, 0.05, 3) + (0, 0, 0.2 if seg == 'FEMUR' else -0.2) for i in ids}
    for seg, ids in IDS.items()
}
BASE = Calibration(P0, {seg: np.eye(4) for seg in SEGS}, 'oracle', 'right', 0)


def rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    T = np.eye(4)
    T[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return T


def markers_at(deg: float, drop=()) -> dict[int, np.ndarray]:
    """Femur still, tibia tattoos rotated about X by deg."""
    out = {i: p for i, p in P0['FEMUR'].items()}
    out.update({i: apply_T(rot_x(deg), p[None])[0] for i, p in P0['TIBIA'].items()})
    return {i: p for i, p in out.items() if i not in drop}


def twist(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 0.01, 6)


def hold(index: int, deg: float, nominal: float | None = None) -> Hold:
    """One frame; measured bone pose = Kabsch pose (identity femur, rot_x tibia) @ se3_exp(known twist)."""
    bone = {'FEMUR': se3_exp(twist(index))[None], 'TIBIA': (rot_x(deg) @ se3_exp(twist(100 + index)))[None]}
    return Hold(index, (index,), deg if nominal is None else nominal, (markers_at(deg),), bone, 'test', oracle=False)


HOLDS = [hold(0, 0.0), hold(1, 30.0), hold(2, 91.0), hold(3, 60.0)]


def fitted(tau) -> FittedCorrection:
    basis = FlexionBasis((0.0, 40.0, 80.0, 120.0))
    models = {}
    for k in range(4):
        rng = np.random.default_rng(k)
        size = 6 * basis.size
        a = rng.normal(0.0, 0.01, (size, size))
        mean = {seg: rng.normal(0.0, 0.01, size) for seg in SEGS}
        cov = {seg: a @ a.T for seg in SEGS}
        noise = {seg: 1e-6 * np.eye(6) for seg in SEGS}
        models[k] = CorrectionModel(basis, mean, cov, noise, f'K = {k}', FlexionBand.of([-5.0, 115.0]))
    prior = ResidualPrior(models, 'test prior').scaled_per_k({k: (tau, 1.0) for k in models})
    fit = {'method': 'test', 'hold_order_deg': list(ORDER)}
    return FittedCorrection(prior, ORDER, fit, ('linear_rigid',), label='test model', residual_gate_mm={'TIBIA': 0.5})


def test_order_holds_uses_the_nominal_flexion():
    ordered = order_holds(HOLDS, ORDER)
    assert [h.index for h in ordered] == [0, 2, 1, 3]  # 90 (91 within 2.5), 30, 60; no 110 or 15
    assert [h.index for h in order_holds([*HOLDS, hold(4, 50.0)], ORDER)] == [0, 2, 1, 3]  # 50 deg: no angle
    with pytest.raises(ValueError, match='no reference hold'):
        order_holds(HOLDS[1:], ORDER)
    with pytest.raises(ValueError, match='all within'):
        order_holds([*HOLDS, hold(5, 29.0)], ORDER)


def test_tau_zero_in_every_dof_gives_holds_only():
    calib = cc.calibrate_correction(BASE, fitted((0.0,) * 6), HOLDS, SEGMENT_MAP, k=2)
    assert calib.correction.residual is None and calib.holds_used == (0, 2, 1)
    twists = cc.hold_twists([HOLDS[i] for i in (0, 2, 1)], SEGMENT_MAP, BASE)
    line = PiecewiseLinearCorrection.from_holds(
        [h.flexion_deg for h in twists], {seg: np.array([h.y[seg] for h in twists]) for seg in SEGS}, 'line'
    )
    for deg in (0.0, 17.0, 45.0, 91.0, 100.0):
        r = estimate_frame(markers_at(deg), SEGMENT_MAP, calib)
        flexion = calib.flexion(r.T_FT_first_pass)
        for seg in SEGS:
            assert np.allclose(r.B[seg], r.M[seg] @ se3_exp(line.predict(seg, [flexion])[0][0]), atol=1e-12)
        assert r.calibration_info['sd_flexion_deg'] == 0.0 and r.calibration_info['sd_varus_deg'] == 0.0
    for h in (HOLDS[0], HOLDS[2], HOLDS[1]):  # at a hold the corrected bone pose is the measured one
        r = estimate_frame(h.markers[0], SEGMENT_MAP, calib)
        for seg in SEGS:
            assert np.allclose(r.B[seg], h.bone[seg][0], atol=1e-12)


def test_prior_plus_holds_and_its_columns():
    calib = cc.calibrate_correction(BASE, fitted(1.0), HOLDS, SEGMENT_MAP)
    assert calib.k == 3 and calib.correction.residual is not None and calib.depends_on_pose
    frames = [0, 1, 2]
    results = [
        estimate_frame(markers_at(45.0), SEGMENT_MAP, calib),
        estimate_frame(markers_at(45.0, drop=(3,)), SEGMENT_MAP, calib),  # a calibration tattoo unseen
        estimate_frame({}, SEGMENT_MAP, calib),  # nothing seen: failed frame, no second pass
    ]
    df = results_table(frames, results, 'right')
    assert df['status'].tolist() == ['OK', 'OK', 'TOO_FEW']
    assert (df.loc[:1, 'sd_flexion_deg'] > 0).all() and (df.loc[:1, 'sd_varus_deg'] > 0).all()
    assert df.loc[0, 'flags'] == 'CALIB_ORACLE' and df.loc[1, 'flags'] == 'SUBSET_CHANGE;CALIB_ORACLE'
    assert np.isnan(df.loc[2, 'sd_flexion_deg'])
    assert df.loc[0, 'policy_flexion'] == 'REPORT' and df.loc[0, 'policy_varus'] == 'QUALIFY'
    assert df.loc[0, 'policy_ie'] == 'CHANGE_ONLY' and df.loc[0, 'policy_pd'] == 'WITHHOLD'
    d = calib.to_dict()['correction']
    assert d['holds_used'] == [0, 2, 1, 3] and d['flags_not_computed'] == [
        'OUT_OF_HIP_BAND',
        'DEFORM_OOD',
        'STAGE_DRIFT',
    ]


def test_out_of_band_and_high_residual_flags():
    calib = cc.calibrate_correction(BASE, fitted((0.0,) * 6), HOLDS, SEGMENT_MAP, k=1)  # holds 0 and 90 deg
    inside = estimate_frame(markers_at(45.0), SEGMENT_MAP, calib).calibration_info['flags']
    beyond = estimate_frame(markers_at(100.0), SEGMENT_MAP, calib).calibration_info['flags']
    assert 'OUT_OF_FLEX_BAND' not in inside and 'OUT_OF_FLEX_BAND' in beyond
    noisy = markers_at(45.0)
    noisy[11] = noisy[11] + 0.003  # 3 mm off: rms about 1.3 mm, above the 0.5 mm tibia gate
    r = estimate_frame(noisy, SEGMENT_MAP, calib)
    assert r.rms_mm['TIBIA'] > 0.5 and 'HIGH_RESIDUAL' in r.calibration_info['flags'].split(';')
    assert 'CALIB_ORACLE' in inside  # the base calibration is the oracle one


def test_sd_matches_sampling():
    """The delta-method sd of flexion agrees with the spread of corrected knee poses drawn from the posterior."""
    calib = cc.calibrate_correction(BASE, fitted(1.0), HOLDS, SEGMENT_MAP, k=1)
    r = estimate_frame(markers_at(45.0), SEGMENT_MAP, calib)
    flexion = calib.flexion(r.T_FT_first_pass)
    rng = np.random.default_rng(0)
    draws = {}
    for seg in SEGS:
        mean, cov = calib.correction.predict(seg, [flexion])
        draws[seg] = se3_exp(rng.multivariate_normal(mean[0], cov[0], 4000))
    T = inv_T(draws['FEMUR']) @ r.T_FT_first_pass @ draws['TIBIA']
    sampled = np.std(knee_angles.decompose(T, 'right')['flexion_deg'])
    assert r.calibration_info['sd_flexion_deg'] == pytest.approx(sampled, rel=0.1)


def test_asked_k_must_be_usable_and_fitted():
    with pytest.raises(ValueError, match='4 extra holds asked for, 3 usable'):
        cc.calibrate_correction(BASE, fitted(1.0), HOLDS, SEGMENT_MAP, k=4)
    with pytest.raises(ValueError, match='different noise sd'):
        noisy = [Hold(**{**h.__dict__, 'noise_sd': (0.01,) * 6}) for h in HOLDS[:2]] + HOLDS[2:]
        cc.calibrate_correction(BASE, fitted(1.0), noisy, SEGMENT_MAP, k=3)


def test_every_frame_failing_gives_the_plain_columns():
    """No frame reaches the second pass: no first-pass or calibration columns, as before M11."""
    calib = cc.calibrate_correction(BASE, fitted(1.0), HOLDS, SEGMENT_MAP, k=1)
    df = results_table([0, 1], [estimate_frame({}, SEGMENT_MAP, calib) for _ in range(2)], 'right')
    assert 'flexion_first_pass_deg' not in df.columns and 'flags' not in df.columns
    assert df['status'].tolist() == ['TOO_FEW', 'TOO_FEW']


def test_dof_sd_equals_posterior_sd_per_frame():
    """The batched delta method (M13 coverage) gives the per-frame posterior_sd for every frame."""
    calib = cc.calibrate_correction(BASE, fitted(1.0), HOLDS, SEGMENT_MAP, k=1)
    poses = np.stack([estimate_frame(markers_at(deg), SEGMENT_MAP, calib).T_FT_first_pass for deg in (5, 45, 100)])
    flexion = [calib.flexion(T) for T in poses]
    batched = cc.dof_sd(calib.correction, 'right', poses, flexion)
    for n, T in enumerate(poses):
        one = calib.posterior_sd(T)
        for dof in cc.SD_DOFS:
            assert batched[dof][n] == pytest.approx(one[dof], rel=1e-9, abs=1e-12)
    assert batched['flexion_deg'].min() > 0  # tau 1: a real posterior, so the test can fail


def test_predictive_sd_adds_the_noise_of_its_k_and_band():
    """M13b: with a noise, describe reports sqrt(posterior sd^2 + noise variance of its K and band); without one,
    the posterior sd as before."""
    var = {k: {'flexion_deg': np.array([1.0, 4.0]), 'varus_deg': np.array([0.25, 9.0])} for k in range(4)}
    noisy = dataclasses.replace(fitted(1.0), noise=PredictiveNoise((-90.0, -30.0, 120.0), var, 'test'))
    for deg, band in ((45.0, 0), (10.0, 1)):  # first-pass flexion -45 and -10 deg here
        plain = estimate_frame(
            markers_at(deg), SEGMENT_MAP, cc.calibrate_correction(BASE, fitted(1.0), HOLDS, SEGMENT_MAP, k=1)
        )
        calib = cc.calibrate_correction(BASE, noisy, HOLDS, SEGMENT_MAP, k=1)
        r = estimate_frame(markers_at(deg), SEGMENT_MAP, calib)
        post = calib.posterior_sd(r.T_FT_first_pass)
        assert plain.calibration_info['sd_flexion_deg'] == post['flexion_deg']
        for dof in ('flexion_deg', 'varus_deg'):
            want = np.sqrt(post[dof] ** 2 + var[1][dof][band])
            assert r.calibration_info[f'sd_{dof}'] == pytest.approx(want, rel=1e-12)
    assert 'predictive' in calib.to_dict()['correction']['sd']
