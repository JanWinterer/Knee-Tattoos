"""calibrate_multi_pose and the estimator's second pass, on a synthetic leg with a known rigid skin slide."""

import dataclasses

import numpy as np
import pytest
from multi_pose_test_data import (
    NO_SLIDE,
    ROTATION_SLIDE,
    SEGMENT_MAP,
    SIDE,
    SLIDE,
    TRANSLATION_SLIDE,
    calibrate,
    knee_error,
    leg,
)

from calibrated_kabsch.core.calibration import calibrate_oracle, save
from calibrated_kabsch.core.calibration.multi_pose import (
    MODES,
    MultiPoseCalibration,
    MultiPoseConfig,
    calibrate_multi_pose,
    load_multi_pose,
)
from calibrated_kabsch.core.calibration.multi_pose.modes import AverageMode
from calibrated_kabsch.core.estimate import estimate_frame, estimate_sequence

ALL_MODES = (
    [MultiPoseConfig(mode=name) for name in MODES]
    + [MultiPoseConfig(mode='nearest', distance=distance) for distance in ('rotation_geodesic', 'point_displacement')]
    + [MultiPoseConfig(mode='weighted', kernel='inverse_distance'), MultiPoseConfig(mode='auto')]
)


@pytest.mark.parametrize('config', ALL_MODES, ids=lambda c: c.label())
def test_without_skin_slide_every_variant_is_exact(config):
    calibration = calibrate(NO_SLIDE, config)
    for flexion, extra in ((0, {}), (45, {}), (90, {'ie_deg': 8.0}), (110, {'varus_deg': 3.0})):
        rotation_deg, translation_mm = knee_error(calibration, flexion, NO_SLIDE, **extra)
        assert rotation_deg < 1e-6 and translation_mm < 1e-6


@pytest.mark.parametrize('mode', ['nearest', 'weighted', 'interp'])
def test_local_modes_are_exact_at_calibration_flexions(mode):
    calibration = calibrate(SLIDE, MultiPoseConfig(mode=mode, kernel_bandwidth=1e-3))
    for flexion in (0.0, 30.0, 60.0, 90.0):
        rotation_deg, translation_mm = knee_error(calibration, flexion, SLIDE)
        assert rotation_deg < 1e-6 and translation_mm < 1e-6, flexion


def test_reference_and_average_are_not_exact_with_a_slide():
    for mode in ('reference', 'avg'):
        calibration = calibrate(SLIDE, MultiPoseConfig(mode=mode))
        assert knee_error(calibration, 90.0, SLIDE)[1] > 1.0, mode


@pytest.mark.parametrize('slide', [SLIDE, TRANSLATION_SLIDE, ROTATION_SLIDE], ids=['both', 'translation', 'rotation'])
def test_interp_beats_average_and_reference_between_poses(slide):
    """A slide linear in flexion is what interpolation over flexion models; avg and reference do not. A pure
    rotation slide turns the clusters about the bone origins (at the knee), so it shows in the rotation error
    only; a pure translation slide mostly in the translation error. Both are compared."""
    errors = {
        mode: np.mean(
            [
                knee_error(calibrate(slide, MultiPoseConfig(mode=mode)), flexion, slide)
                for flexion in (15.0, 45.0, 75.0)
            ],
            axis=0,
        )
        for mode in ('reference', 'avg', 'interp')
    }
    for other in ('avg', 'reference'):
        assert np.all(errors['interp'] <= errors[other] + 1e-9), other  # never worse, in rotation and translation
        assert np.any(errors['interp'] < errors[other] - 1e-3), other  # and clearly better in at least one


def test_reference_mode_equals_the_single_pose_oracle():
    multi = calibrate(SLIDE, MultiPoseConfig(mode='reference'))
    markers0, bones0, _ = leg(0.0, SLIDE)
    single = calibrate_oracle(markers0, SEGMENT_MAP, bones0['FEMUR'], bones0['TIBIA'], SIDE, 0)
    for flexion in (20.0, 75.0):
        markers, _, _ = leg(flexion, SLIDE)
        np.testing.assert_allclose(
            estimate_frame(markers, SEGMENT_MAP, multi).T_FT,
            estimate_frame(markers, SEGMENT_MAP, single).T_FT,
            atol=1e-12,
        )


def test_second_pass_keeps_the_tattoo_fits_and_records_the_first_pass():
    calibration = calibrate(SLIDE, MultiPoseConfig(mode='interp'))
    markers, _, _ = leg(45.0, SLIDE)
    result = estimate_frame(markers, SEGMENT_MAP, calibration)
    average = calibrate(SLIDE, MultiPoseConfig(mode='avg'))
    np.testing.assert_allclose(result.T_FT_first_pass, estimate_frame(markers, SEGMENT_MAP, average).T_FT_first_pass)
    for seg in ('FEMUR', 'TIBIA'):
        np.testing.assert_allclose(result.B[seg], result.M[seg] @ calibration.reference(seg, result.T_FT_first_pass)[1])
    assert result.calibration_info['nearest_calibration_pose'] in (1, 2)
    assert result.calibration_info['outside_calibrated_flexion'] is False


def test_single_pose_calibration_runs_one_pass():
    markers0, bones0, _ = leg(0.0, SLIDE)
    single = calibrate_oracle(markers0, SEGMENT_MAP, bones0['FEMUR'], bones0['TIBIA'], SIDE, 0)
    result = estimate_frame(leg(45.0, SLIDE)[0], SEGMENT_MAP, single)
    assert result.T_FT_first_pass is None and result.calibration_info == {}


def test_results_table_columns_only_for_pose_dependent_calibrations():
    markers = {f: leg(flexion, SLIDE)[0] for f, flexion in enumerate((10.0, 50.0, 100.0))}
    multi = estimate_sequence(markers, SEGMENT_MAP, calibrate(SLIDE, MultiPoseConfig(mode='interp')))
    assert multi['outside_calibrated_flexion'].tolist() == [False, False, True]
    assert multi['nearest_calibration_pose'].tolist() == [0, 2, 3]
    markers0, bones0, _ = leg(0.0, SLIDE)
    single = estimate_sequence(
        markers, SEGMENT_MAP, calibrate_oracle(markers0, SEGMENT_MAP, bones0['FEMUR'], bones0['TIBIA'], SIDE, 0)
    )
    assert 'flexion_first_pass_deg' not in single.columns


def test_with_config_and_with_mode_change_the_mode_without_calibrating_again():
    calibration = calibrate(SLIDE, MultiPoseConfig(mode='avg'))
    interp = calibration.with_config(MultiPoseConfig(mode='interp'))
    assert interp.poses is calibration.poses and interp.mode_name == 'interp' and calibration.mode_name == 'avg'
    assert knee_error(interp, 45.0, SLIDE)[1] < knee_error(calibration, 45.0, SLIDE)[1]

    class FirstPoseOnly:  # any object with reference_frame(seg, knee_pose, poses) can be a mode
        name = 'first_pose_only'

        def reference_frame(self, segment, knee_pose, poses):
            return poses.reference_frames[segment][0]

    custom = calibration.with_mode(FirstPoseOnly())
    assert custom.mode_name == 'first_pose_only' and 'first_pose_only' in custom.loo_scores
    reference = calibration.with_config(MultiPoseConfig(mode='reference'))
    np.testing.assert_allclose(
        estimate_frame(leg(70.0, SLIDE)[0], SEGMENT_MAP, custom).T_FT,
        estimate_frame(leg(70.0, SLIDE)[0], SEGMENT_MAP, reference).T_FT,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match='reference_pose'):
        calibration.with_config(MultiPoseConfig(reference_pose=1))


def test_auto_uses_the_configured_selector():
    scores_from = calibrate(SLIDE, MultiPoseConfig(mode='auto', selector='fixed', fixed_mode='nearest'))
    assert scores_from.mode_name == 'nearest' and set(scores_from.loo_scores) == set(MODES)
    lowest = calibrate(
        SLIDE, MultiPoseConfig(mode='auto', selector='lowest_loo_error', selector_metric='translation_mm')
    )
    best = min(('avg', 'nearest', 'weighted', 'interp'), key=lambda name: lowest.loo_scores[name].translation_mm)
    assert lowest.mode_name == best
    rule = calibrate(
        SLIDE,
        MultiPoseConfig(
            mode='auto', selector='design_rule', design_rule_rotation_deg=1e-9, design_rule_translation_mm=1e-9
        ),
    )
    assert rule.mode_name == 'avg'  # interp's prediction is not exact here, so the check fails
    two_poses = calibrate(SLIDE, MultiPoseConfig(mode='auto', fallback_mode='reference'), flexions_deg=(0.0, 90.0))
    assert two_poses.mode_name == 'reference'  # nothing to hold out: the fallback


def test_label_names_the_mode_and_tracking_only():
    label = calibrate(SLIDE, MultiPoseConfig(mode='auto', selector='fixed', fixed_mode='interp')).label
    assert 'TRACKING-ONLY' in label and 'auto -> interp' in label and '4 poses' in label


def test_save_and_load_round_trip(tmp_path):
    calibration = calibrate(
        SLIDE, MultiPoseConfig(mode='weighted', distance='point_displacement', kernel_bandwidth=30.0)
    )
    save(calibration, tmp_path / 'calib.json')
    loaded = load_multi_pose(tmp_path / 'calib.json')
    assert isinstance(loaded, MultiPoseCalibration) and loaded.config == calibration.config
    assert loaded.mode_name == 'weighted'
    markers = leg(52.0, SLIDE)[0]
    np.testing.assert_allclose(
        estimate_frame(markers, SEGMENT_MAP, loaded).T_FT,
        estimate_frame(markers, SEGMENT_MAP, calibration).T_FT,
        atol=1e-12,
    )
    from calibrated_kabsch.core.calibration import load

    with pytest.raises(ValueError, match='multi-pose'):
        load(tmp_path / 'calib.json')


def test_a_pose_that_cannot_be_fitted_is_reported_by_name():
    legs = [leg(flexion, SLIDE) for flexion in (0.0, 45.0)]
    snapshots = [legs[0][0], {mid: p for mid, p in legs[1][0].items() if mid < 202}]  # all thigh, 2 shank tattoos
    with pytest.raises(ValueError, match="'bent'.*TIBIA.*TOO_FEW"):
        calibrate_multi_pose(snapshots, [bones for _, bones, _ in legs], SEGMENT_MAP, SIDE, labels=['straight', 'bent'])


def test_inputs_are_checked():
    markers, bones, _ = leg(0.0, SLIDE)
    with pytest.raises(ValueError, match='one bone-frame set per snapshot'):
        calibrate_multi_pose([markers, markers], [bones], SEGMENT_MAP, SIDE)
    with pytest.raises(ValueError, match='reference_pose 3'):
        calibrate_multi_pose([markers], [bones], SEGMENT_MAP, SIDE, MultiPoseConfig(reference_pose=3))


def test_one_pose_gives_the_single_pose_result():
    one = calibrate(SLIDE, MultiPoseConfig(mode='interp'), flexions_deg=(0.0,))
    for mode in MODES:
        variant = one.with_config(dataclasses.replace(one.config, mode=mode))
        markers = leg(40.0, SLIDE)[0]
        np.testing.assert_allclose(
            estimate_frame(markers, SEGMENT_MAP, variant).T_FT,
            estimate_frame(markers, SEGMENT_MAP, one.with_mode(AverageMode())).T_FT,
            atol=1e-9,
        )
