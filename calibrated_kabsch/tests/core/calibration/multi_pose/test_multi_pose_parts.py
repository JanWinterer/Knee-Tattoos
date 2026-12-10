"""The parts of the multi-pose calibration on their own: distances, kernels, modes, leave-one-out, selectors."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration.multi_pose.distances import (FlexionDistance, PointDisplacementDistance,
                                                                     RotationGeodesicDistance, WeightedDofDistance)
from calibrated_kabsch.core.calibration.multi_pose.kernels import GaussianKernel, InverseDistanceKernel
from calibrated_kabsch.core.calibration.multi_pose.leave_one_out import (LeaveOneOutScore, held_out_positions,
                                                                         leave_one_out_scores)
from calibrated_kabsch.core.calibration.multi_pose.modes import (AverageMode, InterpolatedMode, NearestMode,
                                                                 ReferenceMode, WeightedMode)
from calibrated_kabsch.core.calibration.multi_pose.selectors import (DesignRuleSelector, FixedSelector,
                                                                     LowestLooErrorSelector)
from calibrated_kabsch.core.rigid_transforms import interpolate_pose, make_T, mean_pose

from multi_pose_test_data import NO_SLIDE, SIDE, SLIDE, calibrate, relative

POINTS_M = np.array([[0.05, 0.0, -0.10], [-0.04, 0.03, -0.25], [0.0, -0.05, -0.30]])
DISTANCES = [FlexionDistance(SIDE), RotationGeodesicDistance(), PointDisplacementDistance(POINTS_M),
             WeightedDofDistance(SIDE, {'flexion_deg': 1.0, 'ie_deg': 0.5})]


def knee(**values) -> np.ndarray:
    return knee_angles.compose(side=SIDE, **values)


# --- distances -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('distance', DISTANCES, ids=lambda d: d.name)
def test_distance_is_zero_to_itself_and_positive_otherwise(distance):
    poses = np.stack([knee(flexion_deg=40, ie_deg=5), knee(flexion_deg=60, ie_deg=5)])
    values = distance.between(poses[0], poses)
    assert values.shape == (2,) and values[0] == pytest.approx(0.0, abs=1e-6) and values[1] > 1.0


def test_flexion_and_geodesic_agree_on_pure_flexion():
    poses = np.stack([knee(flexion_deg=flexion) for flexion in (0, 30, 90)])
    now = knee(flexion_deg=45)
    np.testing.assert_allclose(FlexionDistance(SIDE).between(now, poses), [45, 15, 45], atol=1e-9)
    np.testing.assert_allclose(RotationGeodesicDistance().between(now, poses), [45, 15, 45], atol=1e-6)


def test_flexion_ignores_a_rotation_stress_the_geodesic_sees():
    """The case from the plan: same flexion, 10 deg internal rotation stress."""
    calibration = knee(flexion_deg=90)[None]
    stressed = knee(flexion_deg=90, ie_deg=10)
    assert FlexionDistance(SIDE).between(stressed, calibration)[0] == pytest.approx(0.0, abs=1e-9)
    assert RotationGeodesicDistance().between(stressed, calibration)[0] == pytest.approx(10.0, abs=1e-6)


def test_point_displacement_of_a_pure_translation_is_its_length():
    calibration = np.eye(4)[None]
    shifted = make_T(translation=[0.003, -0.004, 0.0])
    assert PointDisplacementDistance(POINTS_M).between(shifted, calibration)[0] == pytest.approx(5.0)


def test_point_displacement_matches_its_closed_form():
    """d^2 = |(R - I) c + t|^2 + trace((R - I)^T (R - I) C), with C the covariance of the points."""
    rng = np.random.default_rng(1)
    calibration = make_T(Rotation.random(random_state=2).as_matrix(), rng.normal(size=3) * 0.01)
    now = make_T(Rotation.random(random_state=3).as_matrix(), rng.normal(size=3) * 0.01)
    E = relative(calibration, now)
    difference = E[:3, :3] - np.eye(3)
    centroid = POINTS_M.mean(axis=0)
    covariance = (POINTS_M - centroid).T @ (POINTS_M - centroid) / len(POINTS_M)
    closed_form_mm = np.sqrt(np.sum((difference @ centroid + E[:3, 3]) ** 2)
                             + np.trace(difference.T @ difference @ covariance)) * 1000.0
    assert PointDisplacementDistance(POINTS_M).between(now, calibration[None])[0] == pytest.approx(closed_form_mm)


def test_weighted_dof_with_only_flexion_is_the_flexion_distance():
    poses = np.stack([knee(flexion_deg=10, ie_deg=3), knee(flexion_deg=70, varus_deg=2)])
    now = knee(flexion_deg=33, ie_deg=-4)
    np.testing.assert_allclose(WeightedDofDistance(SIDE, {'flexion_deg': 1.0}).between(now, poses),
                               FlexionDistance(SIDE).between(now, poses), atol=1e-9)
    with_rotation = WeightedDofDistance(SIDE, {'flexion_deg': 1.0, 'ie_deg': 0.5}).between(now, poses)
    assert with_rotation[0] == pytest.approx(np.hypot(23.0, 7.0 / 0.5), abs=1e-6)


@pytest.mark.parametrize('scales, message', [({}, 'at least one'), ({'twist_deg': 1.0}, 'unknown value'),
                                             ({'ie_deg': 0.0}, 'above 0')])
def test_weighted_dof_rejects_bad_scales(scales, message):
    with pytest.raises(ValueError, match=message):
        WeightedDofDistance(SIDE, scales)


# --- kernels ---------------------------------------------------------------------------------------------------

DISTANCE_VALUES = np.array([3.0, 0.5, 12.0, 40.0])


@pytest.mark.parametrize('kernel', [GaussianKernel(10.0), InverseDistanceKernel(2.0)], ids=lambda k: k.name)
def test_kernel_weights_sum_to_one_and_favour_close_poses(kernel):
    weights = kernel.weights(DISTANCE_VALUES)
    assert weights.sum() == pytest.approx(1.0) and np.all(weights >= 0)
    assert np.all(np.diff(weights[np.argsort(DISTANCE_VALUES)]) <= 0)  # closer never gets less weight


def test_gaussian_limits_are_nearest_and_average():
    np.testing.assert_allclose(GaussianKernel(1e-3).weights(DISTANCE_VALUES), [0, 1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(GaussianKernel(1e9).weights(DISTANCE_VALUES), 0.25, atol=1e-9)
    far = GaussianKernel(1.0).weights(DISTANCE_VALUES + 1e4)  # every pose far away: no underflow to 0 / 0
    assert far.sum() == pytest.approx(1.0) and far[1] == pytest.approx(1.0)


def test_inverse_distance_special_cases():
    np.testing.assert_allclose(InverseDistanceKernel(2.0).weights(np.array([4.0, 0.0, 1.0])), [0, 1, 0])
    np.testing.assert_allclose(InverseDistanceKernel(0.0).weights(DISTANCE_VALUES), 0.25)
    assert InverseDistanceKernel(500.0).weights(DISTANCE_VALUES)[1] == pytest.approx(1.0)  # no overflow


@pytest.mark.parametrize('make', [lambda: GaussianKernel(0.0), lambda: GaussianKernel(-1.0),
                                  lambda: InverseDistanceKernel(-1.0)])
def test_kernels_reject_bad_settings(make):
    with pytest.raises(ValueError):
        make()


# --- modes -----------------------------------------------------------------------------------------------------

def all_modes(distance=None, kernel=None):
    distance = distance or FlexionDistance(SIDE)
    kernel = kernel or GaussianKernel(20.0)
    return [ReferenceMode(0), AverageMode(), NearestMode(distance), WeightedMode(distance, kernel), InterpolatedMode()]


@pytest.mark.parametrize('mode', all_modes(), ids=lambda m: m.name)
def test_without_skin_slide_every_mode_gives_the_same_frame(mode):
    poses = calibrate(NO_SLIDE).poses
    for seg in ('FEMUR', 'TIBIA'):
        expected = poses.reference_frames[seg][0]
        for flexion in (0, 17, 45, 90, 120):
            np.testing.assert_allclose(mode.reference_frame(seg, knee(flexion_deg=flexion), poses), expected, atol=1e-9)


@pytest.mark.parametrize('mode', [NearestMode(FlexionDistance(SIDE)), WeightedMode(FlexionDistance(SIDE),
                                  GaussianKernel(1e-3)), InterpolatedMode()], ids=lambda m: m.name)
def test_local_modes_are_exact_at_the_calibration_poses(mode):
    poses = calibrate(SLIDE).poses
    for k in range(len(poses)):
        for seg in ('FEMUR', 'TIBIA'):
            np.testing.assert_allclose(mode.reference_frame(seg, poses.knee_poses[k], poses),
                                       poses.reference_frames[seg][k], atol=1e-9)


def test_nearest_switches_halfway_between_poses():
    poses = calibrate(SLIDE).poses
    mode = NearestMode(FlexionDistance(SIDE))
    halfway = (poses.flexion_deg[1] + poses.flexion_deg[2]) / 2
    below = mode.reference_frame('TIBIA', knee(flexion_deg=halfway - 0.1), poses)
    above = mode.reference_frame('TIBIA', knee(flexion_deg=halfway + 0.1), poses)
    np.testing.assert_array_equal(below, poses.reference_frames['TIBIA'][1])
    np.testing.assert_array_equal(above, poses.reference_frames['TIBIA'][2])


def test_weighted_moves_from_nearest_to_average_with_the_bandwidth():
    poses = calibrate(SLIDE).poses
    now = knee(flexion_deg=40)
    nearest = NearestMode(FlexionDistance(SIDE)).reference_frame('FEMUR', now, poses)
    narrow = WeightedMode(FlexionDistance(SIDE), GaussianKernel(1e-3)).reference_frame('FEMUR', now, poses)
    wide = WeightedMode(FlexionDistance(SIDE), GaussianKernel(1e9)).reference_frame('FEMUR', now, poses)
    np.testing.assert_allclose(narrow, nearest, atol=1e-9)
    np.testing.assert_allclose(wide, AverageMode().reference_frame('FEMUR', now, poses), atol=1e-9)


def test_interp_between_poses_and_outside_the_range():
    poses = calibrate(SLIDE).poses
    frames = poses.reference_frames['TIBIA']
    middle = (poses.flexion_deg[1] + poses.flexion_deg[2]) / 2
    np.testing.assert_allclose(InterpolatedMode().reference_frame('TIBIA', knee(flexion_deg=middle), poses),
                               interpolate_pose(frames[1], frames[2], 0.5), atol=1e-9)
    below = InterpolatedMode().reference_frame('TIBIA', knee(flexion_deg=poses.flexion_deg.min() - 20), poses)
    above = InterpolatedMode().reference_frame('TIBIA', knee(flexion_deg=poses.flexion_deg.max() + 20), poses)
    np.testing.assert_allclose(below, frames[np.argmin(poses.flexion_deg)], atol=1e-12)
    np.testing.assert_allclose(above, frames[np.argmax(poses.flexion_deg)], atol=1e-12)


def test_interp_averages_poses_at_the_same_flexion():
    poses = calibrate(SLIDE, flexions_deg=(0.0, 60.0, 60.0, 90.0)).poses
    expected = mean_pose(poses.reference_frames['FEMUR'][[1, 2]])
    np.testing.assert_allclose(InterpolatedMode().reference_frame('FEMUR', poses.knee_poses[1], poses), expected,
                               atol=1e-9)


def test_reference_mode_picks_its_pose_and_is_nan_without_it():
    poses = calibrate(SLIDE).poses
    np.testing.assert_array_equal(ReferenceMode(2).reference_frame('FEMUR', np.eye(4), poses),
                                  poses.reference_frames['FEMUR'][2])
    assert np.isnan(ReferenceMode(2).reference_frame('FEMUR', np.eye(4), poses.subset([0, 1, 3]))).all()


@pytest.mark.parametrize('mode', all_modes(), ids=lambda m: m.name)
def test_pose_weights_sum_to_one(mode):
    poses = calibrate(SLIDE).poses
    for flexion in (-10, 0, 17, 45, 90, 120):
        weights = mode.pose_weights(knee(flexion_deg=flexion), poses)
        assert weights.shape == (len(poses),) and (weights >= 0).all()
        assert np.isclose(weights.sum(), 1.0)


@pytest.mark.parametrize('mode', [ReferenceMode(2), AverageMode(), NearestMode(FlexionDistance(SIDE)),
                                  WeightedMode(FlexionDistance(SIDE), GaussianKernel(20.0))], ids=lambda m: m.name)
def test_pose_weights_give_the_modes_frame(mode):
    """For every mode that is a weighted mean of the B0_k, its weights reproduce its frame."""
    poses = calibrate(SLIDE).poses
    now = knee(flexion_deg=40)
    for seg in ('FEMUR', 'TIBIA'):
        np.testing.assert_allclose(mean_pose(poses.reference_frames[seg], mode.pose_weights(now, poses)),
                                   mode.reference_frame(seg, now, poses), atol=1e-9)


def test_interp_pose_weights_are_the_neighbours_shares():
    poses = calibrate(SLIDE).poses  # flexions in increasing order
    flexions = poses.flexion_deg
    quarter = flexions[1] + 0.25 * (flexions[2] - flexions[1])
    weights = InterpolatedMode().pose_weights(knee(flexion_deg=quarter), poses)
    np.testing.assert_allclose(weights, [0.0, 0.75, 0.25, 0.0], atol=1e-9)
    np.testing.assert_allclose(InterpolatedMode().pose_weights(knee(flexion_deg=flexions.max() + 5), poses),
                               [0.0, 0.0, 0.0, 1.0])
    same = calibrate(SLIDE, flexions_deg=(0.0, 60.0, 60.0, 90.0)).poses
    np.testing.assert_allclose(InterpolatedMode().pose_weights(same.knee_poses[1], same), [0.0, 0.5, 0.5, 0.0],
                               atol=1e-6)


# --- leave-one-pose-out ----------------------------------------------------------------------------------------

def test_held_out_positions():
    poses = calibrate(SLIDE).poses
    assert held_out_positions(poses, 'inner') == [1, 2]
    assert held_out_positions(poses, 'all') == [0, 1, 2, 3]
    assert held_out_positions(calibrate(SLIDE, flexions_deg=(0.0, 90.0)).poses, 'inner') == []
    with pytest.raises(ValueError, match='held_out'):
        held_out_positions(poses, 'middle')


def test_leave_one_out_is_zero_without_slide():
    poses = calibrate(NO_SLIDE).poses
    scores = leave_one_out_scores(poses, {mode.name: mode for mode in all_modes()})
    for name, score in scores.items():
        assert score.n_predicted == 2, name
        assert score.rotation_deg < 1e-6 and score.translation_mm < 1e-6, name


def test_leave_one_out_scores_interp_better_than_avg_on_a_linear_slide():
    poses = calibrate(SLIDE).poses
    scores = leave_one_out_scores(poses, {'avg': AverageMode(), 'interp': InterpolatedMode()})
    assert scores['interp'].translation_mm < scores['avg'].translation_mm
    assert scores['interp'].rotation_deg < scores['avg'].rotation_deg
    assert [row[0] for row in scores['interp'].per_pose] == [1, 2]


def test_leave_one_out_with_two_poses_has_no_scores():
    poses = calibrate(SLIDE, flexions_deg=(0.0, 90.0)).poses
    score = leave_one_out_scores(poses, {'interp': InterpolatedMode()})['interp']
    assert score.n_predicted == 0 and np.isnan(score.translation_mm)


def test_reference_mode_skips_the_held_out_reference_pose():
    poses = calibrate(SLIDE).poses
    score = leave_one_out_scores(poses, {'reference': ReferenceMode(1)}, held_out='all')['reference']
    assert score.n_predicted == 3 and 1 not in [row[0] for row in score.per_pose]


# --- selectors -------------------------------------------------------------------------------------------------

SCORES = {'avg': LeaveOneOutScore(1.0, 5.0, 2), 'interp': LeaveOneOutScore(0.5, 2.0, 2),
          'nearest': LeaveOneOutScore(0.1, 3.0, 2), 'weighted': LeaveOneOutScore(float('nan'), float('nan'), 0)}


def test_fixed_selector():
    assert FixedSelector('nearest').choose(SCORES) == 'nearest'


def test_lowest_loo_error_selector():
    assert LowestLooErrorSelector(metric='translation_mm').choose(SCORES) == 'interp'
    assert LowestLooErrorSelector(metric='rotation_deg').choose(SCORES) == 'nearest'
    assert LowestLooErrorSelector(candidates=('avg', 'weighted')).choose(SCORES) == 'avg'
    assert LowestLooErrorSelector(candidates=('weighted',), fallback_mode='reference').choose(SCORES) == 'reference'
    with pytest.raises(ValueError, match='metric'):
        LowestLooErrorSelector(metric='rms')


def test_design_rule_selector():
    assert DesignRuleSelector(1.0, 2.5).choose(SCORES) == 'interp'
    assert DesignRuleSelector(1.0, 1.5).choose(SCORES) == 'avg'
    assert DesignRuleSelector(0.4, 2.5).choose(SCORES) == 'avg'
    assert DesignRuleSelector(1.0, 2.5, pass_mode='weighted', fallback_mode='reference').choose(SCORES) == 'reference'
    with pytest.raises(ValueError, match='noise-only'):
        DesignRuleSelector(None, 2.0)
