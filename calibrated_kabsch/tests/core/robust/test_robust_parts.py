"""The building blocks of the robust fit on their own: scale (test 5), weight steps (test 4), the distance
pre-gate (test 3b), the residual gate, and which steps a RobustConfig includes."""

import numpy as np
import pytest
from robust_test_data import make_cluster, moved_cluster, some_motion

from calibrated_kabsch.core.rigid_transforms import kabsch
from calibrated_kabsch.core.robust import RobustConfig
from calibrated_kabsch.core.robust.fit import residual_norms_mm
from calibrated_kabsch.core.robust.scale import MAD_TO_STANDARD_DEVIATION, robust_scale_mm
from calibrated_kabsch.core.robust.steps import DistancePregate, HuberWeights, ResidualGate, TukeyWeights
from calibrated_kabsch.core.robust.steps.distance_pregate import median_distance_changes_mm, pairwise_distances_m
from calibrated_kabsch.core.robust.steps.huber import HUBER_CONSTANT, huber_weights
from calibrated_kabsch.core.robust.steps.tukey import TUKEY_CONSTANT, tukey_weights

# --- test 5: scale -------------------------------------------------------------------------------------------


def test_scale_matches_hand_computation():
    values_mm = np.array([1.0, 3.0, 2.0, 10.0, 4.0])
    # by hand: |values| sorted 1, 2, 3, 4, 10 -> median 3 -> 1.4826 * 3
    assert robust_scale_mm(values_mm, scale_floor_mm=0.1) == pytest.approx(1.4826 * 3.0, abs=1e-12)
    assert MAD_TO_STANDARD_DEVIATION == 1.4826


def test_scale_even_count_and_negative_values():
    # median of |-2|, 4, 6, 8 is (4 + 6) / 2 = 5
    assert robust_scale_mm(np.array([-2.0, 4.0, 6.0, 8.0]), 0.1) == pytest.approx(1.4826 * 5.0)


def test_scale_floor_applies():
    assert robust_scale_mm(np.array([1e-9, 2e-9, 3e-9]), scale_floor_mm=1.7) == 1.7
    assert robust_scale_mm(np.zeros(4), scale_floor_mm=0.5) == 0.5
    assert robust_scale_mm(np.array([10.0, 10.0]), scale_floor_mm=0.5) == pytest.approx(14.826)


def test_scale_ignores_one_outlier():
    assert robust_scale_mm(np.array([1.0, 1.0, 1.0, 1.0, 500.0]), 0.1) == pytest.approx(1.4826)


def test_scale_needs_values():
    with pytest.raises(ValueError, match='at least one value'):
        robust_scale_mm(np.array([]), 1.0)


# --- test 4: weight functions --------------------------------------------------------------------------------

SCALED = np.linspace(-10.0, 10.0, 401)


def test_huber_is_one_inside_and_falls_outside():
    weights = huber_weights(SCALED)
    inside = np.abs(SCALED) <= HUBER_CONSTANT
    assert np.all(weights[inside] == 1.0)
    assert np.all(weights[~inside] < 1.0) and np.all(weights > 0.0)
    assert huber_weights(np.array([2 * HUBER_CONSTANT]))[0] == pytest.approx(0.5)


def test_tukey_is_zero_beyond_constant():
    weights = tukey_weights(SCALED)
    assert np.all(weights[np.abs(SCALED) >= TUKEY_CONSTANT] == 0.0)
    assert tukey_weights(np.array([0.0]))[0] == 1.0
    assert tukey_weights(np.array([TUKEY_CONSTANT / 2]))[0] == pytest.approx((1 - 0.25) ** 2)


@pytest.mark.parametrize('step', [HuberWeights(), TukeyWeights(), ResidualGate()], ids=lambda step: step.name)
def test_weights_monotone_bounded_symmetric_vectorised(step):
    function = step.weights
    positive = np.linspace(0.0, 20.0, 500)
    weights = function(positive)
    assert weights.shape == positive.shape
    assert np.all((weights >= 0.0) & (weights <= 1.0))
    assert np.all(np.diff(weights) <= 0.0)  # never increases with the residual
    np.testing.assert_array_equal(function(-positive), weights)  # only the size of the residual counts
    matrix = np.arange(12.0).reshape(3, 4)
    assert function(matrix).shape == (3, 4)


def test_custom_tuning_constant():
    assert huber_weights(np.array([2.0]), tuning_constant=1.0)[0] == pytest.approx(0.5)
    assert tukey_weights(np.array([2.0]), tuning_constant=2.0)[0] == 0.0
    assert HuberWeights(1.0).weights(np.array([2.0]))[0] == pytest.approx(0.5)
    assert TukeyWeights(2.0).weights(np.array([2.0]))[0] == 0.0


# --- test 3b: distance pre-gate ------------------------------------------------------------------------------


def test_pairwise_distances():
    points = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 1.0]])
    distances = pairwise_distances_m(points)
    assert distances[0, 1] == 5.0 and distances[1, 0] == 5.0 and distances[0, 2] == 1.0
    assert np.all(np.diag(distances) == 0.0)


def test_pregate_drops_the_tattoo_that_moved_against_the_others():
    cluster = make_cluster(8)
    motion = some_motion()
    # 15 mm (a test setting) along the cluster's long axis (bone z), carried into the current pose. The
    # pre-gate sees displacements along the directions between tattoos; see
    # test_pregate_barely_sees_a_shift_across_the_cluster for the other case.
    shift_m = motion[:3, :3] @ np.array([0.0, 0.0, 0.015])
    current = moved_cluster(cluster, motion, noise_mm=0.3, seed=2, displaced={5: shift_m})
    kept = DistancePregate().keep(cluster, current)
    assert not kept[5]
    assert kept.sum() == 7


def test_pregate_barely_sees_a_shift_across_the_cluster():
    """Documented weakness: a shift perpendicular to most tattoo-to-tattoo directions changes the distances
    only a little (second order), so the pre-gate sees much less than the shift. Records, does not tune."""
    cluster = make_cluster(8)
    motion = some_motion()
    along_mm = median_distance_changes_mm(
        cluster, moved_cluster(cluster, motion, displaced={5: motion[:3, :3] @ np.array([0.0, 0.0, 0.015])})
    )[5]
    across_mm = median_distance_changes_mm(
        cluster, moved_cluster(cluster, motion, displaced={5: motion[:3, :3] @ np.array([-0.0063, 0.0136, 0.0])})
    )[5]  # 15 mm, roughly outward from the skin
    assert across_mm < along_mm


@pytest.mark.parametrize('seed', range(5))
def test_pregate_is_invariant_to_a_rigid_motion(seed):
    cluster = make_cluster(8, seed=seed)
    current = moved_cluster(cluster, some_motion(seed))
    assert DistancePregate().keep(cluster, current).all()
    assert median_distance_changes_mm(cluster, current).max() < 1e-9


def test_pregate_keeps_all_with_camera_noise_only():
    cluster = make_cluster(8)
    current = moved_cluster(cluster, some_motion(), noise_mm=0.5, seed=4)
    assert DistancePregate().keep(cluster, current).all()


def test_pregate_cannot_tell_with_three_tattoos():
    """Documented weakness: with 3 tattoos one bad tattoo changes 2 of 3 distances; nothing is dropped."""
    cluster = make_cluster(3)
    current = moved_cluster(cluster, some_motion(), displaced={0: np.array([0.02, 0.0, 0.0])})
    assert DistancePregate().keep(cluster, current).all()


def test_pregate_with_fewer_than_two_tattoos_keeps_all():
    one = np.zeros((1, 3))
    assert DistancePregate().keep(one, one + 1.0).tolist() == [True]
    assert DistancePregate().keep(np.zeros((0, 3)), np.zeros((0, 3))).shape == (0,)


# --- residual gate -------------------------------------------------------------------------------------------


def test_residual_norms_and_gate():
    cluster = make_cluster(8)
    current = moved_cluster(cluster, some_motion(), displaced={2: np.array([0.0, 0.0, 0.01])})
    transform = kabsch(cluster[np.arange(8) != 2], current[np.arange(8) != 2])  # fitted without the bad one
    residuals_mm = residual_norms_mm(transform, cluster, current)
    assert residuals_mm[2] == pytest.approx(10.0, abs=1e-6)
    assert np.delete(residuals_mm, 2).max() < 1e-9
    weights = ResidualGate(factor=3.0).weights(residuals_mm / 1.0)  # robust scale 1 mm
    assert weights.tolist() == [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]


# --- which steps a configuration includes ----------------------------------------------------------------------


def test_steps_follow_the_switches_and_carry_the_settings():
    assert RobustConfig().steps().names == ()
    steps = RobustConfig(
        use_distance_pregate=True,
        pregate_factor=2.5,
        scale_floor_mm=1.0,
        use_residual_gate=True,
        residual_gate_factor=4.0,
        weight_function='tukey',
        tuning_constant=3.0,
    ).steps()
    assert steps.before_fit == (DistancePregate(factor=2.5, scale_floor_mm=1.0),)
    assert steps.reweighting == (ResidualGate(factor=4.0), TukeyWeights(tuning_constant=3.0))
    assert RobustConfig(weight_function='huber').steps().reweighting == (HuberWeights(),)
