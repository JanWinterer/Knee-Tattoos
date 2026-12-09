"""robust_fit on one segment: clean data (test 2), one gross outlier (test 3), convergence (test 7),
determinism and marker order (test 8), and failures when too few tattoos are kept."""
import dataclasses

import numpy as np
import pytest

from calibrated_kabsch.core.rigid_transforms import kabsch, rot_error_deg
from calibrated_kabsch.core.robust import RobustConfig, robust_fit
from calibrated_kabsch.core.robust.fit import kept_points_status
from calibrated_kabsch.core.robust.presets import PRESETS

from robust_test_data import CAMERA_NOISE_MM, make_cluster, moved_cluster, some_motion

IDS = np.arange(100, 108)
OUTLIER_ROW = 5
OUTLIER_MM = 20.0  # test setting: about the largest outlier seen on the real recording (sim/scenario.NOISE)


def outlier_case(seed: int = 0):
    """8 tattoos with camera noise, one moved by OUTLIER_MM along the cluster's long axis."""
    cluster = make_cluster(8)
    motion = some_motion()
    shift_m = motion[:3, :3] @ np.array([0.0, 0.0, OUTLIER_MM / 1000.0])
    current = moved_cluster(cluster, motion, noise_mm=CAMERA_NOISE_MM, seed=seed, displaced={OUTLIER_ROW: shift_m})
    return cluster, current, motion


# --- test 2: clean data --------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', sorted(PRESETS))
def test_clean_data_gives_weight_one_and_the_plain_pose(name):
    """Zero noise: the scale floor keeps every scaled residual tiny, so nothing is rejected or down-weighted."""
    cluster = make_cluster(8)
    current = moved_cluster(cluster, some_motion())
    transform, info = robust_fit(cluster, current, IDS, PRESETS[name])
    weights = np.array(list(info.weights.values()))
    assert info.status == 'OK' and info.rejected_ids == ()
    np.testing.assert_allclose(weights, 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(transform, kabsch(cluster, current), rtol=0, atol=1e-9)


# --- test 3: one gross outlier -------------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['pregate_only', 'residual_gate_only', 'huber_only', 'tukey_only'])
@pytest.mark.parametrize('seed', range(3))
def test_each_part_alone_handles_one_gross_outlier(name, seed):
    cluster, current, motion = outlier_case(seed)
    transform, info = robust_fit(cluster, current, IDS, PRESETS[name])
    bad_id = int(IDS[OUTLIER_ROW])
    good_weights = [weight for marker_id, weight in info.weights.items() if marker_id != bad_id]
    if name in ('pregate_only', 'residual_gate_only'):
        assert info.weights[bad_id] == 0.0 and info.rejected_ids == (bad_id,)
    elif name == 'tukey_only':
        assert info.weights[bad_id] < 0.01
    else:  # Huber never drops a tattoo, it only counts it less
        assert 0.0 < info.weights[bad_id] < min(good_weights)
    plain_error_deg = rot_error_deg(kabsch(cluster, current)[:3, :3], motion[:3, :3])
    robust_error_deg = rot_error_deg(transform[:3, :3], motion[:3, :3])
    assert robust_error_deg < plain_error_deg


def test_rejections_are_attributed_to_the_right_part():
    cluster, current, _ = outlier_case()
    bad_id = int(IDS[OUTLIER_ROW])
    _, info = robust_fit(cluster, current, IDS, PRESETS['pregate_only'])
    assert info.pregate_rejected_ids == (bad_id,) and info.residual_gate_rejected_ids == ()
    _, info = robust_fit(cluster, current, IDS, PRESETS['residual_gate_only'])
    assert info.pregate_rejected_ids == () and info.residual_gate_rejected_ids == (bad_id,)


# --- test 7: convergence -------------------------------------------------------------------------------------

def test_loop_stops_at_max_iterations():
    cluster, current, _ = outlier_case()
    config = RobustConfig(weight_function='huber', max_iterations=2, convergence_rotation_deg=0.0,
                          convergence_translation_mm=0.0)
    _, info = robust_fit(cluster, current, IDS, config)
    assert info.iterations == 2 and not info.converged


def test_loop_converges_and_reports_it():
    cluster, current, _ = outlier_case()
    _, info = robust_fit(cluster, current, IDS, RobustConfig(weight_function='huber', max_iterations=100))
    assert info.converged and 1 <= info.iterations < 100


def test_no_loop_without_residual_gate_or_weights():
    cluster, current, _ = outlier_case()
    transform, info = robust_fit(cluster, current, IDS, PRESETS['pregate_only'])
    assert info.iterations == 0 and info.converged and np.isnan(info.scale_mm)
    kept = np.arange(8) != OUTLIER_ROW
    np.testing.assert_array_equal(transform, kabsch(cluster[kept], current[kept]))


# --- test 8: determinism and order ---------------------------------------------------------------------------

@pytest.mark.parametrize('name', sorted(PRESETS))
def test_same_input_same_output_and_order_does_not_matter(name):
    cluster, current, _ = outlier_case()
    first, first_info = robust_fit(cluster, current, IDS, PRESETS[name])
    again, again_info = robust_fit(cluster, current, IDS, PRESETS[name])
    np.testing.assert_array_equal(first, again)
    assert first_info == again_info
    shuffle = np.random.default_rng(5).permutation(8)
    shuffled, shuffled_info = robust_fit(cluster[shuffle], current[shuffle], IDS[shuffle], PRESETS[name])
    np.testing.assert_array_equal(first, shuffled)
    assert shuffled_info == first_info


# --- failures ------------------------------------------------------------------------------------------------

def test_too_few_after_gate_gives_nan():
    cluster, current, _ = outlier_case()
    _, info_ok = robust_fit(cluster, current, IDS, PRESETS['pregate_only'], min_markers=7)
    assert info_ok.status == 'OK'
    transform, info = robust_fit(cluster, current, IDS, PRESETS['pregate_only'], min_markers=8)
    assert info.status == 'TOO_FEW_AFTER_GATE' and np.isnan(transform).all()
    assert not info.converged and info.rejected_ids == (int(IDS[OUTLIER_ROW]),)


def test_collinear_after_gate_gives_nan():
    """Three tattoos on a line plus one off the line that is displaced: dropping it leaves a line."""
    line = np.array([[0.0, 0.0, 0.10], [0.0, 0.0, 0.15], [0.0, 0.0, 0.20], [0.0, 0.0, 0.25]])
    cluster = np.vstack([line, [[0.05, 0.0, 0.17]]])
    motion = some_motion()
    current = moved_cluster(cluster, motion, displaced={4: motion[:3, :3] @ np.array([0.0, 0.0, 0.03])})
    # The pre-gate is used here: with the residual gate alone, the fit can turn about the line and so hide
    # most of the off-line tattoo's displacement in the first fit.
    transform, info = robust_fit(cluster, current, np.arange(5), PRESETS['pregate_only'])
    assert info.status == 'COLLINEAR_AFTER_GATE'
    assert np.isnan(transform).all()
    assert kept_points_status(line, 3, 1e-3) == 'COLLINEAR_AFTER_GATE'
    assert kept_points_status(cluster, 3, 1e-3) == 'OK'
    assert kept_points_status(cluster[:2], 3, 1e-3) == 'TOO_FEW_AFTER_GATE'


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match='shape'):
        robust_fit(np.zeros((4, 3)), np.zeros((3, 3)), np.arange(4), RobustConfig())


def test_parts_run_lists_exactly_the_parts_that_are_on():
    cluster, current, _ = outlier_case()
    for name, config in PRESETS.items():
        _, info = robust_fit(cluster, current, IDS, config)
        assert info.parts_run == config.parts_on, name
    custom = dataclasses.replace(PRESETS['gates_only'], weight_function='tukey')
    assert robust_fit(cluster, current, IDS, custom)[1].parts_run == ('distance_pregate', 'residual_gate', 'tukey')
