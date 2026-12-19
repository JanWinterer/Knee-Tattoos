"""MultiPoseConfig: validation, JSON, labels, and that the registries build the right objects."""

import json

import numpy as np
import pytest

from calibrated_kabsch.core.calibration.multi_pose import (
    DISTANCES,
    KERNELS,
    MODES,
    SELECTORS,
    BuildContext,
    MultiPoseConfig,
)
from calibrated_kabsch.core.calibration.multi_pose.distances import PointDisplacementDistance, WeightedDofDistance
from calibrated_kabsch.core.calibration.multi_pose.kernels import GaussianKernel, InverseDistanceKernel
from calibrated_kabsch.core.calibration.multi_pose.modes import NearestMode, WeightedMode
from calibrated_kabsch.core.calibration.multi_pose.selectors import DesignRuleSelector, LowestLooErrorSelector

CONTEXT = BuildContext(side='right', tibia_points_m=np.array([[0.0, 0.05, -0.2], [0.03, 0.0, -0.3]]))


def test_registries_list_every_variant():
    assert set(MODES) == {'reference', 'avg', 'nearest', 'weighted', 'interp'}
    assert set(DISTANCES) == {'flexion', 'rotation_geodesic', 'point_displacement', 'weighted_dof'}
    assert set(KERNELS) == {'gaussian', 'inverse_distance'}
    assert set(SELECTORS) == {'fixed', 'lowest_loo_error', 'design_rule'}


@pytest.mark.parametrize('distance', sorted(DISTANCES))
@pytest.mark.parametrize('kernel', sorted(KERNELS))
def test_every_distance_and_kernel_builds_into_the_modes(distance, kernel):
    modes = MultiPoseConfig(distance=distance, kernel=kernel).build_modes(CONTEXT)
    assert set(modes) == set(MODES)
    assert modes['nearest'].distance.name == distance and modes['weighted'].kernel.name == kernel
    assert isinstance(modes['nearest'], NearestMode) and isinstance(modes['weighted'], WeightedMode)


def test_settings_reach_the_objects():
    config = MultiPoseConfig(
        distance='weighted_dof',
        dof_scales={'flexion_deg': 2.0, 'ie_deg': 1.0},
        kernel_bandwidth=7.0,
        inverse_distance_power=3.0,
    )
    assert config.build_distance(CONTEXT) == WeightedDofDistance('right', {'flexion_deg': 2.0, 'ie_deg': 1.0})
    assert config.build_kernel() == GaussianKernel(7.0)
    assert MultiPoseConfig(
        kernel='inverse_distance', inverse_distance_power=3.0
    ).build_kernel() == InverseDistanceKernel(3.0)
    points = MultiPoseConfig(distance='point_displacement').build_distance(CONTEXT)
    assert isinstance(points, PointDisplacementDistance)
    np.testing.assert_array_equal(points.points_m, CONTEXT.tibia_points_m)
    selector = MultiPoseConfig(selector_candidates=['avg', 'interp'], selector_metric='rotation_deg').build_selector()
    assert selector == LowestLooErrorSelector(('avg', 'interp'), 'rotation_deg', 'avg')
    rule = MultiPoseConfig(
        selector='design_rule', design_rule_rotation_deg=0.5, design_rule_translation_mm=2.0
    ).build_selector()
    assert rule == DesignRuleSelector(0.5, 2.0)


@pytest.mark.parametrize(
    'settings, message',
    [
        ({'mode': 'closest'}, 'mode must be one of'),
        ({'distance': 'euclid'}, 'distance must be one of'),
        ({'kernel': 'box'}, 'kernel must be one of'),
        ({'selector': 'vote'}, 'selector must be one of'),
        ({'selector_metric': 'rms'}, 'selector_metric'),
        ({'loo_held_out': 'outer'}, 'loo_held_out'),
        ({'fixed_mode': 'auto'}, 'fixed_mode'),
        ({'selector_candidates': ('avg', 'auto')}, 'selector_candidates entry'),
        ({'selector_candidates': ()}, 'at least one mode'),
        ({'kernel_bandwidth': 0.0}, 'kernel_bandwidth'),
        ({'inverse_distance_power': -1.0}, 'inverse_distance_power'),
        ({'reference_pose': -1}, 'reference_pose'),
        ({'dof_scales': {'flexion_deg': -1.0}}, 'above 0'),
        ({'mode': 'auto', 'selector': 'design_rule'}, 'noise-only'),
    ],
)
def test_invalid_settings_raise_clear_errors(settings, message):
    with pytest.raises(ValueError, match=message):
        MultiPoseConfig(**settings)


def test_json_round_trip_and_comments(tmp_path):
    config = MultiPoseConfig(
        mode='weighted',
        distance='weighted_dof',
        dof_scales={'flexion_deg': 1.0, 'ie_deg': 0.5},
        selector_candidates=('avg', 'interp'),
    )
    assert MultiPoseConfig.from_json(config.to_json(tmp_path / 'c.json')) == config
    (tmp_path / 'd.json').write_text(json.dumps({'_note': 'test', 'mode': 'interp'}))
    assert MultiPoseConfig.from_json(tmp_path / 'd.json') == MultiPoseConfig(mode='interp')
    with pytest.raises(ValueError, match='Unknown multi-pose settings'):
        MultiPoseConfig.from_dict({'modus': 'avg'})


def test_labels():
    assert MultiPoseConfig().label() == 'avg'
    assert MultiPoseConfig(mode='weighted', kernel_bandwidth=20.0).label() == 'weighted(flexion, gaussian 20)'
    assert MultiPoseConfig(mode='nearest', distance='point_displacement').label() == 'nearest(point_displacement)'
    assert MultiPoseConfig(mode='auto').label() == 'auto(lowest_loo_error)'
    assert (
        MultiPoseConfig(mode='weighted', kernel='inverse_distance').label() == 'weighted(flexion, inverse_distance p2)'
    )
