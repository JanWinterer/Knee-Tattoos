"""Strict surface layout (sim/strict_layout.py, shards.strict_body_layout) on a stand-in body.

The test placement below is wider than the strict one (the stand-in leg is a different shape); it only checks
that every placed tattoo obeys whatever rules are given. Labels: synthetic stand-in body, ASSUMED amplitudes.
"""

import numpy as np
import pytest

from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.dataset import HOLDS_MOTION, ShardInfo
from calibrated_kabsch.sim.artefacts import depth_noise_d456
from calibrated_kabsch.sim.artefacts.base import MarkerContext
from calibrated_kabsch.sim.artefacts.registry import params_from_dict
from calibrated_kabsch.sim.motion_presets import make_preset
from calibrated_kabsch.sim.placement import placement_from_dict
from calibrated_kabsch.sim.population import population_body
from calibrated_kabsch.sim.shards import body_npz, layout_sites, make_shard, strict_body_layout
from calibrated_kabsch.sim.strict_layout import (
    ANTERIOR,
    StrictLayoutError,
    farthest_with_spacing,
    interpolate,
    knee_centre,
    lateral_direction,
    layout_record,
    strict_cameras,
    subdivision_weights,
    tibia_length,
    unit,
)
from calibrated_kabsch.sim.tattoo_layout import SKEL_UP, outward_vertex_normals

SIDE = 'right'
WIDE = {
    'femur': {'sector_deg': [20, 120], 'toward': 'lateral', 'distance': [60, 200], 'distance_unit': 'mm'},
    'tibia': {'sector_deg': [0, 90], 'toward': 'medial', 'distance': [0.25, 0.75], 'distance_unit': 'tibia_length'},
    'min_spacing_mm': 15,
    'min_tattoos': 4,
}


@pytest.fixture(scope='module')
def body():
    return population_body('standin', 0, 0)


@pytest.fixture(scope='module')
def moved(body):
    """[(6-DOF npz, table)] for the holds and the knee bend, the holds first."""
    return [body_npz(body, make_preset(m), SIDE)[0::2] for m in (HOLDS_MOTION, 'knee_bend')]


@pytest.fixture(scope='module')
def strict(moved):
    return strict_body_layout([npz for npz, _ in moved], placement_from_dict(WIDE), 6)


def test_subdivision_weights_are_n2_interior_centroids_of_equal_area():
    for n in (1, 2, 8):
        w = subdivision_weights(n)
        assert w.shape == (n * n, 3) and np.allclose(w.sum(axis=1), 1) and (w > 0).all()
        assert np.allclose(w.mean(axis=0), 1 / 3)  # equal sub-triangles: their centroids average to the centroid


def test_farthest_with_spacing_keeps_the_spacing_and_is_maximal():
    X = np.random.default_rng(0).uniform(0, 0.1, (500, 3))
    pick = farthest_with_spacing(X, 0, 0.03)
    d = np.linalg.norm(X[pick][:, None] - X[pick][None], axis=-1)
    assert d[~np.eye(len(pick), dtype=bool)].min() >= 0.03
    assert np.linalg.norm(X[:, None] - X[pick][None], axis=-1).min(axis=1).max() < 0.03  # nothing else fits


def test_every_tattoo_obeys_the_rules_in_every_frame(moved, strict):
    layout, segments = strict
    placement = placement_from_dict(WIDE)
    npz0 = moved[0][0]
    cams = strict_cameras(npz0, placement)
    knee, length = knee_centre(npz0), tibia_length(npz0)
    lateral = lateral_direction(SIDE)
    for segment, s in segments.items():
        assert len(s.placed) == 6 and s.fit >= 6
        rule = placement.rule(segment)
        near, far = rule.band_m(length)
        gaps = np.linalg.norm(s.placed[:, None] - s.placed[None], axis=-1)
        assert gaps[~np.eye(6, dtype=bool)].min() >= 0.015
        h = (s.placed - knee) @ SKEL_UP
        dist = h if segment == 'FEMUR' else -h
        assert (dist >= near - 1e-12).all() and (dist <= far + 1e-12).all()
        toward = lateral if rule.toward == 'lateral' else -lateral
        for npz, _ in moved:
            verts = np.asarray(npz['skin_verts_no_sta'], dtype=float)
            n = unit(interpolate(outward_vertex_normals(verts, npz['skin_faces']), s.triangles, s.weights))
            p = interpolate(verts, s.triangles, s.weights)
            cos = np.sum(n * unit(cams[segment][:3, 3] - p), axis=-1)
            assert (cos > np.cos(np.radians(placement.max_view_deg))).all()
        verts0 = np.asarray(npz0['skin_verts_no_sta'], dtype=float)[:1]
        n0 = unit(interpolate(outward_vertex_normals(verts0, npz0['skin_faces']), s.triangles, s.weights))[0]
        az = np.degrees(np.arctan2(n0 @ toward, n0 @ ANTERIOR))
        assert (az >= rule.sector_deg[0]).all() and (az <= rule.sector_deg[1]).all()
    assert layout.segments == ('FEMUR',) * 6 + ('TIBIA',) * 6
    sites = layout_sites(layout)
    assert set(sites['FEMUR']).isdisjoint(sites['TIBIA'])


def test_stop_rule_refuses_too_few_points(moved):
    tight = dict(WIDE, min_spacing_mm=300, min_tattoos=6)
    with pytest.raises(StrictLayoutError, match='fewer than 6'):
        strict_body_layout([npz for npz, _ in moved], placement_from_dict(tight), 6)


def test_shard_markers_are_the_interpolated_points_in_the_femur_camera(body, moved, strict):
    layout, _ = strict
    npz, table = moved[1]
    info = ShardInfo(body=body, motion='knee_bend', artefacts=[], seed=1, label='synthetic; ASSUMED')
    trial = dataset.trial_from_shard(make_shard(npz, table, layout, info))
    world = interpolate(np.asarray(npz['skin_verts'], dtype=float), layout.triangles, layout.weights)
    expected = apply_T(inv_T(layout.T_world_cam), world)
    got = np.array([[trial.truth.points[f][k] for k in range(12)] for f in range(len(world))])
    assert np.allclose(got, expected, atol=1e-12)
    assert trial.extras['tattoo_triangles'] == layout.triangles.tolist()
    assert set(trial.extras['T_world_cams']) == {'FEMUR', 'TIBIA'}


def test_depth_noise_runs_along_each_markers_own_camera():
    rng = np.random.default_rng(1)
    points = {f: {0: rng.normal(0, 0.05, 3) + [0, 0, 0.6], 1: rng.normal(0, 0.05, 3) + [0.3, 0, 0.6]} for f in range(5)}
    other = np.eye(4)
    other[:3, 3] = [0.5, 0.1, -0.2]
    params = params_from_dict('depth_noise_d456', {'sigma_mm_at_reference': 5.0})
    noisy = depth_noise_d456.apply(points, params, np.random.default_rng(2), MarkerContext(T_markers_cam_of={1: other}))
    plain = depth_noise_d456.apply(points, params, np.random.default_rng(2), MarkerContext())
    for f in points:
        assert np.allclose(noisy[f][0], plain[f][0], atol=1e-15)  # marker 0: the default camera, same draws
        move = noisy[f][1] - points[f][1]
        ray = unit(points[f][1] - other[:3, 3])
        assert np.linalg.norm(move) > 1e-6 and np.allclose(np.cross(move, ray), 0, atol=1e-12)


def test_layout_is_deterministic(moved, strict):
    again, _ = strict_body_layout([npz for npz, _ in moved], placement_from_dict(WIDE), 6)
    assert np.array_equal(again.triangles, strict[0].triangles) and np.array_equal(again.weights, strict[0].weights)


def test_layout_record_holds_the_band_as_signed_heights(moved, strict):
    _, segments = strict
    npz0 = moved[0][0]
    placement = placement_from_dict(WIDE)
    record = layout_record(segments, npz0, placement, 'b0')
    near, far = placement.rule('TIBIA').band_m(tibia_length(npz0))
    assert np.allclose(record['FEMUR_band_m'], [0.06, 0.2])
    assert np.allclose(record['TIBIA_band_m'], [-far, -near])
    for segment, s in segments.items():
        h = (s.placed - knee_centre(npz0)) @ SKEL_UP
        lo, hi = record[f'{segment}_band_m']
        assert (h >= lo - 1e-12).all() and (h <= hi + 1e-12).all()
