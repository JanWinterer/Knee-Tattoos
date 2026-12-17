"""Anthropometric measures (sim/anthropometrics.py): exact cases on simple meshes, then the stand-in leg."""

import dataclasses

import numpy as np
import pytest

from calibrated_kabsch.data import io
from calibrated_kabsch.data.dataset import ANTHROPOMETRICS
from calibrated_kabsch.sim import anthropometrics, motion_presets, sta_field
from calibrated_kabsch.sim.skel6dof import augment_to_6dof
from calibrated_kabsch.sim.standin import StandinShape, ball, make_standin_npz, standin_arrays, tube

TRIANGLE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def triangle_distance(point) -> float:
    a, b, c = (TRIANGLE[[k]] for k in range(3))
    return float(anthropometrics.point_triangle_distances(np.array([point], dtype=float), a, b, c)[0, 0])


@pytest.mark.parametrize(
    ('point', 'expected'),
    [
        ([0.2, 0.2, 0.5], 0.5),  # above the inside: distance to the plane
        ([0.2, 0.2, -0.3], 0.3),  # below
        ([0.5, -2.0, 0.0], 2.0),  # beside the edge on the x axis, in the plane
        ([2.0, 2.0, 0.0], 3.0 / np.sqrt(2.0)),  # beyond the long edge x + y = 1
        ([-3.0, -4.0, 0.0], 5.0),  # beyond the corner at the origin
        ([1.5, 0.0, 2.0], np.hypot(0.5, 2.0)),  # off the corner at (1, 0, 0), above the plane
    ],
)
def test_point_triangle_distance(point, expected):
    assert triangle_distance(point) == pytest.approx(expected, abs=1e-12)


def test_degenerate_triangle_counts_by_its_edges():
    a, b = np.zeros((1, 3)), np.array([[1.0, 0.0, 0.0]])
    distance = anthropometrics.point_triangle_distances(np.array([[0.5, 2.0, 0.0]]), a, b, b.copy())
    assert distance[0, 0] == pytest.approx(2.0, abs=1e-12)


def test_point_mesh_distance_to_a_ball_in_chunks():
    """Points at three times the radius are two radii from the mesh, whatever the chunk size."""
    verts, faces = ball(np.zeros(3), 0.05, n=24)
    directions = np.random.default_rng(0).normal(size=(40, 3))
    points = 0.15 * directions / np.linalg.norm(directions, axis=1, keepdims=True)
    whole = anthropometrics.point_mesh_distance(points, verts, faces)
    assert np.array_equal(whole, anthropometrics.point_mesh_distance(points, verts, faces, chunk=len(faces) * 3))
    assert np.allclose(whole, 0.10, atol=0.002)  # the flat facets sit a little inside the sphere
    assert (whole >= 0.10 - 1e-12).all()


def test_girth_of_a_tube_is_its_polygon_perimeter():
    radius, n_around = 0.07, 48
    verts, faces = tube(0.0, 0.4, radius, radius, n_around=n_around)
    perimeter = anthropometrics.girth(verts, anthropometrics.mesh_edges(faces), np.array([0, 0.2, 0]), np.eye(3)[1])
    assert perimeter == pytest.approx(2 * n_around * radius * np.sin(np.pi / n_around), rel=1e-12)


def test_no_cross_section_raises():
    verts, faces = tube(0.0, 0.4, 0.07, 0.07)
    with pytest.raises(ValueError, match='no cross-section'):
        anthropometrics.girth(verts, anthropometrics.mesh_edges(faces), np.array([0, 1.0, 0]), np.eye(3)[1])


def test_default_standin_measures():
    """Lengths are the stand-in's bones; girths the tube polygons; thickness about skin minus bone radius."""
    shape = StandinShape()
    measures = anthropometrics.measure_export(standin_arrays('right', dtype=np.float64))
    assert list(measures) == list(ANTHROPOMETRICS)
    assert measures['thigh_length_m'] == pytest.approx(shape.femur_length_m, abs=1e-12)
    assert measures['shank_length_m'] == pytest.approx(shape.tibia_length_m, abs=1e-12)
    assert measures['height_m'] == pytest.approx(0.90 / anthropometrics.STANDIN_HIP_HEIGHT_RATIO, abs=1e-12)
    # mid-thigh is 0.22 m above the bottom of the thigh tube, which tapers 0.068 -> 0.085 m over 0.40 m
    mid_radius = shape.thigh_radius_knee_m + (shape.thigh_radius_hip_m - shape.thigh_radius_knee_m) * 0.22 / 0.40
    assert measures['thigh_girth_m'] == pytest.approx(2 * 48 * mid_radius * np.sin(np.pi / 48), rel=1e-9)
    assert 2 * 0.040 * np.pi < measures['calf_girth_m'] < 2 * 0.057 * np.pi
    assert measures['knee_width_m'] == pytest.approx(2 * shape.thigh_radius_knee_m, rel=0.02)
    assert 0.068 - 0.016 < measures['tissue_thickness_thigh_m'] < 0.085 - 0.014
    assert 0.040 - 0.016 < measures['tissue_thickness_shank_m'] < 0.057 - 0.012


def test_left_leg_measures_like_the_right():
    right = anthropometrics.measure_export(standin_arrays('right', dtype=np.float64))
    left = anthropometrics.measure_export(standin_arrays('left', dtype=np.float64))
    assert left.keys() == right.keys()
    assert np.allclose(list(left.values()), list(right.values()), rtol=0, atol=1e-12)


def test_measures_follow_the_shape():
    base = anthropometrics.measure_export(standin_arrays('right', dtype=np.float64))
    longer = StandinShape(femur_length_m=0.46, tibia_length_m=0.43)
    long_measures = anthropometrics.measure_export(standin_arrays('right', dtype=np.float64, shape=longer))
    assert long_measures['thigh_length_m'] == pytest.approx(0.46) and long_measures['shank_length_m'] == pytest.approx(
        0.43
    )
    assert long_measures['height_m'] == pytest.approx((0.90 + 0.04 + 0.03) / anthropometrics.STANDIN_HIP_HEIGHT_RATIO)
    default = StandinShape()
    thick = dataclasses.replace(
        default,
        thigh_radius_knee_m=default.thigh_radius_knee_m * 1.1,
        thigh_radius_hip_m=default.thigh_radius_hip_m * 1.1,
    )
    thick_measures = anthropometrics.measure_export(standin_arrays('right', dtype=np.float64, shape=thick))
    assert thick_measures['thigh_girth_m'] == pytest.approx(1.1 * base['thigh_girth_m'], rel=1e-9)
    assert thick_measures['tissue_thickness_thigh_m'] > base['tissue_thickness_thigh_m'] + 0.005
    assert thick_measures['calf_girth_m'] == pytest.approx(base['calf_girth_m'], rel=1e-12)


def test_patch_region_is_the_lateral_band_of_each_segment():
    npz = standin_arrays('right', dtype=np.float64)
    masks = anthropometrics.patch_masks(npz)
    skin, knee = npz['skin_verts'][0], npz['joints'][0, 2]
    assert list(masks) == ['FEMUR', 'TIBIA']
    for segment, mask in masks.items():
        assert mask.sum() > 50, segment
        height = skin[mask, 1] - knee[1]
        assert ((height > 0.10) if segment == 'FEMUR' else (height < -0.05)).all()
        assert (np.abs(height) < 0.32).all()
        assert (skin[mask, 0] < knee[0]).all()  # lateral of the right knee: SKEL world x points to the left


def test_6dof_file_measures_like_its_export(tmp_path):
    """Frame 0 of a 6-DOF file with STA is the rest pose of its export, so the measures agree."""
    table = motion_presets.exam(hip_per_knee=0.0)
    export = io.load_npz(make_standin_npz('right', tmp_path / 'export.npz', motion=table, dtype=np.float64))
    six_dof = sta_field.apply_sta(augment_to_6dof(export, table, 'right'), table, sta_field.STAConfig(seed=0), 'right')
    assert anthropometrics.measure_export(six_dof) == anthropometrics.measure_export(export)


@pytest.mark.parametrize('key', ['poses', 'dof_true'])
def test_frame_0_must_be_the_rest_pose(key):
    """Motion tables always start at the rest pose; a file that does not is refused, not measured."""
    npz = standin_arrays('right', dtype=np.float64)
    npz['dof_true'] = np.zeros((len(npz['poses']), 6))
    npz[key] = npz[key].copy()
    npz[key][0, 0] = 0.1
    with pytest.raises(ValueError, match='not the rest pose'):
        anthropometrics.measure_export(npz)


def test_empty_patch_region_leaves_the_thickness_absent_with_a_warning(caplog):
    npz = standin_arrays('right', dtype=np.float64)
    npz['skin_label'] = np.full_like(npz['skin_label'], 7)  # no skin vertex on the right femur or tibia
    with caplog.at_level('WARNING', logger='calibrated_kabsch.sim.anthropometrics'):
        assert anthropometrics.tissue_thickness(npz) == {}
    assert 'no tissue_thickness_thigh_m: 0 patch vertices' in caplog.text
    assert 'no tissue_thickness_shank_m' in caplog.text


def test_skel_export_without_height_has_no_height():
    """A SKEL export made before M5 has no height_m: the measure is absent, never 0."""
    npz = standin_arrays('right', dtype=np.float64) | {'gender': np.array('male')}
    measures = anthropometrics.measure_export(npz)
    assert 'height_m' not in measures and len(measures) == len(ANTHROPOMETRICS) - 1
    assert anthropometrics.measure_export(npz | {'height_m': np.array(1.8)})['height_m'] == 1.8
