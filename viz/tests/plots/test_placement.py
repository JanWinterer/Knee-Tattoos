"""python -m knee_viz placement: placement_<segment>.png from hand-made layout files (plots/placement.py)."""

import numpy as np
import pytest

from knee_viz import cli
from knee_viz.plots.placement import SEGMENTS, camera_view, figure_name, mesh_polygons, pick_bodies, read_layout


def look_at(position, target):
    """T_world_cam, OpenCV axes, up = +y (as sim/tattoo_layout.look_at_cv)."""
    z = (target - position) / np.linalg.norm(target - position)
    x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = position
    return T


def cylinder(radius=0.06, n_around=24):
    """A leg-like closed-side cylinder along y, outward-facing faces."""
    heights = np.linspace(-0.4, 0.3, 15)
    a = np.linspace(0, 2 * np.pi, n_around, endpoint=False)
    verts = np.array([[radius * np.cos(t), h, radius * np.sin(t)] for h in heights for t in a])
    faces = []
    for i in range(len(heights) - 1):
        for j in range(n_around):
            p, q = i * n_around + j, i * n_around + (j + 1) % n_around
            faces += [[p, p + n_around, q], [q, p + n_around, q + n_around]]
    return verts, np.array(faces)


def fake_layout(path, body_id, area):
    verts, faces = cylinder()
    record = {
        'body_id': np.array(body_id),
        'side': np.array('right'),
        'skin_verts0': verts,
        'skin_faces': faces,
        'knee0': np.zeros(3),
        'tibia_length_m': np.array(0.36),
        'T_world_cam_FEMUR': look_at(np.array([-0.6, 0.115, 0.0]), np.array([0.0, 0.115, 0.0])),
        'T_world_cam_TIBIA': look_at(np.array([0.42, -0.18, 0.42]), np.array([0.0, -0.18, 0.0])),
    }
    rng = np.random.default_rng(0)
    for segment, band, angle in (('FEMUR', (0.08, 0.15), np.pi), ('TIBIA', (-0.24, -0.12), np.pi / 4)):
        t = angle + rng.uniform(-0.4, 0.4, 200)
        h = rng.uniform(band[0] - 0.02, band[1] + 0.02, 200)
        candidates = np.column_stack([0.06 * np.cos(t), h, 0.06 * np.sin(t)])
        admissible = (h >= band[0]) & (h <= band[1])
        record |= {
            f'{segment}_band_m': np.array(band),
            f'{segment}_candidates': candidates,
            f'{segment}_admissible': admissible,
            f'{segment}_placed': candidates[admissible][:8],
            f'{segment}_area_cm2': np.array(area),
            f'{segment}_fit': np.array(9),
        }
    np.savez(path, **record)
    return record


def test_view_has_height_above_the_knee_on_the_vertical_axis(tmp_path):
    record = fake_layout(tmp_path / 'a.npz', 'a', 20.0)
    xy, depth = camera_view(record, 'FEMUR', np.array([[-0.06, 0.1, 0.0], [-0.06, 0.1, 0.02]]))
    assert np.allclose(xy[:, 1], 100.0)  # 0.1 m above the knee centre
    assert np.isclose(abs(xy[1, 0] - xy[0, 0]), 20.0)  # 20 mm across the view
    assert np.allclose(depth, 0.54)  # camera 0.6 m from the axis, skin 0.06 m out


def test_only_faces_towards_the_camera_are_drawn_far_first(tmp_path):
    record = fake_layout(tmp_path / 'a.npz', 'a', 20.0)
    polygons, shade = mesh_polygons(record, 'FEMUR', ((-130, 130), (20, 210)))
    assert len(polygons) and (shade > 0).all()
    centres = polygons.mean(1)
    assert (np.abs(centres[:, 0]) < 61).all()  # the far half of the cylinder is culled


def test_three_bodies_by_area_and_one_png_per_segment(tmp_path):
    layouts = tmp_path / 'layout'
    layouts.mkdir()
    records = [
        fake_layout(layouts / f'b{i}.npz', f'b{i}', area) for i, area in enumerate((30.0, 10.0, 50.0, 20.0, 40.0))
    ]
    picked = pick_bodies(records, 'TIBIA')
    assert [str(r['body_id']) for r in picked] == ['b1', 'b0', 'b2']  # smallest, median, largest area
    cli.main(['placement', str(layouts), '--out', str(tmp_path / 'figs')])
    for segment in SEGMENTS:
        assert (tmp_path / 'figs' / figure_name(segment)).stat().st_size > 10_000


def test_old_layout_files_are_refused(tmp_path):
    record = fake_layout(tmp_path / 'a.npz', 'a', 20.0)
    del record['TIBIA_band_m']
    np.savez(tmp_path / 'old.npz', **record)
    with pytest.raises(ValueError, match='TIBIA_band_m'):
        read_layout(tmp_path / 'old.npz')
