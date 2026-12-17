"""Tattoo layout (sim/tattoo_layout.py): layout_trial, the trial of true tattoo centres without rendering.

Stand-in knee bend, 12 poses (synthetic, not SKEL). Needs OpenCV (prepare writes the ArUco images).
"""

import json

import numpy as np
import pytest

from calibrated_kabsch.data import io
from calibrated_kabsch.data.skel import true_T_FT
from calibrated_kabsch.sim.motion_presets import empty_table
from calibrated_kabsch.sim.motion_table import validate_motion_table
from calibrated_kabsch.sim.standin import make_standin_npz
from calibrated_kabsch.sim.tattoo_layout import LAYOUT_NOTE, layout_camera, layout_trial

pytest.importorskip('cv2')


@pytest.fixture(scope='module')
def layout(tmp_path_factory):
    root = tmp_path_factory.mktemp('layout')
    table = empty_table(12)
    table['flexion_deg'] = np.linspace(0.0, 90.0, 12)
    npz = make_standin_npz('right', root / 'knee_bend_anim_standin_right.npz', motion=validate_motion_table(table))
    return npz, root / 'layout_standin', layout_trial(npz, root / 'layout_standin', n_per_segment=3)


def test_markers_are_the_true_centres_in_every_pose(layout):
    _, _, trial = layout
    assert sorted(trial.markers) == list(range(12))
    for frame, points in trial.markers.items():
        assert sorted(points) == sorted(trial.truth.points[frame])
        for marker_id, point in points.items():
            assert np.array_equal(point, trial.truth.points[frame][marker_id])


def test_truth_is_the_model_knee_pose_in_the_camera_frame(layout):
    npz_path, _, trial = layout
    np.testing.assert_allclose(trial.truth.T_FT, true_T_FT(io.load_npz(npz_path), 'right'), atol=1e-12)
    assert trial.truth.knee_deg[-1] == 90.0


def test_trial_metadata_and_folder(layout):
    _, folder, trial = layout
    assert trial.name == 'layout_standin' and trial.fps == 10.0 and trial.side == 'right'
    assert trial.notes[0] == LAYOUT_NOTE and trial.source.startswith('STAND-IN mesh (not SKEL)')
    assert sorted(segment for segment, _ in trial.segment_map.values()) == ['FEMUR'] * 3 + ['TIBIA'] * 3
    assert all((folder / name).exists() for name in ('scene.npz', 'spec.json', 'segment_map.csv', 'aruco'))


@pytest.mark.parametrize(('side', 'lateral'), [('right', -1.0), ('left', 1.0)])
def test_layout_camera_sits_lateral_anterior_and_below_the_knee(side, lateral):
    """layout_camera, shared by prepare and the tissue-thickness patch region (sim/anthropometrics.py)."""
    knee0 = np.array([0.1, 0.5, 0.02])
    T_W_C = layout_camera(knee0, side)
    assert np.allclose(T_W_C[:3, 3] - knee0, [0.60 * lateral, -0.06, 0.22], atol=1e-15)
    assert np.allclose(T_W_C[:3, :3].T @ T_W_C[:3, :3], np.eye(3), atol=1e-12)
    view = T_W_C[:3, 2]  # OpenCV z: the viewing direction, towards a point just below and behind the knee
    target = knee0 + [0.0, -0.06, -0.06]
    assert np.allclose(view, (target - T_W_C[:3, 3]) / np.linalg.norm(target - T_W_C[:3, 3]), atol=1e-12)


def test_prepare_uses_the_layout_camera(layout):
    npz_path, folder, _ = layout
    knee0 = io.load_npz(npz_path)['joints'][0, 2].astype(float)
    spec = json.loads((folder / 'spec.json').read_text())
    assert np.array_equal(np.array(spec['T_world_cam']), layout_camera(knee0, 'right'))
