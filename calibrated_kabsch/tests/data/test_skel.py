"""SKEL tests: flexion from the true frames matches knee_deg, the frames are proper rotations, and a dense
trial runs. Skipped when no SKEL export exists.
"""

import numpy as np
import pytest

from calibrated_kabsch.core import knee_angles as jcs
from calibrated_kabsch.data import io
from calibrated_kabsch.data import skel as frames
from calibrated_kabsch.data.trial import Trial


def test_axis_change_is_a_rotation():
    R = frames.SKEL_TO_ANAT
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)


def test_flexion_matches_knee_deg(skel_npz_path):
    npz = io.load_npz(skel_npz_path)
    side = str(npz['side'])
    B_F, B_T = frames.true_bone_frames(npz, side)
    for B in (B_F, B_T):
        R = B[:, :3, :3]
        assert np.allclose(R @ np.swapaxes(R, 1, 2), np.eye(3), atol=1e-5)
        assert np.allclose(np.linalg.det(R), 1.0, atol=1e-5)
    flex = jcs.decompose(frames.true_T_FT(npz, side), side)['flexion_deg']
    assert np.abs(flex - npz['knee_deg']).max() < 0.05


def test_dense_trial_runs_on_skel(skel_npz_path):
    """Full chain on one SKEL npz: one row per pose, status OK. No accuracy assertion (SKEL skin deforms)."""
    from calibrated_kabsch import pipeline
    from calibrated_kabsch.data.skel import dense_trial

    trial = dense_trial(skel_npz_path)
    result = pipeline.run(trial)
    assert len(result.estimates) == len(io.load_npz(skel_npz_path)['knee_deg'])
    assert (result.estimates['status'] == 'OK').all()
    assert np.allclose(result.errors['total']['flexion_deg'].iloc[0], 0, atol=1e-9)  # calibration pose is exact


def test_markers_follow_the_skin_vertex_they_sit_on():
    """marker_vertex_indices finds each tattoo's vertex at frame 0; markers_from_vertices reads any vertex
    array (e.g. the skin without STA) at those vertices. A tattoo off every vertex is refused."""
    skin = np.arange(2 * 4 * 3, dtype=float).reshape(2, 4, 3) / 10.0  # (P=2, V=4, 3)
    markers = {0: {7: skin[0, 2], 9: skin[0, 0]}}
    trial = Trial(name='t', markers=markers, segment_map={}, side='right', fps=1.0, source='test')
    vertex_of = frames.marker_vertex_indices(trial, skin)
    assert vertex_of == {7: 2, 9: 0}
    other = skin + 1.0
    markers = frames.markers_from_vertices(other, vertex_of)
    assert sorted(markers) == [0, 1]
    np.testing.assert_array_equal(markers[1][7], other[1, 2])
    trial.markers[0][9] = skin[0, 0] + 1e-6
    with pytest.raises(ValueError, match='not on a skin vertex'):
        frames.marker_vertex_indices(trial, skin)
