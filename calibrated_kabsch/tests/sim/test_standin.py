"""Stand-in additions for the 6-DOF generator: skin weights, motion tables, rigid skin far from the knee."""

import numpy as np
import pytest

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.data import io
from calibrated_kabsch.data.skel import bone_indices, true_T_FT
from calibrated_kabsch.sim import motion_presets
from calibrated_kabsch.sim.standin import make_standin_npz


def test_skin_weights_are_saved_and_add_up_to_one(tmp_path):
    npz = io.load_npz(make_standin_npz('right', tmp_path / 'standin.npz'))
    tibia_weight, femur_weight = npz['skin_w_tibia_chain'], npz['skin_w_femur']
    assert tibia_weight.shape == femur_weight.shape == (npz['skin_verts'].shape[1],)
    assert np.allclose(tibia_weight + femur_weight, 1.0)
    assert tibia_weight.min() >= 0.0 and tibia_weight.max() <= 1.0


def test_rigid_beyond_gives_exact_zero_and_one_weights(tmp_path):
    npz = io.load_npz(make_standin_npz('right', tmp_path / 'standin.npz', rigid_beyond_m=0.2))
    _, tibia_index = bone_indices('right')
    knee_height = npz['joints'][0, tibia_index, 1]
    height = npz['skin_verts'][0, :, 1] - knee_height  # SKEL world y is up
    assert (npz['skin_w_tibia_chain'][height >= 0.2] == 0.0).all()
    assert (npz['skin_w_tibia_chain'][height <= -0.2] == 1.0).all()


def test_motion_needs_an_explicit_output_file():
    with pytest.raises(ValueError, match='Give out='):
        make_standin_npz('right', motion=motion_presets.knee_bend())


@pytest.mark.parametrize('side', ['right', 'left'])
def test_motion_sets_flexion_and_hip_only(tmp_path, side):
    """With hip angles the femur moves, but the knee truth is still pure flexion as commanded."""
    table = motion_presets.random_motion(seed=2, n_frames=12)
    npz = io.load_npz(make_standin_npz(side, tmp_path / 'standin.npz', motion=table, dtype=np.float64))
    assert len(npz['knee_deg']) == len(table)
    assert np.array_equal(npz['motion_table'][:, 0], table['flexion_deg'].to_numpy())
    femur_index, _ = bone_indices(side)
    assert not np.allclose(npz['bone_transforms'][-1, femur_index, :3, :3], np.eye(3))  # the hip moved the femur
    knee_values = knee_angles.decompose(true_T_FT(npz, side), side)
    assert np.allclose(knee_values['flexion_deg'], table['flexion_deg'], atol=1e-9)
    for name in ('varus_deg', 'ie_deg', 'ml_mm', 'ap_mm', 'pd_mm'):
        assert np.allclose(knee_values[name], 0.0, atol=1e-9)
    names = list(npz['pose_param_names'])
    hip_flexion_rad = npz['poses'][:, names.index(f'hip_flexion_{side[0]}')]
    assert np.allclose(np.degrees(hip_flexion_rad), table['hip_flex_deg'])


def test_written_file_is_logged_not_printed(tmp_path, caplog, capsys):
    with caplog.at_level('INFO', logger='calibrated_kabsch.sim.standin'):
        out = make_standin_npz('right', tmp_path / 'standin.npz')
    assert f'Wrote {out}' in caplog.text and 'STAND-IN, not SKEL' in caplog.text
    assert capsys.readouterr().out == ''


def test_uncompressed_file_holds_the_same_arrays(tmp_path):
    """compressed=False only changes the file format (faster for temporary files), not the data."""
    table = motion_presets.random_motion(seed=0, n_frames=4)
    packed = io.load_npz(make_standin_npz('right', tmp_path / 'a.npz', motion=table))
    plain = io.load_npz(make_standin_npz('right', tmp_path / 'b.npz', motion=table, compressed=False))
    assert set(packed) == set(plain)
    for key in packed:
        np.testing.assert_array_equal(packed[key], plain[key], err_msg=key)
