"""The 6-DOF augmentation (sim/skel6dof.py) on the stand-in: identity, exact truth, pose 0, rigid bones,
untouched thigh, the clean estimator and no cross-talk.
"""

import numpy as np
import pytest

from calibrated_kabsch import pipeline
from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.data.skel import bone_indices, farthest_points, true_bone_frames, true_T_FT
from calibrated_kabsch.data.trial import Trial, Truth
from calibrated_kabsch.sim import motion_presets
from calibrated_kabsch.sim.skel6dof import GEOMETRY_KEYS, augment_to_6dof, save_npz, transform_points

EXACT = 1e-6  # deg and mm: the exactness required of the truth
IDENTICAL = 1e-9  # m: "unchanged"
ANGLE_COLUMNS = ('flexion_deg', 'varus_deg', 'ie_deg')
SHIFT_COLUMNS = ('ml_mm', 'ap_mm', 'pd_mm')


def assert_truth_equals_command(npz_out: dict, side: str) -> None:
    """decompose(true_T_FT) equals dof_true in every frame, to EXACT deg and mm."""
    knee_values = knee_angles.decompose(true_T_FT(npz_out, side), side)
    for column_index, column in enumerate(npz_out['dof_columns']):
        error = np.abs(knee_values[str(column)] - npz_out['dof_true'][:, column_index])
        assert error.max() < EXACT, f'{column}: largest error {error.max():.2e}'


@pytest.mark.parametrize('side', ['right', 'left'])
def test_knee_bend_without_sta_reproduces_the_input(standin_export, side):
    """Test 1. The stand-in's hinge is the Grood-Suntay flexion axis, so the correction is the identity."""
    table = motion_presets.knee_bend()
    npz_in = standin_export(table, side)
    npz_out = augment_to_6dof(npz_in, table, side)
    for key in GEOMETRY_KEYS + ('knee_deg',):
        assert np.abs(npz_out[key] - npz_in[key]).max() < IDENTICAL, key
    assert np.abs(npz_out['tibia_world_delta'] - np.eye(4)).max() < IDENTICAL


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('side', ['right', 'left'])
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_truth_is_exactly_the_commanded_motion(standin_export, side, seed, dtype):
    """Test 2. Also for float32 input, like real SKEL exports."""
    table = motion_presets.random_motion(seed=seed, n_frames=25)
    npz_out = augment_to_6dof(standin_export(table, side, dtype=dtype), table, side)
    assert_truth_equals_command(npz_out, side)


@pytest.mark.parametrize('preset', ['exam', 'screw_home'])
def test_truth_is_exact_for_the_presets(standin_export, preset):
    table = motion_presets.make_preset(preset)
    npz_out = augment_to_6dof(standin_export(table, 'right'), table, 'right')
    assert_truth_equals_command(npz_out, 'right')


def test_pose_zero_is_unchanged(standin_export):
    """Test 3."""
    table = motion_presets.random_motion(seed=3, n_frames=15)
    npz_in = standin_export(table, 'left')
    npz_out = augment_to_6dof(npz_in, table, 'left')
    for key in GEOMETRY_KEYS + ('knee_deg',):
        assert np.abs(npz_out[key][0] - npz_in[key][0]).max() < IDENTICAL, key


@pytest.mark.parametrize('side', ['right', 'left'])
def test_tibia_mesh_rigid_and_bone_lengths_constant(standin_export, side):
    """Test 4. The tibia mesh does not move in its new bone frame; tibia and femur keep their lengths."""
    table = motion_presets.random_motion(seed=5, n_frames=20)
    npz_out = augment_to_6dof(standin_export(table, side), table, side)
    femur_index, tibia_index = bone_indices(side)
    hip_index, knee_index, ankle_index = femur_index, tibia_index, tibia_index + 1

    tibia_vertices_world = npz_out['bone_verts'][:, npz_out['bone_label'] == tibia_index]
    # world -> tibia bone frame for every frame: inverse bone transform applied to the vertices
    tibia_vertices_local = transform_points(inv_T(npz_out['bone_transforms'][:, tibia_index]), tibia_vertices_world)
    assert np.abs(tibia_vertices_local - tibia_vertices_local[0]).max() < IDENTICAL

    joints = npz_out['joints']
    tibia_length = np.linalg.norm(joints[:, ankle_index] - joints[:, knee_index], axis=1)
    assert np.ptp(tibia_length) < IDENTICAL
    # The knee joint is the tibia's origin and moves with the drawer and distraction, so the femur is
    # measured from the hip to the pose-0 knee point carried by the femur.
    femur_bone = npz_out['bone_transforms'][:, femur_index]
    knee_in_femur_bone = inv_T(femur_bone[0]) @ np.append(joints[0, knee_index], 1.0)
    femur_knee_point = (femur_bone @ knee_in_femur_bone)[:, :3]
    femur_length = np.linalg.norm(femur_knee_point - joints[:, hip_index], axis=1)
    assert np.ptp(femur_length) < IDENTICAL


def test_skin_with_zero_tibia_weight_is_untouched(standin_export):
    """Test 5. Thigh skin that SKEL's skinning does not tie to the tibia chain ignores the correction."""
    table = motion_presets.random_motion(seed=6, n_frames=15)
    npz_in = standin_export(table, 'right', rigid_skin=True)
    npz_out = augment_to_6dof(npz_in, table, 'right')
    zero_weight = npz_in['skin_w_tibia_chain'] == 0.0
    assert zero_weight.sum() > 100
    assert np.array_equal(npz_out['skin_verts'][:, zero_weight], npz_in['skin_verts'][:, zero_weight])
    # and the shank skin did move
    full_weight = npz_in['skin_w_tibia_chain'] == 1.0
    assert np.abs(npz_out['skin_verts'][:, full_weight] - npz_in['skin_verts'][:, full_weight]).max() > 1e-3


def rigid_skin_trial(npz: dict, side: str, min_weight: float = 0.999, n_per_segment: int = 12) -> Trial:
    """Skin vertices that follow one bone with weight > min_weight, used as perfect markers."""
    markers = {frame: {} for frame in range(len(npz['knee_deg']))}
    segment_map = {}
    for segment, weight_key, first_id in (('FEMUR', 'skin_w_femur', 100), ('TIBIA', 'skin_w_tibia_chain', 200)):
        candidates = np.flatnonzero(npz[weight_key] > min_weight)
        chosen = candidates[farthest_points(npz['skin_verts'][0, candidates], n_per_segment, 0)]
        for k, vertex in enumerate(chosen):
            segment_map[first_id + k] = (segment, True)
            for frame in markers:
                markers[frame][first_id + k] = npz['skin_verts'][frame, vertex]
    T_world_femur, T_world_tibia = true_bone_frames(npz, side)
    truth = Truth(
        T_FT=inv_T(T_world_femur) @ T_world_tibia, B_F=T_world_femur, B_T=T_world_tibia, knee_deg=npz['knee_deg']
    )
    return Trial(
        name='rigid_skin',
        markers=markers,
        segment_map=segment_map,
        side=side,
        fps=10.0,
        source='STAND-IN mesh (not SKEL), 6-DOF',
        truth=truth,
    )


@pytest.mark.parametrize('side', ['right', 'left'])
def test_clean_estimator_is_exact_without_flexion(standin_export, side):
    """Test 6a. Flexion 0, the other five values moving, no STA, rigid skin markers: no error."""
    table = motion_presets.random_motion(seed=7, n_frames=20)
    table['flexion_deg'] = 0.0
    table['hip_flex_deg'] = 0.0  # keep the hip still too, so nothing but the five knee values moves
    npz_out = augment_to_6dof(standin_export(table, side, rigid_skin=True), table, side)
    errors = pipeline.run(rigid_skin_trial(npz_out, side)).errors['total']
    for column in ANGLE_COLUMNS + SHIFT_COLUMNS:
        assert errors[column].abs().max() < EXACT, column


def test_clean_estimator_error_with_flexion_is_recorded(standin_export, record_property):
    """Test 6b. With flexion the stand-in's own skin blend moves the markers. Recorded, not asserted.

    Uses the default stand-in weights (never exactly 0 or 1), like SKEL, whose skin weights are not exactly
    1 either. With rigid_skin=True this error would be zero.
    """
    table = motion_presets.random_motion(seed=7, n_frames=20)
    npz_out = augment_to_6dof(standin_export(table, 'right'), table, 'right')
    errors = pipeline.run(rigid_skin_trial(npz_out, 'right')).errors['total']
    largest = {column: float(errors[column].abs().max()) for column in ANGLE_COLUMNS + SHIFT_COLUMNS}
    record_property('largest_error_with_flexion', largest)
    print('clean estimator with flexion, largest |error| (deg, mm):', largest)
    assert all(np.isfinite(value) for value in largest.values())


@pytest.mark.parametrize('column', ANGLE_COLUMNS + SHIFT_COLUMNS)
def test_changing_one_value_changes_only_that_value(standin_export, column):
    """Test 7. No cross-talk between the six commanded values."""
    base_table = motion_presets.random_motion(seed=8, n_frames=12)
    changed_table = base_table.copy()
    changed_table.loc[1:, column] += 2.0  # +2 deg or +2 mm from frame 1 on
    results = {}
    for name, table in (('base', base_table), ('changed', changed_table)):
        npz_out = augment_to_6dof(standin_export(table, 'right'), table, 'right')
        results[name] = knee_angles.decompose(true_T_FT(npz_out, 'right'), 'right')
    for other in ANGLE_COLUMNS + SHIFT_COLUMNS:
        difference = results['changed'][other] - results['base'][other]
        expected = np.r_[0.0, np.full(len(difference) - 1, 2.0)] if other == column else 0.0
        assert np.abs(difference - expected).max() < EXACT, other


def test_mismatched_export_is_rejected(standin_export):
    """A table whose flexion differs from the export would flex the knee twice."""
    table = motion_presets.random_motion(seed=9, n_frames=10)
    npz_in = standin_export(table, 'right')
    other_table = table.copy()
    other_table.loc[1:, 'flexion_deg'] += 1.0
    with pytest.raises(ValueError, match='knee_deg differs'):
        augment_to_6dof(npz_in, other_table, 'right')
    without_weights = {key: value for key, value in npz_in.items() if key != 'skin_w_tibia_chain'}
    with pytest.raises(ValueError, match='no skin_w_tibia_chain'):
        augment_to_6dof(without_weights, table, 'right')


def test_save_npz_uncompressed_holds_the_same_arrays(tmp_path):
    data = {'a': np.arange(6.0).reshape(2, 3), 'name': 'x', 'n': 3}
    packed = np.load(save_npz(data, tmp_path / 'a.npz'))
    plain = np.load(save_npz(data, tmp_path / 'b.npz', compressed=False))
    for key in data:
        np.testing.assert_array_equal(packed[key], plain[key])
