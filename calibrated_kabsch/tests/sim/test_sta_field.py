"""Test 8: the STA field (sim/sta_field.py) on the stand-in.

Zero at pose 0, bones untouched, the rigid slide recovered from sta_displacement matches the config, the
same seed gives the same output, another seed a different one.
"""

import dataclasses
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core.rigid_transforms import inv_T, kabsch
from calibrated_kabsch.data.skel import true_bone_frames
from calibrated_kabsch.sim import motion_presets, sta_field
from calibrated_kabsch.sim.skel6dof import augment_to_6dof
from calibrated_kabsch.sim.sta_field import STAConfig, apply_sta

ALL_ON = STAConfig(
    seed=3,
    rigid_rotation_deg_per_rad=2.0,
    rigid_translation_mm_per_rad=4.0,
    bump_mm_per_rad=2.0,
    hysteresis_mm=1.0,
    press_depth_mm=5.0,
)
RIGID_ONLY = STAConfig(seed=3, rigid_rotation_deg_per_rad=2.0, rigid_translation_mm_per_rad=4.0)
EXACT = 1e-9


@pytest.fixture
def exam_6dof(standin_export):
    """The exam preset (flexion, hip, stress tests, hand press) on the rigid-skin stand-in, no STA yet."""
    table = motion_presets.exam(fps=5.0)
    return augment_to_6dof(standin_export(table, 'right', rigid_skin=True), table, 'right'), table


def test_sta_off_adds_nothing(exam_6dof):
    npz, table = exam_6dof
    out = apply_sta(npz, table, STAConfig(), 'right')
    assert not out['sta_displacement'].any()
    assert np.array_equal(out['skin_verts'], npz['skin_verts_no_sta'])


def test_every_component_is_zero_at_pose_zero_and_bones_are_untouched(exam_6dof):
    npz, table = exam_6dof
    out = apply_sta(npz, table, ALL_ON, 'right')
    assert not out['sta_displacement'][0].any()  # exactly zero
    assert np.abs(out['sta_displacement']).max() > 1e-3  # and the field is really on
    for key in ('bone_verts', 'bone_transforms', 'joints', 'skin_verts_no_sta', 'dof_true', 'knee_deg'):
        assert np.array_equal(out[key], npz[key]), key
    assert np.array_equal(out['skin_verts'], npz['skin_verts_no_sta'] + out['sta_displacement'])


@pytest.mark.parametrize(
    'segment, weight_key, beyond_band',
    [
        ('FEMUR', 'skin_w_femur', lambda heights: heights > 0.1),
        ('TIBIA', 'skin_w_tibia_chain', lambda heights: heights < -0.05),
    ],
)
def test_rigid_slide_recovered_from_the_displacement(exam_6dof, segment, weight_key, beyond_band):
    """On skin that is fully one segment's and outside the knee band, the STA is exactly the configured
    rigid slide. Kabsch on (skin without STA -> skin with STA) recovers it; it is compared with the slide
    computed here from the drawn coefficients."""
    npz, table = exam_6dof
    out = apply_sta(npz, table, RIGID_ONLY, 'right')
    heights = sta_field.skin_heights(npz, 'right')
    fully_this_segment = (npz[weight_key] == 1.0) & beyond_band(heights)
    assert fully_this_segment.sum() > 50

    rotation_per_driver, translation_per_driver = sta_field.rigid_coefficients(RIGID_ONLY)[segment]
    drivers_rad = sta_field.joint_drivers_rad(table)
    T_world_bone = dict(zip(('FEMUR', 'TIBIA'), true_bone_frames(npz, 'right'), strict=True))[segment]
    for frame in range(0, len(table), 7):
        skin_before = npz['skin_verts_no_sta'][frame, fully_this_segment]
        skin_after = out['skin_verts'][frame, fully_this_segment]
        slide_world = kabsch(skin_before, skin_after)
        # the same slide seen in the bone frame: inv(bone) @ slide_world @ bone
        slide_in_bone = inv_T(T_world_bone[frame]) @ slide_world @ T_world_bone[frame]
        expected_rotation = Rotation.from_rotvec(rotation_per_driver @ drivers_rad[frame]).as_matrix()
        expected_translation = translation_per_driver @ drivers_rad[frame]
        assert np.abs(slide_in_bone[:3, :3] - expected_rotation).max() < EXACT
        assert np.abs(slide_in_bone[:3, 3] - expected_translation).max() < EXACT


def test_same_seed_same_output_other_seed_different(exam_6dof):
    npz, table = exam_6dof
    first = apply_sta(npz, table, ALL_ON, 'right')['sta_displacement']
    again = apply_sta(npz, table, ALL_ON, 'right')['sta_displacement']
    other = apply_sta(npz, table, dataclasses.replace(ALL_ON, seed=4), 'right')['sta_displacement']
    assert np.array_equal(first, again)
    assert np.abs(first - other).max() > 1e-4


def test_press_only_where_the_hand_presses(exam_6dof):
    npz, table = exam_6dof
    press_only = STAConfig(press_depth_mm=5.0)
    displacement = apply_sta(npz, table, press_only, 'right')['sta_displacement']
    pressed = table['hand_press'].to_numpy() == 1.0
    assert not displacement[~pressed].any()
    centre = sta_field.press_centre_vertex(npz, press_only, 'right')
    depth_at_centre_m = np.linalg.norm(displacement[pressed, centre], axis=-1)
    assert np.allclose(depth_at_centre_m, 0.005)


def test_hysteresis_is_zero_while_the_knee_is_still(exam_6dof):
    npz, table = exam_6dof
    displacement = apply_sta(npz, table, STAConfig(hysteresis_mm=1.0), 'right')['sta_displacement']
    still = sta_field.flexion_velocity_sign(table) == 0
    assert still.any() and not displacement[still].any()


def test_config_json_round_trip_and_unknown_keys(tmp_path):
    path = tmp_path / 'sta.json'
    path.write_text(json.dumps({'_comment': 'ASSUMED', 'seed': 5, 'bump_mm_per_rad': 1.5}))
    config = sta_field.load_config(path)
    assert config.seed == 5 and config.bump_mm_per_rad == 1.5 and config.hysteresis_mm == 0.0
    assert sta_field.config_from_dict(json.loads(sta_field.config_to_json(config))) == config
    with pytest.raises(ValueError, match='Unknown STA settings'):
        sta_field.config_from_dict({'bump_height': 1.0})


def pre_m6_rigid_component(npz, table, config, side):
    """sta_field.rigid_component as it was before it was split up (git show 2bcee16), kept as the reference."""
    from scipy.spatial.transform import Rotation

    from calibrated_kabsch.sim.skel6dof import transform_points

    rng = sta_field.component_generators(config.seed)['rigid']
    coefficients = {}
    for segment in sta_field.SEGMENTS:
        rotation_per_driver = rng.normal(size=(3, 4)) * np.radians(config.rigid_rotation_deg_per_rad)
        translation_per_driver = rng.normal(size=(3, 4)) * config.rigid_translation_mm_per_rad / 1000.0
        coefficients[segment] = (rotation_per_driver, translation_per_driver)
    drivers_rad = sta_field.joint_drivers_rad(table)
    slides = {
        segment: (Rotation.from_rotvec(drivers_rad @ rotation.T).as_matrix(), drivers_rad @ translation.T)
        for segment, (rotation, translation) in coefficients.items()
    }
    skin_verts = np.asarray(npz['skin_verts_no_sta'], dtype=float)
    weights = sta_field.segment_skin_weights(npz, config, side)
    frames = sta_field.anatomical_bone_frames(npz, side)
    displacement = np.zeros_like(skin_verts)
    for segment in sta_field.SEGMENTS:
        slide_rotations, slide_translations = slides[segment]
        T_world_bone = frames[segment]
        skin_in_bone = transform_points(inv_T(T_world_bone), skin_verts)
        shift_in_bone = (
            np.einsum('pij,pnj->pni', slide_rotations - np.eye(3)[None], skin_in_bone) + slide_translations[:, None, :]
        )
        shift_in_world = np.einsum('pij,pnj->pni', T_world_bone[:, :3, :3], shift_in_bone)
        displacement += weights[segment][None, :, None] * shift_in_world
    return displacement


@pytest.mark.parametrize('side', ['right', 'left'])
@pytest.mark.parametrize('seed', [0, 3])
def test_rigid_component_is_the_pre_m6_code_bit_for_bit(standin_export, side, seed):
    """The rigid slide is split into draw_rigid_coefficients, linear_slides and slide_displacement (shared with
    sim/artefacts/); the output must not change by one bit, nor that of apply_sta."""
    table = motion_presets.exam(fps=2.0)
    npz = augment_to_6dof(standin_export(table, side), table, side)
    config = dataclasses.replace(sta_field.load_config(sta_field_config_path()), seed=seed)
    reference = pre_m6_rigid_component(npz, table, config, side)
    np.testing.assert_array_equal(sta_field.rigid_component(npz, table, config, side), reference)
    expected = np.zeros_like(reference)  # sta_displacement adds the components in this order
    expected += reference
    expected += sta_field.bump_component(npz, table, config)
    expected += sta_field.hysteresis_component(npz, table, config, side)
    expected += sta_field.press_component(npz, table, config, side)
    np.testing.assert_array_equal(apply_sta(npz, table, config, side)['sta_displacement'], expected)


def sta_field_config_path():
    from calibrated_kabsch import paths

    return paths.REPO / 'configs' / 'sta_default.json'
