"""The skin families (sim/artefacts/): zero at pose 0, deterministic per body seed, own streams, bones
untouched, and the functional form of each family."""

import dataclasses

import numpy as np
import pytest
from artefact_helpers import flexion_table, standin_motion

from calibrated_kabsch.core.rigid_transforms import kabsch
from calibrated_kabsch.sim import motion_presets, sta_field
from calibrated_kabsch.sim.artefacts import hip_driven, hysteresis, linear_rigid, nonlinear_flexion, press
from calibrated_kabsch.sim.artefacts.base import KNEE_BAND, family_rng, skin_weights, tissue_scale
from calibrated_kabsch.sim.artefacts.registry import (
    FAMILIES,
    apply_skin,
    make_artefact,
    skin_coefficients,
    skin_displacement,
)
from calibrated_kabsch.sim.population import body_rng

SKIN = sorted(name for name, family in FAMILIES.items() if family.kind == 'skin')
DRAWING = [name for name in SKIN if name != 'press']  # press draws nothing
BODY_SEED = 3964924996
NO_LINK = {'FEMUR': 1.0, 'TIBIA': 1.0}


def default_params(name):
    return FAMILIES[name].params()


@pytest.fixture(scope='module')
def default_displacements(exam_motion):
    """Each skin family with its default settings on the exam motion, body BODY_SEED, computed once."""
    return {name: skin_displacement(name, default_params(name), exam_motion, BODY_SEED) for name in SKIN}


@pytest.mark.parametrize('name', SKIN)
def test_zero_at_pose_zero(name, exam_motion, default_displacements):
    displacement = default_displacements[name]
    assert displacement.shape == exam_motion.npz['skin_verts_no_sta'].shape
    assert np.all(displacement[0] == 0.0)
    assert np.abs(displacement).max() > 1e-4  # and it does move the skin later (> 0.1 mm)


@pytest.mark.parametrize('name', SKIN)
def test_bones_untouched_and_input_unchanged(name, exam_motion):
    npz = exam_motion.npz
    before = {key: np.array(value, copy=True) for key, value in npz.items() if isinstance(value, np.ndarray)}
    artefact = make_artefact(name, default_params(name), BODY_SEED, shard_seed=7)
    out = apply_skin(exam_motion, [artefact])
    for key, value in before.items():
        np.testing.assert_array_equal(npz[key], value)  # the input dict is not changed
        if key != 'skin_verts':
            np.testing.assert_array_equal(out[key], value)  # bones, joints, truth: untouched
    np.testing.assert_array_equal(out['skin_verts'], npz['skin_verts_no_sta'] + out['artefact_displacement'])


@pytest.mark.parametrize('name', SKIN)
def test_deterministic_per_body_seed(name, exam_motion, default_displacements):
    params = default_params(name)
    first = default_displacements[name]
    np.testing.assert_array_equal(first, skin_displacement(name, params, exam_motion, BODY_SEED))
    if name in DRAWING:
        assert not np.allclose(first, skin_displacement(name, params, exam_motion, BODY_SEED + 1))


def test_every_family_has_its_own_stream():
    draws = {name: family_rng(name, 'skin', BODY_SEED).random(4) for name in SKIN}
    draws['shape'] = body_rng(BODY_SEED, 'shape').random(4)
    draws['tissue'] = body_rng(BODY_SEED, 'tissue').random(4)
    values = [tuple(v) for v in draws.values()]
    assert len(set(values)) == len(values)


def test_families_add_up_whatever_else_is_on(exam_motion, default_displacements):
    """One family's displacement does not depend on which other families are on, or their order."""
    alone = default_displacements
    pair = [make_artefact(name, default_params(name), BODY_SEED, 0) for name in ('nonlinear_flexion', 'hysteresis')]
    together = apply_skin(exam_motion, pair)['artefact_displacement']
    np.testing.assert_array_equal(together, alone['nonlinear_flexion'] + alone['hysteresis'])
    everything = [make_artefact(name, default_params(name), BODY_SEED, 0) for name in SKIN[::-1]]
    total = apply_skin(exam_motion, everything)['artefact_displacement']
    np.testing.assert_allclose(total, sum(alone.values()), atol=1e-12)


def test_apply_skin_refuses_an_npz_with_the_sta_field(exam_motion):
    with_sta = dataclasses.replace(exam_motion, npz={**exam_motion.npz, 'sta_displacement': np.zeros(1)})
    with pytest.raises(ValueError, match='sta_field'):
        apply_skin(with_sta, [])


def test_linear_rigid_is_the_sta_field_rigid_slide_bit_for_bit(exam_motion):
    config = sta_field.STAConfig(seed=5, rigid_rotation_deg_per_rad=2.0, rigid_translation_mm_per_rad=4.0)
    params = linear_rigid.Params(rotation_deg_per_rad=2.0, translation_mm_per_rad=4.0)
    rng = sta_field.component_generators(5)['rigid']
    ours = linear_rigid.displacement(exam_motion, params, linear_rigid.coefficients(params, rng), NO_LINK)
    expected = sta_field.rigid_component(exam_motion.npz, exam_motion.table, config, 'right')
    np.testing.assert_array_equal(ours, expected)


def test_press_is_the_sta_field_press_bit_for_bit(exam_motion):
    config = sta_field.STAConfig(press_depth_mm=5.0)
    expected = sta_field.press_component(exam_motion.npz, exam_motion.table, config, 'right')
    np.testing.assert_array_equal(skin_displacement('press', press.Params(), exam_motion, BODY_SEED), expected)
    pressing = exam_motion.table['hand_press'].to_numpy() == 1
    assert pressing.any() and not pressing.all()
    assert np.all(expected[~pressing] == 0.0)


def patch_vertex(motion):
    """The thigh vertex with the largest share of the femur slide."""
    return int(np.argmax(skin_weights(motion)['FEMUR']))


def test_nonlinear_flexion_saturates():
    """Translation only, so a vertex moves by weight |c| s tanh(theta / s) exactly."""
    motion = standin_motion(flexion_table([0.0, 10.0, 45.0, 90.0]))
    params = nonlinear_flexion.Params(rotation_deg_per_rad=0.0, saturation_min_deg=30.0, saturation_max_deg=30.0)
    size = np.linalg.norm(skin_displacement('nonlinear_flexion', params, motion, BODY_SEED), axis=-1)
    vertex = patch_vertex(motion)
    s = np.radians(30.0)
    expected = s * np.tanh(np.radians([0.0, 10.0, 45.0, 90.0]) / s)
    np.testing.assert_allclose(size[:, vertex] / size[1, vertex], expected / expected[1], rtol=1e-5)
    assert size[3, vertex] / size[1, vertex] < 4.0  # a linear slide would give 9


def test_nonlinear_flexion_saturation_angle_drawn_per_body():
    params = nonlinear_flexion.Params()
    angles = [skin_coefficients('nonlinear_flexion', params, seed)['FEMUR']['saturation_rad'] for seed in range(20)]
    assert np.ptp(angles) > np.radians(10.0)
    assert np.radians(params.saturation_min_deg) <= min(angles) <= max(angles) <= np.radians(params.saturation_max_deg)


def test_hip_driven_follows_the_hip_only():
    still_hip = standin_motion(flexion_table([0.0, 30.0, 60.0, 90.0]))
    assert np.all(skin_displacement('hip_driven', hip_driven.Params(), still_hip, BODY_SEED) == 0.0)
    moving_hip = standin_motion(flexion_table([0.0, 0.0, 0.0], hip_flex_deg=[0.0, 20.0, 40.0]))
    assert np.abs(skin_displacement('hip_driven', hip_driven.Params(), moving_hip, BODY_SEED)).max() > 1e-3


def test_hip_driven_shank_share():
    coefficients = skin_coefficients('hip_driven', hip_driven.Params(tibia_share=0.0), BODY_SEED)
    assert np.all(coefficients['TIBIA'][0] == 0.0) and np.all(coefficients['TIBIA'][1] == 0.0)
    full = skin_coefficients('hip_driven', hip_driven.Params(tibia_share=1.0), BODY_SEED)
    quarter = skin_coefficients('hip_driven', hip_driven.Params(tibia_share=0.25), BODY_SEED)
    np.testing.assert_allclose(quarter['TIBIA'][1], 0.25 * full['TIBIA'][1])
    np.testing.assert_array_equal(quarter['FEMUR'][1], full['FEMUR'][1])


def test_hysteresis_lag_reaches_v_tau_at_steady_speed_and_decays_when_still():
    tau, dt, speed = 0.08, 0.1, np.radians(30.0)
    times = np.arange(60) * dt
    ramp = np.minimum(times, 3.0) * speed  # flexing at a steady speed for 3 s, then still
    lag = hysteresis.flexion_lag(ramp, times, tau)
    assert lag[0] == 0.0
    np.testing.assert_allclose(lag[29], speed * tau, rtol=1e-9)  # the steady lag
    assert abs(lag[-1]) < 1e-12 * speed  # gone after 3 s still


def test_hysteresis_depends_on_direction_and_history():
    """The same flexion reached while flexing and while extending gives opposite slides (translation only)."""
    motion = standin_motion(flexion_table([0.0, 15.0, 30.0, 45.0, 60.0, 45.0, 30.0, 15.0, 0.0]))
    params = hysteresis.Params(rotation_deg=0.0)
    displacement = skin_displacement('hysteresis', params, motion, BODY_SEED)
    vertex = patch_vertex(motion)
    flexing, extending = displacement[3, vertex], displacement[5, vertex]  # both at 45 deg
    assert np.linalg.norm(flexing) > 1e-4
    assert np.dot(flexing, extending) < 0.0


@pytest.mark.parametrize('body_seed', range(3))
def test_hysteresis_dies_away_in_the_calibration_holds(body_seed, holds_motion):
    size = np.linalg.norm(skin_displacement('hysteresis', hysteresis.Params(), holds_motion, body_seed), axis=-1)
    peak = size.max()
    for frames in motion_presets.calibration_hold_frames():
        frames = list(frames)
        assert size[frames[len(frames) // 2 :]].max() < 0.01 * peak


def test_nonuniform_is_not_a_rigid_slide(exam_motion):
    """On the rigid-skin thigh, linear_rigid is exactly rigid there and nonuniform is not."""
    npz = exam_motion.npz
    rigid = (skin_weights(exam_motion)['FEMUR'] == 1.0) & (npz['skin_w_femur'] == 1.0)
    frame = int(np.argmax(exam_motion.table['flexion_deg'].to_numpy()))
    before = npz['skin_verts_no_sta'][frame, rigid]

    def residual(name):
        moved = before + skin_displacement(name, default_params(name), exam_motion, BODY_SEED)[frame, rigid]
        fit = kabsch(before, moved)
        fitted = before @ fit[:3, :3].T + fit[:3, 3]
        return np.sqrt(np.mean(np.sum((fitted - moved) ** 2, axis=1))), np.sqrt(
            np.mean(np.sum((moved - before) ** 2, axis=1))
        )

    rigid_residual, _ = residual('linear_rigid')
    nonuniform_residual, nonuniform_size = residual('nonuniform')
    assert rigid_residual < 1e-9
    assert nonuniform_residual > 0.3 * nonuniform_size


def test_tissue_link_scales_the_amplitude(exam_motion):
    thick = {'tissue_thickness_thigh_m': 0.108, 'tissue_thickness_shank_m': 0.050}  # twice the reference
    assert tissue_scale(True, thick) == pytest.approx({'FEMUR': 2.0, 'TIBIA': 2.0})
    assert tissue_scale(False, None) == NO_LINK
    off = skin_displacement('press', press.Params(), exam_motion, BODY_SEED)
    on = skin_displacement('press', press.Params(tissue_link=True), exam_motion, BODY_SEED, thick)
    np.testing.assert_allclose(on, 2.0 * off, rtol=1e-12)
    params = linear_rigid.Params(rotation_deg_per_rad=0.0)
    off = skin_displacement('linear_rigid', params, exam_motion, BODY_SEED)
    linked = dataclasses.replace(params, tissue_link=True)
    np.testing.assert_allclose(
        skin_displacement('linear_rigid', linked, exam_motion, BODY_SEED, thick), 2.0 * off, atol=1e-15
    )


def test_tissue_link_needs_the_tissue_thickness(exam_motion):
    with pytest.raises(ValueError, match='tissue_thickness'):
        skin_displacement('nonuniform', FAMILIES['nonuniform'].params(tissue_link=True), exam_motion, BODY_SEED, {})


def test_skin_families_use_the_sta_knee_band():
    assert (KNEE_BAND.knee_band_above_mm, KNEE_BAND.knee_band_below_mm) == (100.0, 50.0)


@pytest.mark.parametrize(
    'name, bad',
    [
        ('linear_rigid', {'rotation_deg_per_rad': -1.0}),
        ('nonlinear_flexion', {'saturation_min_deg': 70.0}),
        ('hip_driven', {'tibia_share': 1.5}),
        ('hysteresis', {'tau_min_s': 0.0}),
        ('nonuniform', {'n_features': 0}),
        ('press', {'direction': 'up'}),
    ],
)
def test_params_refuse_bad_values(name, bad):
    with pytest.raises(ValueError):
        FAMILIES[name].params(**bad)
