"""Body populations (sim/population.py): seeded, distinct, default stand-in unchanged, SKEL betas clipped.

The SKEL test exports one sampled body with scripts/knee_bend_export.py and skips without the licensed
models. Shapes and betas are synthetic; the stand-in ranges are ASSUMED.
"""

import ast
import dataclasses
import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest

from calibrated_kabsch.data import io
from calibrated_kabsch.data.dataset import ANTHROPOMETRICS, Body
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim import population
from calibrated_kabsch.sim.standin import StandinShape, make_standin_npz, standin_arrays


def test_same_seed_same_bodies_and_a_larger_population_starts_with_them():
    two = population.sample_bodies(2, 'standin', seed=5)
    assert two == population.sample_bodies(2, 'standin', seed=5)
    assert [body.body_id for body in two] == ['standin_000', 'standin_001']
    assert [body.seed for body in two] == [population.body_seed(5, 'standin', index) for index in range(2)]
    assert population.sample_bodies(5, 'skel', seed=5)[:3] == population.sample_bodies(3, 'skel', seed=5)


def test_other_seed_other_bodies_and_generators_share_no_seed():
    seeds = {population.body_seed(0, 'standin', index) for index in range(100)}
    assert len(seeds) == 100 and all(0 <= seed < 2**32 for seed in seeds)
    assert seeds.isdisjoint(population.body_seed(1, 'standin', index) for index in range(100))
    assert seeds.isdisjoint(population.body_seed(0, 'skel', index) for index in range(100))


def test_standin_bodies_are_distinct_within_the_ranges_and_measured():
    bodies = population.sample_bodies(6, 'standin', seed=0)
    shapes = [StandinShape(**body.shape) for body in bodies]
    assert len(set(shapes)) == 6
    default = StandinShape()
    for body, shape in zip(bodies, shapes, strict=True):
        assert (body.generator, body.gender, body.betas) == ('standin', 'standin', ())
        assert abs(shape.femur_length_m - default.femur_length_m) <= population.LENGTH_SPREAD_M
        assert abs(shape.tibia_length_m - default.tibia_length_m) <= population.LENGTH_SPREAD_M
        thigh_scale = shape.thigh_radius_knee_m / default.thigh_radius_knee_m
        calf_scale = shape.calf_radius_ankle_m / default.calf_radius_ankle_m
        assert shape.thigh_radius_hip_m / default.thigh_radius_hip_m == pytest.approx(thigh_scale)  # taper kept
        assert shape.calf_radius_knee_m / default.calf_radius_knee_m == pytest.approx(calf_scale)
        assert population.RADIUS_SCALE[0] <= thigh_scale <= population.RADIUS_SCALE[1]
        assert population.RADIUS_SCALE[0] <= calf_scale <= population.RADIUS_SCALE[1]
        assert list(body.anthropometrics) == list(ANTHROPOMETRICS)
        assert body.anthropometrics['thigh_length_m'] == pytest.approx(shape.femur_length_m, abs=1e-12)
    girths = [body.anthropometrics['thigh_girth_m'] for body in bodies]
    assert len(set(girths)) == 6


def test_default_standin_is_unchanged():
    """No shape and the default shape give the same arrays; the hip, knee, ankle and mesh sizes are those of
    the stand-in before M5 (the full arrays were compared bit for bit with files written before the change)."""
    plain, shaped = standin_arrays(), standin_arrays(shape=StandinShape())
    assert list(plain) == list(shaped)
    for key in plain:
        assert plain[key].dtype == shaped[key].dtype and plain[key].tobytes() == shaped[key].tobytes(), key
    assert plain['joints'][0, 1].tolist() == pytest.approx([-0.09, 0.90, 0.0])  # hip, as before M5
    assert plain['joints'][0, 2, 1] == pytest.approx(0.48) and plain['joints'][0, 3, 1] == pytest.approx(0.08)
    assert plain['skin_verts'].shape == (46, 3906, 3) and plain['bone_verts'].shape == (46, 790, 3)
    body = population.standin_body('standin_avg', None)
    assert body.shape == dataclasses.asdict(StandinShape()) and body.seed is None


def test_shape_changes_the_leg_and_needs_an_output_file(tmp_path):
    shape = StandinShape(femur_length_m=0.45, tibia_length_m=0.38)
    joints = standin_arrays(shape=shape, dtype=np.float64)['joints'][0]
    assert joints[3, 1] == pytest.approx(0.08)  # the ankle keeps its height
    assert joints[1, 1] - joints[2, 1] == pytest.approx(0.45) and joints[2, 1] - joints[3, 1] == pytest.approx(0.38)
    with pytest.raises(ValueError, match='Give out='):
        make_standin_npz('right', shape=shape)
    written = io.load_npz(make_standin_npz('right', tmp_path / 'b.npz', shape=shape))
    assert np.array_equal(written['joints'], standin_arrays(shape=shape)['joints'])


def test_betas_are_standard_normal_clipped_and_seeded():
    betas = np.array([population.draw_betas(seed) for seed in range(2000)])
    assert betas.shape == (2000, population.N_BETAS)
    assert np.abs(betas).max() <= population.BETAS_CLIP
    assert abs(betas.mean()) < 0.03 and 0.95 < betas.std() < 1.02  # clipping at 2.5 sd trims about 1 %
    assert np.array_equal(population.draw_betas(7), population.draw_betas(7))
    wide = population.draw_betas(7, std=3.0)
    assert np.abs(wide).max() == population.BETAS_CLIP  # some reach the clip
    assert np.array_equal(np.sign(wide), np.sign(population.draw_betas(7)))  # same draws, scaled


def test_skel_bodies_alternate_genders_and_carry_their_seeded_betas():
    bodies = population.sample_bodies(4, 'skel', seed=0, betas_std=0.5)
    assert [body.gender for body in bodies] == ['male', 'female', 'male', 'female']
    for body in bodies:
        assert body.generator == 'skel' and body.shape == {} and body.anthropometrics == {}
        assert body.betas == tuple(population.draw_betas(body.seed, std=0.5))


def test_body_streams_are_independent_and_reproducible():
    """The streams differ. That the holds and motions of a body share the tissue is M6's acceptance test."""
    shape, tissue = population.body_rng(11, 'shape'), population.body_rng(11, 'tissue')
    a, b = shape.standard_normal(5), tissue.standard_normal(5)
    assert not np.allclose(a, b)
    assert np.array_equal(a, population.body_rng(11, 'shape').standard_normal(5))
    with pytest.raises(ValueError):
        population.body_rng(11, 'noise')


def test_body_records_round_trip_through_json():
    for body in population.sample_bodies(2, 'standin', 3) + population.sample_bodies(2, 'skel', 3):
        assert Body(**json.loads(json.dumps(dataclasses.asdict(body)))) == body


def test_measured_needs_the_export_of_that_body():
    body = population.sample_bodies(1, 'standin', 0)[0]
    export = standin_arrays(shape=StandinShape(**body.shape), dtype=np.float64)
    assert population.measured(dataclasses.replace(body, anthropometrics={}), export) == body
    skel = population.sample_bodies(1, 'skel', 0)[0]
    with pytest.raises(ValueError, match='is not body skel_000'):
        population.measured(skel, export)  # a stand-in export
    with pytest.raises(ValueError, match='is not body skel_000'):
        population.measured(skel, export | {'gender': np.array('male')})  # zero betas


def test_unknown_generator_is_refused():
    with pytest.raises(ValueError, match='generator'):
        population.sample_bodies(1, 'smpl', 0)


def test_export_script_has_the_population_number_of_betas():
    """scripts/knee_bend_export.py keeps its own N_BETAS, so its default export needs no calibrated_kabsch."""
    tree = ast.parse((REPO / 'scripts' / 'knee_bend_export.py').read_text())
    values = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign) and [getattr(target, 'id', None) for target in node.targets] == ['N_BETAS']
    ]
    assert values == [population.N_BETAS]


# --- SKEL (licensed models only) ------------------------------------------------------------------------------


def skel_available() -> bool:
    has_models = all((REPO / 'models' / 'skel' / f'skel_{g}.pkl').exists() for g in ('male', 'female'))
    return has_models and all(importlib.util.find_spec(name) for name in ('torch', 'skel'))


@pytest.mark.skipif(not skel_available(), reason='needs torch, skel and the licensed SKEL models in models/skel/')
def test_skel_export_refuses_betas_beyond_the_clip(tmp_path):
    export = [sys.executable, 'scripts/knee_bend_export.py', '--betas=0,-2.6', '--out', str(tmp_path / 'x.npz')]
    refused = subprocess.run(export, cwd=REPO, capture_output=True, text=True)
    assert refused.returncode == 2 and 'within +-2.5' in refused.stderr
    assert not (tmp_path / 'x.npz').exists()


@pytest.mark.skipif(not skel_available(), reason='needs torch, skel and the licensed SKEL models in models/skel/')
def test_skel_export_of_a_sampled_body(tmp_path):
    """The female body of a population: exported with its betas seed, checked, measured."""
    body = population.sample_bodies(2, 'skel', seed=0)[1]
    out = tmp_path / f'knee_bend_anim_{body.body_id}_female_right.npz'
    export = [sys.executable, 'scripts/knee_bend_export.py', '--gender', 'female', '--betas-seed', str(body.seed)]
    subprocess.run(export + ['--out', str(out)], cwd=REPO, check=True, capture_output=True)
    checked = subprocess.run(
        [sys.executable, 'scripts/check_export.py', str(out)], cwd=REPO, capture_output=True, text=True
    )
    assert checked.returncode == 0, checked.stdout
    assert 'height plausible' in checked.stdout
    npz = io.load_npz(out)
    assert np.array_equal(npz['betas'], np.float32(body.betas)) and str(npz['gender']) == 'female'
    measured = population.measured(body, npz)
    assert list(measured.anthropometrics) == list(ANTHROPOMETRICS)
    values = measured.anthropometrics
    assert 1.3 < values['height_m'] < 2.1
    assert 0.30 < values['thigh_length_m'] < 0.55 and 0.30 < values['shank_length_m'] < 0.55
    assert values['calf_girth_m'] < values['thigh_girth_m'] < 0.9
    assert 0.05 < values['knee_width_m'] < 0.2
    assert 0.005 < values['tissue_thickness_shank_m'] < values['tissue_thickness_thigh_m'] < 0.15
