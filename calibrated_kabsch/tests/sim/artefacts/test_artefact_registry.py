"""The artefact registry (sim/artefacts/registry.py): one file per family in one dict, the JSON configs
(every value ASSUMED), labels with the tissue link, and the tissue seed rule (MASTER_PLAN 5.5, M6 test)."""

import ast
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from artefact_helpers import standin_motion

from calibrated_kabsch import paths
from calibrated_kabsch.data.dataset import ARTEFACT_LABEL
from calibrated_kabsch.sim import motion_presets
from calibrated_kabsch.sim.artefacts import registry
from calibrated_kabsch.sim.artefacts.base import KINDS, TISSUE_LINK_LABEL, MarkerContext
from calibrated_kabsch.sim.artefacts.registry import (
    FAMILIES,
    apply_holds,
    apply_markers,
    apply_skin,
    artefact_label,
    config_paths,
    load_family_config,
    make_artefact,
    skin_coefficients,
)
from calibrated_kabsch.sim.population import body_seed

CONFIGS = paths.REPO / 'configs' / 'artefacts'
PACKAGE = Path(registry.__file__).parent
NOT_FAMILIES = {'__init__.py', 'base.py', 'registry.py', 'curves.py'}
MASTER_PLAN_FAMILIES = {
    'linear_rigid', 'nonlinear_flexion', 'hip_driven', 'hysteresis', 'nonuniform',
    'press', 'dropout', 'depth_noise_d456', 'frame_error_d0', 'hold_touch_noise',
}  # fmt: skip


def test_the_registry_has_the_master_plan_families_one_file_each():
    assert set(FAMILIES) == MASTER_PLAN_FAMILIES
    modules = {p.stem for p in PACKAGE.glob('*.py') if p.name not in NOT_FAMILIES}
    assert modules == set(FAMILIES)
    for name, family in FAMILIES.items():
        assert family.kind in KINDS
        assert 'FAMILY' in {t.id for node in ast.parse((PACKAGE / f'{name}.py').read_text()).body
                            if isinstance(node, ast.Assign) for t in node.targets if isinstance(t, ast.Name)}  # fmt: skip


@pytest.mark.parametrize('name', sorted(MASTER_PLAN_FAMILIES))
def test_every_family_has_a_config_with_the_code_defaults_all_assumed(name):
    path = CONFIGS / f'{name}.json'
    values = json.loads(path.read_text())
    assert values['family'] == name and values['kind'] == FAMILIES[name].kind
    loaded_name, params = load_family_config(path)
    assert loaded_name == name
    assert asdict(params) == asdict(FAMILIES[name].params())  # code defaults and config agree
    assert 'ASSUMED' in values['label']
    assert set(values['notes']) == set(values['params'])
    assert all('ASSUMED' in note for note in values['notes'].values())


def test_config_paths_reads_a_folder_or_a_file(tmp_path):
    assert [p.stem for p in config_paths(CONFIGS)] == sorted(MASTER_PLAN_FAMILIES)
    assert config_paths(CONFIGS / 'press.json') == [CONFIGS / 'press.json']
    with pytest.raises(ValueError, match='no family config'):
        config_paths(tmp_path)


def write_config(tmp_path, **changes):
    values = json.loads((CONFIGS / 'nonuniform.json').read_text())
    for key, value in changes.items():
        values[key] = {**values[key], **value} if isinstance(value, dict) else value
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(values))
    return path


@pytest.mark.parametrize(
    'changes, message',
    [
        ({'notes': {'length_scale_mm': 'measured'}}, "note of 'length_scale_mm' must say 'ASSUMED'"),
        ({'label': 'measured'}, "label must say 'ASSUMED'"),
        ({'params': {'amplitude': 1.0}}, 'unknown parameters'),
        ({'family': 'skin_glue'}, 'unknown artefact family'),
        ({'kind': 'markers'}, 'nonuniform is a skin family'),
        ({'params': {'length_scale_mm': -5.0}}, 'length_scale_mm'),
    ],
)
def test_bad_configs_are_refused(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        load_family_config(write_config(tmp_path, **changes))


def test_tissue_link_label_on_every_output(tmp_path):
    _, params = load_family_config(write_config(tmp_path, params={'tissue_link': True}))
    assert artefact_label(params) == f'{ARTEFACT_LABEL}; {TISSUE_LINK_LABEL}'
    assert artefact_label(FAMILIES['nonuniform'].params()) == ARTEFACT_LABEL
    artefact = make_artefact('nonuniform', params, body_seed=1, shard_seed=2)
    assert TISSUE_LINK_LABEL in artefact.label and artefact.params['tissue_link'] is True
    motion = standin_motion(motion_presets.knee_bend().iloc[:3])
    thickness = {'tissue_thickness_thigh_m': 0.06, 'tissue_thickness_shank_m': 0.03}
    out = apply_skin(motion, [artefact], thickness)
    assert TISSUE_LINK_LABEL in json.loads(out['artefacts'])[0]['label']


def test_make_artefact_seed_rule():
    """Skin families keep the body seed, recording families the shard seed."""
    for name, family in FAMILIES.items():
        artefact = make_artefact(name, family.params(), body_seed=111, shard_seed=7)
        assert artefact.seed == (111 if family.kind == 'skin' else 7)
        assert artefact.family == name and 'ASSUMED' in artefact.label


def flat(coefficients) -> np.ndarray:
    """All numbers of a coefficient structure (dicts, tuples, arrays) in a fixed order."""
    if isinstance(coefficients, dict):
        return np.concatenate([flat(coefficients[k]) for k in sorted(coefficients)] or [np.zeros(0)])
    if isinstance(coefficients, tuple):
        return np.concatenate([flat(c) for c in coefficients])
    return np.ravel(np.asarray(coefficients, dtype=float))


SKIN = sorted(n for n, f in FAMILIES.items() if f.kind == 'skin')
MIX = [
    'nonlinear_flexion',
    'hysteresis',
    'linear_rigid',
    'dropout',
    'depth_noise_d456',
    'frame_error_d0',
    'hold_touch_noise',
]


def shard_records(body: int, shard_seed: int) -> list:
    return [make_artefact(n, FAMILIES[n].params(), body, shard_seed) for n in MIX]


def test_tissue_seed_rule_holds_and_motion_shards_share_the_tissue():
    """M6 acceptance (user rule 4): the holds shard and a motion shard of one body (different shard seeds)
    get the same skin coefficients and different recording noise; another body with the same shard seed
    gets other coefficients."""
    body_a, body_b = body_seed(0, 'standin', 0), body_seed(0, 'standin', 1)
    holds, motion = shard_records(body_a, shard_seed=11), shard_records(body_a, shard_seed=12)
    other_body = shard_records(body_b, shard_seed=11)
    for h, m, o in zip(holds, motion, other_body, strict=True):
        if FAMILIES[h.family].kind == 'skin':
            assert h.seed == m.seed == body_a and o.seed == body_b
            np.testing.assert_array_equal(flat(skin_coefficients(h.family, FAMILIES[h.family].params(), h.seed)),
                                          flat(skin_coefficients(m.family, FAMILIES[m.family].params(), m.seed)))  # fmt: skip
            assert not np.allclose(flat(skin_coefficients(h.family, FAMILIES[h.family].params(), h.seed)),
                                   flat(skin_coefficients(o.family, FAMILIES[o.family].params(), o.seed)))  # fmt: skip
        else:
            assert (h.seed, m.seed, o.seed) == (11, 12, 11)

    markers = {f: {k: np.array([0.01 * k, 0.02, 0.6]) for k in range(8)} for f in range(30)}
    noisy_holds, noisy_motion = apply_markers(markers, holds), apply_markers(markers, motion)
    differs = any(noisy_holds[f].keys() != noisy_motion[f].keys() or any(
        not np.array_equal(noisy_holds[f][k], noisy_motion[f][k]) for k in noisy_holds[f].keys() & noisy_motion[f].keys())
        for f in markers)  # fmt: skip
    assert differs
    frames = {s: np.tile(np.eye(4), (4, 1, 1)) for s in ('FEMUR', 'TIBIA')}
    assert not np.allclose(apply_holds(frames, holds)['FEMUR'], apply_holds(frames, motion)['FEMUR'])


def test_tissue_seed_rule_same_pose_same_skin_in_both_shards():
    """The stateless skin families move the skin alike at the same pose in a body's holds shard and in a
    motion shard with another frame order; the shard seed plays no part."""
    holds_table = motion_presets.calibration_holds()
    order = [0, *range(60, len(holds_table)), *range(1, 60)]  # another motion through the same poses
    other_table = holds_table.iloc[order].reset_index(drop=True)
    other_table['frame'] = np.arange(len(other_table))
    holds_motion, other_motion = standin_motion(holds_table), standin_motion(other_table)
    body = body_seed(0, 'standin', 2)
    stateless = [make_artefact(n, FAMILIES[n].params(), body, s) for n, s in
                 (('linear_rigid', 11), ('nonlinear_flexion', 11), ('nonuniform', 11))]  # fmt: skip
    in_holds = apply_skin(holds_motion, stateless)['artefact_displacement']
    reseeded = [make_artefact(a.family, FAMILIES[a.family].params(), body, 12) for a in stateless]
    in_motion = apply_skin(other_motion, reseeded)['artefact_displacement']
    np.testing.assert_allclose(in_motion, in_holds[order], atol=1e-12)


def test_apply_markers_runs_the_marker_families_in_order_only():
    markers = {f: {k: np.array([0.01 * k, 0.0, 0.65]) for k in range(6)} for f in range(10)}
    records = shard_records(body_seed(0, 'standin', 0), 5)
    out = apply_markers(markers, records, MarkerContext(keep_frames=(0,)))
    assert out[0].keys() == markers[0].keys()
    assert not np.array_equal(out[0][0], markers[0][0])  # depth noise, also in kept frames
    assert apply_markers(markers, []) is markers
