"""Dataset configs (sim/dataset_config.py): the configs of configs/datasets/, resolution, scales, refusals."""

import json
from dataclasses import asdict

import pytest

from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.artefacts.base import CONSISTENCY, CONSISTENCY_LABEL, TISSUE_LINK_LABEL
from calibrated_kabsch.sim.artefacts.registry import FAMILIES, load_family_config, params_record
from calibrated_kabsch.sim.dataset_config import config_from_dict, load_dataset_config

DATASETS = REPO / 'configs' / 'datasets'
SMOKE = json.loads((DATASETS / 'smoke.json').read_text())


def test_smoke_has_8_standin_bodies_2_motions_and_3_families():
    config = load_dataset_config(DATASETS / 'smoke.json')
    assert (config.generator, config.n_bodies, len(config.motions)) == ('standin', 8, 2)
    skin = {mix[0] for mix in config.mixes}
    assert skin == {'linear_rigid', 'nonlinear_flexion', 'hysteresis'}
    assert all(mix[1:] == ('depth_noise_d456', 'dropout') for mix in config.mixes)


@pytest.mark.parametrize(
    ('name', 'generator', 'n_bodies'), [('standin_pop64', 'standin', 64), ('skel_pop32', 'skel', 32)]
)
def test_population_configs(name, generator, n_bodies):
    config = load_dataset_config(DATASETS / f'{name}.json')
    assert (config.name, config.generator, config.n_bodies) == (name, generator, n_bodies)
    assert 'hysteresis' in {mix[0] for mix in config.mixes}  # E2 holds it out


def test_family_parameters_come_from_the_artefact_configs():
    config = load_dataset_config(DATASETS / 'smoke.json')
    for name, params in config.params.items():
        assert load_family_config(REPO / 'configs' / 'artefacts' / f'{name}.json') == (name, params)
    values = config.to_dict()
    assert values['params']['hysteresis'] == params_record(config.params['hysteresis'])
    off = {CONSISTENCY: 0.0, 'shared_slide': False}  # left out of the records at these values
    assert {**values['params']['hysteresis'], **off} == asdict(config.params['hysteresis'])
    assert values['holds_motion'] == HOLDS_MOTION
    assert 'artefact_configs' not in values  # the parameters are hashed, not where they were read from


def test_hash_follows_every_setting_and_is_stable():
    config = config_from_dict(SMOKE)
    assert config.config_hash == config_from_dict(dict(SMOKE)).config_hash
    for change in ({'recording_seed': 1}, {'motion_seed': 1}, {'n_tattoos_per_segment': 6}, {'split': {'seed': 1}}):
        assert config_from_dict(SMOKE | change).config_hash != config.config_hash, change


def test_mixes_go_round_robin_over_bodies():
    config = config_from_dict(SMOKE)
    assert [config.mix_of(i)[0] for i in range(5)] == [
        'linear_rigid',
        'nonlinear_flexion',
        'hysteresis',
        'linear_rigid',
        'nonlinear_flexion',
    ]


def test_tissue_link_goes_into_the_shard_label(tmp_path):
    for path in (REPO / 'configs' / 'artefacts').glob('*.json'):
        values = json.loads(path.read_text())
        if values['family'] == 'linear_rigid':
            values['params']['tissue_link'] = True
        (tmp_path / path.name).write_text(json.dumps(values))
    config = config_from_dict(SMOKE | {'artefact_configs': str(tmp_path)})
    assert config.shard_label(config.mix_of(0)).endswith(f'; {TISSUE_LINK_LABEL}')
    assert config.shard_label(config.mix_of(1)) == SMOKE['label']


def test_population_consistency_sets_every_slide_family():
    base = config_from_dict(SMOKE)
    config = config_from_dict(SMOKE | {CONSISTENCY: 0.9})
    for name, params in config.params.items():
        expected = 0.9 if hasattr(params, CONSISTENCY) else None
        assert getattr(params, CONSISTENCY, None) == expected, name
    assert config.config_hash != base.config_hash
    assert config.to_dict()['params']['linear_rigid'][CONSISTENCY] == 0.9
    assert config.label == f"{SMOKE['label']}; {CONSISTENCY_LABEL} 0.9"  # dataset.json says it too
    assert config.shard_label(config.mix_of(0)) == config.label  # once


def test_population_consistency_zero_keeps_the_hash():
    """Explicit 0 is the family configs' value: the same config, hash and labels as before."""
    base = config_from_dict(SMOKE)
    config = config_from_dict(SMOKE | {CONSISTENCY: 0.0})
    assert config == base
    assert config.config_hash == base.config_hash
    assert CONSISTENCY not in json.dumps(base.to_dict())
    assert config.shard_label(config.mix_of(0)) == SMOKE['label']


def test_hold_flexions_default_to_todays_holds_and_stay_out_of_the_hash():
    base = config_from_dict(SMOKE)
    assert base.hold_flexions_deg == (0.0, 30.0, 60.0, 90.0)
    assert 'hold_flexions_deg' not in base.to_dict()
    assert config_from_dict(SMOKE | {'hold_flexions_deg': [0, 30, 60, 90]}).config_hash == base.config_hash
    six = config_from_dict(SMOKE | {'hold_flexions_deg': [0, 15, 30, 60, 90, 110]})
    assert six.hold_flexions_deg == (0.0, 15.0, 30.0, 60.0, 90.0, 110.0)
    assert six.to_dict()['hold_flexions_deg'] == [0.0, 15.0, 30.0, 60.0, 90.0, 110.0]
    assert six.config_hash != base.config_hash


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ({'hold_flexions_deg': [15, 30]}, 'first calibration hold must be at 0 deg'),
        ({'hold_flexions_deg': []}, 'at least one flexion'),
        ({'hold_flexions_deg': [0, 30, 30]}, 'names a flexion twice'),
        ({CONSISTENCY: 1.5}, CONSISTENCY),
        ({CONSISTENCY: 0.5, 'mixes': [['press', 'dropout']]}, 'no family of the mixes has one'),
        ({'colour': 'red'}, 'unknown keys'),
        ({'skin_scale': -1}, 'expected 0 or more'),
        ({'recording_scale': 2, 'mixes': [['linear_rigid']]}, 'no markers family'),
        ({'label': 'synthetic stand-in'}, "must say 'synthetic' and 'ASSUMED'"),
        ({'generator': 'blender'}, 'generator'),
        ({'n_bodies': 0}, 'n_bodies'),
        ({'side': 'middle'}, 'side'),
        ({'motions': []}, 'motions is empty'),
        ({'motions': ['exam', 'exam']}, 'twice'),
        ({'motions': ['jog']}, "motion 'jog'"),
        ({'motions': [HOLDS_MOTION]}, 'every body gets its holds shard anyway'),
        ({'mixes': [[]]}, 'non-empty'),
        ({'mixes': [['dropout', 'dropout']]}, 'names a family twice'),
        ({'mixes': [['frame_error_d0']]}, 'holds family'),
        ({'mixes': [['wobble']]}, 'unknown artefact family'),
        ({'n_tattoos_per_segment': 2}, 'n_tattoos_per_segment'),
        ({'split': {'test_fraction': 1.0}}, 'test_fraction'),
        ({'n_bodies': 2}, 'gives 0 of 2 bodies for testing'),  # round(0.25 * 2) = 0
        ({'n_bodies': 2, 'split': {'test_fraction': 0.75}}, 'gives 2 of 2 bodies'),
        ({'name': '../smoke'}, 'plain folder name'),
        ({'motions': 'exam'}, 'motions must be a list'),
        ({'mixes': ['linear_rigid', 'dropout']}, 'mixes a list of lists'),
    ],
)
def test_bad_configs_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        config_from_dict(SMOKE | change)


def test_load_names_the_file(tmp_path):
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(SMOKE | {'n_bodies': 0}))
    with pytest.raises(ValueError, match='bad.json'):
        load_dataset_config(path)


def test_a_config_without_test_split_is_fine():
    config = config_from_dict(SMOKE | {'n_bodies': 1, 'split': {'test_fraction': 0.0}})
    assert config.split.n_test(config.n_bodies) == 0


def test_stand_in_configs_call_themselves_the_fallback():
    """SKEL bodies are the main dataset; every stand-in dataset says it is the CI and no-licence fallback."""
    for path in sorted(DATASETS.glob('*.json')):
        config = load_dataset_config(path)
        fallback = 'CI and no-licence fallback' in config.label
        assert fallback == (config.generator == 'standin'), path.name


@pytest.mark.parametrize('base', ['skel_pop32', 'standin_pop64'])
@pytest.mark.parametrize(('suffix', 'consistency'), [('c00', 0.0), ('c05', 0.5), ('c09', 0.9)])
def test_consistency_variants(base, suffix, consistency):
    """The variants differ from their base dataset only in name, label, holds and consistency."""
    config = load_dataset_config(DATASETS / f'{base}_{suffix}.json')
    original = load_dataset_config(DATASETS / f'{base}.json')
    assert config.name == f'{base}_{suffix}'
    assert config.hold_flexions_deg == (0.0, 15.0, 30.0, 60.0, 90.0, 110.0)
    assert {getattr(p, CONSISTENCY) for p in config.params.values() if hasattr(p, CONSISTENCY)} == {consistency}
    assert f'{CONSISTENCY_LABEL} {consistency:g}' in config.label and 'six calibration holds' in config.label
    assert config.label.count(CONSISTENCY_LABEL) == 1
    for key in ('generator', 'n_bodies', 'population_seed', 'betas_std', 'side', 'motions', 'mixes', 'motion_seed'):
        assert getattr(config, key) == getattr(original, key), key
    assert (config.recording_seed, config.n_tattoos_per_segment, config.split) == (
        original.recording_seed,
        original.n_tattoos_per_segment,
        original.split,
    )


STA_OFF_AMPLITUDES = {
    'linear_rigid': ('rotation_deg_per_rad', 'translation_mm_per_rad'),
    'nonlinear_flexion': ('rotation_deg_per_rad', 'translation_mm_per_rad'),
    'hip_driven': ('rotation_deg_per_rad', 'translation_mm_per_rad'),
    'hysteresis': ('rotation_deg', 'translation_mm'),
    'nonuniform': ('amplitude_mm_per_rad',),
    'press': ('depth_mm',),
    'depth_noise_d456': ('sigma_mm_at_reference',),
    'dropout': ('rate',),
}


def test_sta_off_variant_zeroes_every_amplitude_and_nothing_else():
    """skel_pop32_c00 with skin_scale and recording_scale 0: every artefact amplitude is 0."""
    config = load_dataset_config(DATASETS / 'skel_pop32_sta_off.json')
    original = load_dataset_config(DATASETS / 'skel_pop32_c00.json')
    assert config.name == 'skel_pop32_sta_off' and 'STA off' in config.label and 'synthetic' in config.label
    assert set(config.params) == set(STA_OFF_AMPLITUDES) == set(original.params)
    for name, amplitudes in STA_OFF_AMPLITUDES.items():
        for key, value in vars(config.params[name]).items():
            assert value == (0.0 if key in amplitudes else getattr(original.params[name], key)), (name, key)
    for key in ('generator', 'n_bodies', 'population_seed', 'side', 'motions', 'mixes', 'hold_flexions_deg', 'split'):
        assert getattr(config, key) == getattr(original, key), key


def test_scales_multiply_the_amplitudes_of_their_kind_only():
    base = config_from_dict(SMOKE).params
    skin = config_from_dict(SMOKE | {'skin_scale': 1.5}).params
    recording = config_from_dict(SMOKE | {'recording_scale': 2}).params
    assert skin['hysteresis'].translation_mm == 1.5 * base['hysteresis'].translation_mm
    assert skin['hysteresis'].tau_max_s == base['hysteresis'].tau_max_s  # a time constant, not an amplitude
    assert (skin['dropout'], skin['depth_noise_d456']) == (base['dropout'], base['depth_noise_d456'])
    assert recording['dropout'].rate == 2 * base['dropout'].rate
    assert recording['linear_rigid'] == base['linear_rigid']


def test_a_scale_of_1_keeps_the_hash():
    scales = {'skin_scale': 1, 'recording_scale': 1}
    assert config_from_dict(SMOKE | scales).config_hash == config_from_dict(SMOKE).config_hash


def test_every_skin_and_marker_family_names_its_amplitudes():
    for name, family in FAMILIES.items():
        if family.kind != 'holds':
            params = load_family_config(REPO / 'configs' / 'artefacts' / f'{name}.json')[1]
            assert family.amplitudes and all(getattr(params, key) > 0 for key in family.amplitudes), name


def test_layout_from_is_recorded_only_when_it_is_used():
    plain = load_dataset_config(REPO / 'configs' / 'datasets' / 'skel_pop32_covered_c00.json')
    assert plain.layout_from is None and 'layout_from' not in plain.to_dict()
    for name in ('c00', 'close', 'high', 'very_high', 'spread'):
        hip = load_dataset_config(REPO / 'configs' / 'datasets' / f'skel_pop32_hip_{name}.json').to_dict()
        base = load_dataset_config(REPO / 'configs' / 'datasets' / f'skel_pop32_covered_{name}.json').to_dict()
        assert hip.pop('layout_from') == base['name'] and hip['motions'] == ['hip_holds', 'knee_hip']
        differ = {key for key in base if hip[key] != base[key]}
        assert differ == {'name', 'label', 'motions'} and base['name'] in hip['label']
