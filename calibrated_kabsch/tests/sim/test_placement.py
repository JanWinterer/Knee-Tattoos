import copy
import json

import pytest

from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.dataset_config import config_from_dict, load_dataset_config
from calibrated_kabsch.sim.placement import PLACEMENT_LABEL, placement_from_dict

CONFIGS = sorted(p.stem for p in (REPO / 'configs' / 'datasets').glob('*.json'))
# covered: a strict one, repaired; fitted: a covered one with the other skin model; hip: with other motions
PLAIN = [name for name in CONFIGS if not any(word in name for word in ('strict', 'covered', 'fitted', 'hip'))]

STRICT = {
    'femur': {'sector_deg': [45, 90], 'toward': 'lateral', 'distance': [80, 150], 'distance_unit': 'mm'},
    'tibia': {
        'sector_deg': [22.5, 67.5],
        'toward': 'medial',
        'distance': [1 / 3, 2 / 3],
        'distance_unit': 'tibia_length',
    },
}


def smoke_values():
    return json.loads((REPO / 'configs' / 'datasets' / 'smoke.json').read_text())


@pytest.mark.parametrize('name', PLAIN)
def test_configs_without_placement_do_not_record_it(name):
    config = load_dataset_config(REPO / 'configs' / 'datasets' / f'{name}.json')
    assert config.placement is None
    assert 'placement' not in config.to_dict()


@pytest.mark.parametrize('name', ['close', 'high', 'very_high', 'spread'])
def test_placement_presets_differ_from_the_main_dataset_in_the_distances_only(name):
    main, preset = (
        load_dataset_config(REPO / 'configs' / 'datasets' / f'skel_pop32_covered_{n}.json').to_dict()
        for n in ('c00', name)
    )
    assert {key for key in main | preset if main.get(key) != preset.get(key)} == {'name', 'label', 'placement'}
    for segment in ('femur', 'tibia'):
        rules = [c['placement'].pop(segment) for c in (main, preset)]
        assert {key for key in rules[0] if rules[0][key] != rules[1][key]} == {'distance'}
    assert main['placement'] == preset['placement']
    assert 'stress test only' in preset['label'] and 'stress test only' not in main['label']


def test_placement_goes_into_the_records_hash_and_label():
    plain = config_from_dict(smoke_values())
    strict = config_from_dict({**smoke_values(), 'placement': STRICT})
    assert strict.config_hash != plain.config_hash
    record = strict.to_dict()['placement']
    assert record['femur']['distance'] == [80.0, 150.0] and record['tibia']['distance_unit'] == 'tibia_length'
    assert placement_from_dict(record) == strict.placement  # the record reads back
    assert PLACEMENT_LABEL in strict.shard_label(strict.mixes[0])
    assert PLACEMENT_LABEL not in plain.shard_label(plain.mixes[0])
    json.dumps(strict.to_dict())  # plain JSON


def test_band_in_metres_per_body():
    p = placement_from_dict(STRICT)
    assert p.femur.band_m(0.40) == pytest.approx((0.080, 0.150))
    assert p.tibia.band_m(0.42) == pytest.approx((0.14, 0.28))


@pytest.mark.parametrize(
    'change, message',
    [
        (lambda v: v['femur'].update(sector_deg=[90, 45]), 'sector_deg'),
        (lambda v: v['tibia'].update(toward='up'), 'toward'),
        (lambda v: v['femur'].update(distance_unit='cm'), 'distance_unit'),
        (lambda v: v['femur'].update(distance=[150, 80]), 'distance'),
        (lambda v: v['femur'].pop('toward'), 'keys'),
        (lambda v: v.update(cameras='one'), 'cameras'),
        (lambda v: v.update(sites='vertex'), 'sites'),
        (lambda v: v.update(min_tattoos=2), 'min_tattoos'),
        (lambda v: v.update(spacing=15), 'unknown keys'),
    ],
)
def test_bad_placements_are_refused(change, message):
    values = copy.deepcopy(STRICT)
    change(values)
    with pytest.raises(ValueError, match=message):
        config_from_dict({**smoke_values(), 'placement': values})
