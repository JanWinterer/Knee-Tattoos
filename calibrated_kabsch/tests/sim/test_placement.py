import copy
import json

import pytest

from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.dataset_config import config_from_dict, load_dataset_config
from calibrated_kabsch.sim.placement import PLACEMENT_LABEL, placement_from_dict

# config hashes of every dataset config committed before M13b (printed at f478f51, before sim/placement.py)
HASHES_BEFORE_M13B = {
    'skel_pop32': '16f8bbc3b53c4677668c3dc1787e95a4b298ff91',
    'skel_pop32_amp15': '0f6a3f82faaa557b41e8cfa15fb272488660285f',
    'skel_pop32_c00': 'eab526d54aba3367941c53cf781a1b4baab0b2e3',
    'skel_pop32_c05': '76b3af104a0ea294ccb29c722c81462505ad327b',
    'skel_pop32_c09': '56434772f7fb4789315bc02f9bfb6e8150aea695',
    'skel_pop32_e10_bone_fixed': '6edacdff19e708f5174c148059704f09f6683595',
    'skel_pop32_e10_shared_slide': 'd3d2993c439e1be4b24d84d298f4f59a2117cc23',
    'skel_pop32_sta_off': 'e9d79bda769d7fddedaa115e16ce6c1168e5d7f1',
    'smoke': 'ff7b3e7ab13bf15027b4f1a27bee73bf442525dd',
    'standin_pop64': '8e4bfc9b97a156db95217c7f565bef5debf6004a',
    'standin_pop64_c00': '0a2589c917e2640e09f839d341085845d634cd09',
    'standin_pop64_c05': '88ae596cd18cca2fcc692e6f87e15e1b11c29eda',
    'standin_pop64_c09': '51b5c9f761c9f2bc020888d59327c8b94a5ec7f0',
}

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


@pytest.mark.parametrize('name', sorted(HASHES_BEFORE_M13B))
def test_configs_without_placement_keep_their_hash(name):
    config = load_dataset_config(REPO / 'configs' / 'datasets' / f'{name}.json')
    assert config.placement is None
    assert 'placement' not in config.to_dict()
    assert config.config_hash == HASHES_BEFORE_M13B[name]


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
