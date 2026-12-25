import json

import pytest

from calibrated_kabsch.experiments import config as cfg

BASE = {
    'name': 'e_test',
    'datasets': ['skel_pop32_c00'],
    'split': {'type': 'body_kfold', 'n_folds': 4},
    'ks': [0, 1, 2],
    'methods': ['kabsch', 'holds_only', 'row_A'],
}


def test_defaults_are_filled_and_the_hash_covers_them():
    c = cfg.from_dict(BASE)
    assert (c.feature_set, c.seed, c.split.n_folds) == ('knee_angle', 0, 4)
    explicit = cfg.from_dict({**BASE, 'feature_set': 'knee_angle', 'seed': 0, 'description': ''})
    assert c.config_hash == explicit.config_hash
    assert len(c.config_hash) == 40
    assert cfg.from_dict({**BASE, 'seed': 1}).config_hash != c.config_hash


@pytest.mark.parametrize(
    ('change', 'match'),
    [
        ({'colour': 'red'}, 'unknown keys'),
        ({'split': {'type': 'random'}}, 'split type'),
        ({'split': {'type': 'body_kfold', 'n_folds': 1}}, 'n_folds'),
        ({'ks': [1, 0]}, 'sorted'),
        ({'ks': [-1]}, 'non-negative'),
        ({'methods': ['kabsch', 'kabsch']}, 'each once'),
        ({'methods': ['row_C']}, 'methods'),
        ({'feature_set': 'deformation'}, 'not built'),
        ({'split': {'type': 'cross_body_model'}}, r'\[train, test\]'),
        ({'split': {'type': 'leave_family_out'}, 'methods': ['row_B']}, 'leave_family_out'),
    ],
)
def test_refusals_name_the_key(change, match):
    with pytest.raises(ValueError, match=match):
        cfg.from_dict({**BASE, **change})


def test_missing_keys_are_refused():
    with pytest.raises(ValueError, match='missing'):
        cfg.from_dict({'name': 'x'})


def test_load_needs_the_name_of_the_file(tmp_path):
    path = tmp_path / 'other.json'
    path.write_text(json.dumps(BASE))
    with pytest.raises(ValueError, match='file name'):
        cfg.load(path)
    path = tmp_path / 'e_test.json'
    path.write_text(json.dumps(BASE))
    assert cfg.load(path).source == str(path)


def test_two_dataset_splits_name_train_and_test():
    c = cfg.from_dict({**BASE, 'datasets': ['a', 'b'], 'split': {'type': 'amplitude_shift'}})
    assert (c.train_dataset, c.test_dataset) == ('a', 'b')
    assert cfg.from_dict(BASE).train_dataset is None


def test_placement_shift_needs_a_dataset_to_test_on():
    shift = {'type': 'placement_shift'}
    assert cfg.from_dict({**BASE, 'datasets': ['a', 'b', 'c'], 'split': shift}).datasets == ['a', 'b', 'c']
    with pytest.raises(ValueError, match='placement_shift: datasets must be'):
        cfg.from_dict({**BASE, 'datasets': ['a'], 'split': shift})
