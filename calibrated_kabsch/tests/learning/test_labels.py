"""The label of a synthetic result (learning/labels.py)."""

import json

import pytest

from calibrated_kabsch.learning import labels


def test_the_families_of_a_dataset_share_one_population_consistency():
    assert labels.dataset_consistency({'linear_rigid': {'population_consistency': 0.5}, 'press': {}}) == 0.5
    assert labels.dataset_consistency({'linear_rigid': {}, 'press': {}}) == 0.0
    with pytest.raises(ValueError, match='different'):
        labels.dataset_consistency({'a': {'population_consistency': 0.5}, 'b': {'population_consistency': 0.9}})


def test_run_label_names_the_body_kinds_and_datasets_used():
    skel = [
        {'name': f'skel_pop32_{c}', 'generator': 'skel', 'consistency': int(c[1:]) / 10} for c in ('c00', 'c05', 'c09')
    ]
    standin = [{'name': 'standin_pop64_c00', 'generator': 'standin', 'consistency': 0.0}]
    only_skel = labels.run_label(skel)
    assert only_skel.startswith('synthetic: SKEL bodies (skel_pop32_c00, skel_pop32_c05, skel_pop32_c09); ASSUMED')
    assert 'stand-in' not in only_skel and 'TRACKING-ONLY' in only_skel
    assert 'ASSUMED population consistency 0 (skel_pop32_c00), 0.5 (skel_pop32_c05), 0.9 (skel_pop32_c09)' in only_skel
    both = labels.run_label(standin + skel)  # SKEL first, whatever the order of the datasets
    assert both.startswith(
        'synthetic: SKEL bodies (skel_pop32_c00, skel_pop32_c05, skel_pop32_c09) and stand-in bodies '
        '(CI and no-licence fallback) (standin_pop64_c00); '
    )


def test_explicit_consistency_comes_from_the_config_file(tmp_path, monkeypatch):
    monkeypatch.setattr(labels, 'DATASET_CONFIGS', tmp_path)
    (tmp_path / 'with_zero.json').write_text(json.dumps({'population_consistency': 0}))
    (tmp_path / 'without.json').write_text(json.dumps({'name': 'without'}))
    assert labels.explicit_consistency('with_zero') == 0.0
    assert labels.explicit_consistency('without') is None and labels.explicit_consistency('missing') is None
