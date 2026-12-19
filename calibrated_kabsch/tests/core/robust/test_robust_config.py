"""RobustConfig: defaults, validation (test 9), presets and JSON (test 8c)."""

import dataclasses
import json

import pytest

from calibrated_kabsch.core.robust import RobustConfig
from calibrated_kabsch.core.robust.presets import PRESETS, get_preset


def test_default_is_plain_kabsch():
    config = RobustConfig()
    assert config.is_plain_kabsch and not config.runs_loop and config.parts_on == ()


def test_parts_are_independent():
    """Turning one part on or off never changes the other parts' settings."""
    base = RobustConfig()
    for change in ({'use_distance_pregate': True}, {'use_residual_gate': True}, {'weight_function': 'tukey'}):
        changed = dataclasses.replace(base, **change)
        for field in dataclasses.fields(RobustConfig):
            if field.name not in change:
                assert getattr(changed, field.name) == getattr(base, field.name), field.name
        assert not changed.is_plain_kabsch


def test_runs_loop_only_with_residual_gate_or_weights():
    assert not RobustConfig(use_distance_pregate=True).runs_loop
    assert RobustConfig(use_residual_gate=True).runs_loop
    assert RobustConfig(weight_function='huber').runs_loop
    assert RobustConfig(True, 3.0, True, 3.0, 'tukey').parts_on == ('distance_pregate', 'residual_gate', 'tukey')


# --- test 9: validation --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    'settings, message',
    [
        ({'weight_function': 'cauchy'}, 'weight_function must be one of'),
        ({'pregate_factor': -1.0}, 'pregate_factor must be a number above 0'),
        ({'residual_gate_factor': 0.0}, 'residual_gate_factor must be a number above 0'),
        ({'scale_floor_mm': -0.1}, 'scale_floor_mm must be a number above 0'),
        ({'tuning_constant': -2.0}, 'tuning_constant must be a number above 0'),
        ({'max_iterations': 0}, 'max_iterations must be a whole number of at least 1'),
        ({'max_iterations': 2.5}, 'max_iterations must be a whole number'),
        ({'convergence_rotation_deg': -1.0}, 'convergence_rotation_deg must be a number of 0 or more'),
        ({'convergence_translation_mm': -1.0}, 'convergence_translation_mm must be a number of 0 or more'),
        ({'use_residual_gate': 'yes'}, 'use_residual_gate must be true or false'),
        ({'use_distance_pregate': 1}, 'use_distance_pregate must be true or false'),
    ],
)
def test_invalid_settings_raise_clear_errors(settings, message):
    with pytest.raises(ValueError, match=message):
        RobustConfig(**settings)


def test_unknown_key_in_dict():
    with pytest.raises(ValueError, match='Unknown robust fit settings'):
        RobustConfig.from_dict({'use_pregate': True})


# --- test 8c: presets and JSON -------------------------------------------------------------------------------


def test_preset_names():
    assert list(PRESETS) == [
        'off',
        'pregate_only',
        'residual_gate_only',
        'huber_only',
        'tukey_only',
        'gates_only',
        'full_huber',
        'full_tukey',
    ]
    assert get_preset('off') == RobustConfig()
    assert get_preset('full_tukey').parts_on == ('distance_pregate', 'residual_gate', 'tukey')
    with pytest.raises(ValueError, match='Unknown robust preset'):
        get_preset('everything')


@pytest.mark.parametrize('name', sorted(PRESETS))
def test_preset_round_trips_through_json(name, tmp_path):
    path = PRESETS[name].to_json(tmp_path / f'{name}.json')
    assert RobustConfig.from_json(path) == PRESETS[name]


def test_json_with_subset_and_comments(tmp_path):
    path = tmp_path / 'robust.json'
    path.write_text(json.dumps({'_comment': 'test', 'use_residual_gate': True, 'tuning_constant': None}))
    assert RobustConfig.from_json(path) == RobustConfig(use_residual_gate=True)
