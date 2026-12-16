"""Robust viewer (knee_viz/viewers/robust.py) on the golden robust inputs: presets, corrupted pairs and counts
come from the run and trial folders. Synthetic stand-in, ASSUMED STA amplitudes, TRACKING-ONLY."""

import base64

import golden_inputs as gi
import golden_payloads as gp
import numpy as np
import pytest

from calibrated_kabsch.evaluation import diagnostics
from knee_viz.viewers.robust import write_viewer


@pytest.fixture(scope='module')
def built(robust_inputs):
    return gp.robust_payload(robust_inputs), robust_inputs


def test_presets_are_read_from_run_json(built):
    payload, inputs = built
    assert [p['key'] for p in payload['presets']] == list(gi.ROBUST_PRESETS)
    for entry, config in zip(payload['presets'], inputs.presets.values(), strict=True):
        assert entry['parts'] == list(config.parts_on)
        assert entry['settings'] == config.to_dict()


def test_corrupted_pairs_come_from_the_trial_folder(built):
    payload, inputs = built
    for scenario_payload, scenario in zip(payload['scenarios'], inputs.scenarios, strict=True):
        n, k = len(scenario.trial.frames), len(scenario.trial.segment_map)
        mask = np.frombuffer(base64.b64decode(scenario_payload['corrupted']), dtype=np.uint8).reshape(n, k)
        assert int(mask.sum()) == len(scenario.corrupted)
        for run in scenario_payload['runs'].values():
            assert (run['detection'] is None) == (not scenario.corrupted)


def test_detection_counts_add_up(built):
    """Every seen corrupted pair is dropped, down-weighted or kept at full weight; the plain fit drops nothing."""
    payload, _ = built
    for name, run in payload['scenarios'][-1]['runs'].items():
        detection = run['detection']
        assert detection['corrupted'] > 0, name
        assert detection['dropped'] + detection['down_weighted'] + detection['full_weight'] == detection['corrupted']
    plain = payload['scenarios'][-1]['runs']['off']['detection']
    assert plain['dropped'] == 0 and plain['false_drops'] == 0 and plain['full_weight'] == plain['corrupted']


def test_reason_codes_are_the_page_legend(built):
    payload, _ = built
    assert payload['reasons'] == diagnostics.REASONS
    assert payload['down_weighted_below'] == diagnostics.DOWN_WEIGHTED_BELOW


def test_page_is_written_and_works_offline(built, tmp_path):
    payload, _ = built
    text = write_viewer(payload, tmp_path / 'robust.html').read_text()
    assert 'window.RV_DATA={' in text and '<script src=' not in text and 'href="http' not in text
