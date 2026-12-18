"""Predictions files of the learning viewer (learning/predictions.py, M8c step 7): every body held out in its fold,
plain Kabsch, holds only and row A prior plus holds per K, the ranking and the body choice.

Synthetic: stand-in bodies (ASSUMED amplitudes), oracle calibration and simulator holds: TRACKING-ONLY.
"""

import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch.data import dataset
from calibrated_kabsch.learning import predictions as pred
from calibrated_kabsch.sim import generate as gen
from calibrated_kabsch.sim.dataset_config import config_from_dict

TINY = {
    'name': 'tiny_learning',
    'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 6,
    'motions': ['knee_bend'],
    'mixes': [['linear_rigid'], ['hip_driven']],
    'n_tattoos_per_segment': 4,
    'population_consistency': 0.5,
}


@pytest.fixture(scope='module')
def written(tmp_path_factory):
    root = tmp_path_factory.mktemp('predictions')
    folder = gen.generate(config_from_dict(TINY), root / 'tiny', workers=1)
    return folder, root / 'out', pred.write_predictions(folder, root / 'out', ks=(0, 1, 2, 3))


@pytest.mark.slow
def test_every_body_gets_held_out_predictions_of_every_method(written):
    folder, out, index = written
    manifest = dataset.read_manifest(folder)
    bodies = sorted(set(manifest.shards['body_id']))
    assert index['bodies'] == bodies and index['config_hash'] == manifest.config_hash
    for word in ('synthetic', 'ASSUMED', 'TRACKING-ONLY'):
        assert word in index['label']
    assert 'stand-in bodies (CI and no-licence fallback) (tiny_learning)' in index['label']
    assert 'SKEL and stand-in' not in index['label']
    names = ['kabsch', *(f'{m}_{k}' for k in range(4) for m in ('holds_only', 'prior_A'))]
    for body in bodies:
        record = json.loads((out / f'{body}.json').read_text())
        arrays = np.load(out / f'{body}.npz')
        assert record['config_hash'] == manifest.config_hash and record['motions'] == ['knee_bend']
        assert sorted(record['methods']) == sorted(names) and sorted(map(int, record['tau_per_k'])) == [0, 1, 2, 3]
        assert record['holds'][0]['rank'] == 0 and record['holds'][0]['nominal_deg'] == 0.0
        assert [h['nominal_deg'] for h in record['holds'][1:4]] == [90.0, 30.0, 60.0]
        assert record['methods']['prior_A_2']['holds_used'] == [0, 1, 2] and record['methods']['kabsch']['band'] is None
        P = len(arrays['knee_bend__frames'])
        assert arrays['knee_bend__markers'].shape == (P, 8, 3) and len(record['marker_segments']) == 8
        for name in names:
            for seg in ('FEMUR', 'TIBIA'):
                assert arrays[f'knee_bend__{name}__{seg}'].shape == (P, 4, 4)
            assert arrays[f'knee_bend__{name}__flags'].dtype == bool
            assert np.isfinite(arrays[f'knee_bend__{name}__flexion_err_deg']).mean() > 0.9
        assert not arrays['knee_bend__kabsch__flags'].any()
        # holds only with the reference hold alone is one constant correction: a point band, nearly every frame out
        assert arrays['knee_bend__holds_only_0__flags'].mean() > 0.5
    # each body was tested in the fold that does not train on it: folds as consistency.fold_split
    folds = {json.loads((out / f'{b}.json').read_text())['fold'] for b in bodies}
    assert folds == {0, 1, 2}


@pytest.mark.slow
def test_ranking_and_body_choice(written):
    _, out, index = written
    ranking = pd.read_csv(out / pred.RANKING_CSV)
    assert list(ranking['rank']) == list(range(1, len(ranking) + 1))
    assert (np.diff(ranking['improvement_deg']) <= 0).all()
    np.testing.assert_allclose(
        ranking['improvement_deg'], ranking['holds_only_median_abs_deg'] - ranking['prior_A_median_abs_deg']
    )
    assert index['median']['rank'] == 3 and index['worst']['rank'] == 6 and index['rank_holds'] == 2
    assert index['worst']['body_id'] == ranking['body_id'].iloc[-1]


def test_chosen_bodies_median_is_the_lower_middle_rank():
    def table(n):
        return pd.DataFrame(
            {
                'body_id': [f'b{i}' for i in range(n)],
                'family': 'x',
                'holds_only_median_abs_deg': 1.0,
                'prior_A_median_abs_deg': 1.0,
                'improvement_deg': -np.arange(n, dtype=float),
                'rank': np.arange(1, n + 1),
            }
        )

    assert pred.chosen_bodies(table(4))['median']['rank'] == 2 and pred.chosen_bodies(table(5))['median']['rank'] == 3
    assert (
        pred.chosen_bodies(table(32))['median']['rank'] == 16 and pred.chosen_bodies(table(32))['worst']['rank'] == 32
    )


def test_the_ranking_k_is_required(tmp_path):
    with pytest.raises(ValueError, match='K = 2'):
        pred.write_predictions(tmp_path, tmp_path / 'out', ks=(0, 1))


@pytest.mark.slow
def test_rank_k_sets_the_ranking(written, tmp_path):
    folder, out, _ = written
    with pytest.raises(ValueError, match='K = 5'):
        pred.write_predictions(folder, tmp_path / 'x', ks=(0, 1, 2, 3), rank_holds=5)
    records = {}
    for body in json.loads((out / pred.INDEX_JSON).read_text())['bodies']:
        records[body] = (dict(np.load(out / f'{body}.npz')), json.loads((out / f'{body}.json').read_text()))
    at_1 = pred.body_ranking(records, 1)
    assert at_1['improvement_deg'].is_monotonic_decreasing and list(at_1['rank']) == list(range(1, 7))
