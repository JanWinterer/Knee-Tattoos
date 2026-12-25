"""The files the 3D viewer reads (experiments/viewer_predictions.py): every body held out in its fold, plain Kabsch,
holds only and prior plus holds per K, the ranking and the body choice.

Synthetic: stand-in bodies (ASSUMED amplitudes), oracle calibration and simulator holds: TRACKING-ONLY.
"""

import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.model import CorrectionModel
from calibrated_kabsch.core.correction.residual import ResidualPrior
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data import dataset
from calibrated_kabsch.experiments import viewer_predictions as pred
from calibrated_kabsch.learning.folds import load_fold_data
from calibrated_kabsch.learning.holds import prior_plus_holds


@pytest.mark.slow
def test_every_body_gets_held_out_predictions_of_every_method(tiny, tiny_predictions):
    out, index = tiny_predictions
    manifest = dataset.read_manifest(tiny)
    bodies = sorted(set(manifest.shards['body_id']))
    assert index['bodies'] == bodies and index['config_hash'] == manifest.config_hash
    for word in ('synthetic', 'ASSUMED', 'TRACKING-ONLY'):
        assert word in index['label']
    assert 'stand-in bodies (CI and no-licence fallback) (tiny)' in index['label']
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
            assert (f'knee_bend__{name}__flexion_sd_deg' in arrays) == (name != 'kabsch')
        assert (arrays['knee_bend__prior_A_1__varus_sd_deg'] > 0).all()
        failed = arrays['knee_bend__status'] != 'OK'
        assert np.array_equal(
            failed, np.isnan(arrays['knee_bend__rms_mm__FEMUR'] + arrays['knee_bend__kabsch__flexion_err_deg'])
        )
        assert not arrays['knee_bend__kabsch__flags'].any()
        # holds only with the reference hold alone is one constant correction: a point band, nearly every frame out
        assert arrays['knee_bend__holds_only_0__flags'].mean() > 0.5
        holds = record['holds']
        assert arrays['calibration__P0'].shape == (8, 3) and np.isfinite(arrays['calibration__P0']).all()
        shard = arrays['calibration_holds__frames']
        assert arrays['calibration_holds__markers'].shape == (len(shard), 8, 3)
        assert {f for h in holds for f in h['frames']} <= set(shard.tolist())
    # each body was tested in the fold that does not train on it: folds as folds.fold_split
    folds = {json.loads((out / f'{b}.json').read_text())['fold'] for b in bodies}
    assert folds == {0, 1, 2}


@pytest.mark.slow
def test_the_saved_prior_repeats_the_saved_predictions(tiny_predictions):
    """What another program can do with priors.npz, the holds and the tattoos: the corrected poses of prior_A_2."""
    out, _ = tiny_predictions
    record = json.loads((out / 'priors.json').read_text())
    priors = np.load(out / 'priors.npz')
    body = json.loads((out / 'standin_000.json').read_text())
    arrays = np.load(out / 'standin_000.npz')
    fold, basis = str(body['fold']), FlexionBasis(tuple(record['basis']['knots_deg']), record['basis']['degree'])
    entry = record['folds'][fold]['2']

    def part(name: str) -> dict:
        return dict(zip(SEGMENTS, priors[f'{fold}__2__{name}'], strict=True))

    band = None if entry['band'] is None else FlexionBand(tuple(tuple(i) for i in entry['band']))
    model = CorrectionModel(basis, part('mean'), part('cov'), part('noise'), 'saved', band)
    d = load_fold_data(record_folder(out), 3)
    holds = d.orders['standin_000'][:3]
    expected = {seg: arrays[f'knee_bend__prior_A_2__{seg}'] for seg in SEGMENTS}
    t = d.targets['standin_000']['knee_bend']
    corrected = prior_plus_holds(ResidualPrior({2: model}, 'saved'), holds, 'saved').correct(t.K, t.flexion_deg)
    for seg in SEGMENTS:
        np.testing.assert_allclose(corrected[seg], expected[seg], atol=1e-9)
    assert set(entry['noise_var']) == {'row_A', 'holds_only'} and len(entry['noise_var']['row_A']['varus_deg']) == 7


def record_folder(out) -> str:
    return json.loads((out / pred.INDEX_JSON).read_text())['dataset_folder']


@pytest.mark.slow
def test_ranking_and_body_choice(tiny_predictions):
    out, index = tiny_predictions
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
def test_rank_k_sets_the_ranking(tiny, tiny_predictions, tmp_path):
    out, _ = tiny_predictions
    with pytest.raises(ValueError, match='K = 5'):
        pred.write_predictions(tiny, tmp_path / 'x', ks=(0, 1, 2, 3), rank_holds=5)
    records = {}
    for body in json.loads((out / pred.INDEX_JSON).read_text())['bodies']:
        records[body] = (dict(np.load(out / f'{body}.npz')), json.loads((out / f'{body}.json').read_text()))
    at_1 = pred.body_ranking(records, 1)
    assert at_1['improvement_deg'].is_monotonic_decreasing and list(at_1['rank']) == list(range(1, 7))


@pytest.mark.slow
def test_the_hip_adds_methods_and_a_motion_and_changes_nothing_else(
    tiny, tiny_hip, tiny_predictions, tiny_ks, tmp_path
):
    before, _ = tiny_predictions
    index = pred.write_predictions(tiny, tmp_path, ks=tiny_ks, hip_folder=tiny_hip)
    assert index['hip']['dataset'] == 'tiny_hip' and index['hip']['config_hash'] != index['config_hash']
    assert (tmp_path / pred.RANKING_CSV).read_bytes() == (before / pred.RANKING_CSV).read_bytes()
    names = {f'{m}_{k}' for k in tiny_ks for m in pred.WITH_HIP}
    for body in index['bodies']:
        old, new = np.load(before / f'{body}.npz'), np.load(tmp_path / f'{body}.npz')
        for key in old.files:
            np.testing.assert_array_equal(old[key], new[key], err_msg=key)
        record, was = (json.loads((folder / f'{body}.json').read_text()) for folder in (tmp_path, before))
        assert record['motions'] == was['motions'] and record['extra_motions'] == ['knee_hip']
        assert set(record['methods']) == {*was['methods'], *names}
        assert [h['motion'] for h in record['hip_holds'][:3]] == ['calibration_holds', 'calibration_holds', 'hip_holds']
        error = {n: np.nanmean(np.abs(new[f'knee_hip__{n}__flexion_err_deg'])) for n in ('kabsch', *names)}
        assert all(np.isfinite(v) for v in error.values())
    old, new = (json.loads((folder / 'priors.json').read_text())['folds']['0'] for folder in (before, tmp_path))
    assert {k: new[k] for k in old} == old and set(new) == {*old, *(f'hip_{k}' for k in tiny_ks)}
    assert np.load(tmp_path / 'priors.npz')['0__hip_1__mean'].shape == (2, 84)
