"""The learning slice (learning/preview.py): hold order, train split, and an end-to-end run on a tiny dataset.

Synthetic: three stand-in bodies (ASSUMED amplitudes), oracle calibration and simulator holds: TRACKING-ONLY.
"""

import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch import cli, paths
from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.data import dataset
from calibrated_kabsch.learning.preview import HoldObservation, hold_order, run_preview, train_body_ids
from calibrated_kabsch.paths import PREVIEW_JSON
from calibrated_kabsch.sim import generate as gen
from calibrated_kabsch.sim.dataset_config import config_from_dict

TINY = {
    'name': 'tiny_preview',
    'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 3,
    'motions': ['knee_bend'],
    'mixes': [['linear_rigid']],
    'n_tattoos_per_segment': 4,
    'split': {'test_fraction': 0.34, 'seed': 0},
}


def hold(index: int, true_flexion: float) -> HoldObservation:
    """A hold whose first-pass flexion is 2 deg off its true flexion (the order goes by the true one)."""
    return HoldObservation(index, [index], true_flexion + 2.0, true_flexion, {})


def test_hold_order_is_the_reference_then_the_fixed_order():
    """User, 2026-12-18: the reference hold first (free for every method), then 90, 30, 60, 110, 15 deg."""
    six = [hold(i, f) for i, f in enumerate((0.0, 15.0, 30.0, 60.0, 90.0, 110.0))]
    assert [h.index for h in hold_order(six)] == [0, 4, 2, 3, 5, 1]
    four = [hold(i, f) for i, f in enumerate((0.0, 30.0, 60.0, 90.0))]
    assert [h.index for h in hold_order(four[::-1])] == [0, 3, 1, 2]  # input order does not matter
    assert [h.index for h in hold_order([hold(0, 0.0), hold(1, 88.0), hold(2, 45.0)])] == [0, 1]  # 45: no angle
    assert [h.index for h in hold_order([hold(0, 0.0)])] == [0]
    with pytest.raises(ValueError, match='reference hold'):
        hold_order([hold(1, 30.0)])
    with pytest.raises(ValueError, match='within'):
        hold_order([hold(0, 0.0), hold(1, 29.0), hold(2, 31.0)])


def test_train_bodies_come_from_the_split_tags():
    rows = pd.DataFrame(
        {
            'body_id': ['a', 'a', 'b', 'c'],
            'split_tags': ['body:train;family:x', 'body:train;family:x', 'body:test;family:x', 'body:train'],
        }
    )
    assert train_body_ids(rows) == ['a', 'c']


@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    """(dataset folder, test body id, preview output folder) after one run with K = 0, 1, 3, 5 extra holds."""
    root = tmp_path_factory.mktemp('preview')
    folder = gen.generate(config_from_dict(TINY), root / 'tiny', workers=1)
    rows = dataset.read_manifest(folder).shards
    test = sorted(set(rows['body_id']) - set(train_body_ids(rows)))
    assert len(test) == 1
    run_preview(folder, test, root / 'out', holds_k=(0, 1, 3, 5), git_commit='abc', git_dirty=False)
    return folder, test[0], root / 'out' / test[0]


def test_writes_every_table_with_its_labels(tiny):
    _, body, out = tiny
    meta = json.loads((out / PREVIEW_JSON).read_text())
    for word in ('synthetic', 'ASSUMED', 'TRACKING-ONLY'):
        assert word in meta['label']
    assert (
        meta['body_id'] == body
        and meta['git_commit'] == 'abc'
        and meta['git_dirty'] is False
        and meta['fit']['n_bodies'] == 2
    )
    # the stand-in holds shard has 4 holds (0, 30, 60, 90 deg): 3 extra holds, so K = 5 is capped at 3; the
    # reference hold comes first, then 90, 30, 60 deg
    assert meta['holds_k'] == [0, 1, 3] and meta['holds_k_asked'] == [0, 1, 3, 5] and meta['curve_holds'] == 3
    assert [h['index'] for h in meta['holds']] == [0, 3, 1, 2] and [h['rank'] for h in meta['holds']] == [0, 1, 2, 3]
    np.testing.assert_allclose([h['true_flexion_deg'] for h in meta['holds']], [0, 90, 30, 60], atol=0.5)
    for name in meta['files']:
        assert (out / name).exists()
    errors = pd.read_csv(out / 'errors.csv')
    assert (
        list(dict.fromkeys(errors['method']))
        == meta['methods']
        == [
            'kabsch',
            'prior_0',
            'holds_only_0',
            'prior_1',
            'holds_only_1',
            'prior_3',
            'holds_only_3',
        ]
    )
    assert set(errors['motion']) == {'knee_bend'}
    assert set(knee_angles.DOF) <= set(errors.columns)
    curves = set(pd.read_csv(out / 'curves.csv')['curve'])
    assert curves == {'prior_mean', 'prior_sd', 'prior_3_mean', 'prior_3_sd', 'holds_only_3_mean'}


def test_the_holds_pull_the_curve_to_the_hold_targets(tiny):
    """At its holds, the holds-only curve passes through the hold targets (flat prior, the reference hold and 3
    extra holds: 4 holds < 7 functions)."""
    _, _, out = tiny
    curves, holds = pd.read_csv(out / 'curves.csv'), pd.read_csv(out / 'holds.csv')
    for seg in ('FEMUR', 'TIBIA'):
        used = holds[(holds['segment'] == seg) & (holds['rank'] <= 3)]
        curve = curves[(curves['segment'] == seg) & (curves['curve'] == 'holds_only_3_mean')]
        for column in ('rx_rad', 'ty_m'):
            on_curve = np.interp(used['flexion_deg'], curve['flexion_deg'], curve[column])
            np.testing.assert_allclose(on_curve, used[column], atol=2e-4)  # 1 deg grid: interpolation error


def test_refuses_train_and_unknown_bodies(tiny, tmp_path):
    folder, _, _ = tiny
    train = train_body_ids(dataset.read_manifest(folder).shards)[0]
    with pytest.raises(ValueError, match='train body'):
        run_preview(folder, [train], tmp_path)
    with pytest.raises(ValueError, match='no body'):
        run_preview(folder, ['nobody'], tmp_path)


def test_cli_reports_the_capped_holds(tiny, tmp_path, capsys):
    folder, body, _ = tiny
    cli.main(['preview', '--dataset', str(folder), '--body', body, '--out', str(tmp_path), '--holds', '1', '5'])
    printed = capsys.readouterr().out
    assert 'TRACKING-ONLY' in printed and '3 extra holds, so K = [1, 3] (asked [1, 5])' in printed
    meta = json.loads((tmp_path / body / PREVIEW_JSON).read_text())
    assert meta['holds_k'] == [1, 3] and meta['curve_holds'] == 3
    with pytest.raises(SystemExit, match='preview: '):
        cli.main(['preview', '--dataset', str(folder), '--body', 'nobody', '--out', str(tmp_path)])


def test_cli_defaults_to_the_main_dataset(tiny, tmp_path, monkeypatch, capsys):
    """M8c, M13b: without --dataset the preview runs on paths.MAIN_DATASET (skel_pop32_strict_c00 outside this test)."""
    assert paths.MAIN_DATASET.name == 'skel_pop32_strict_c00'
    folder, body, _ = tiny
    monkeypatch.setattr(paths, 'MAIN_DATASET', folder)
    cli.main(['preview', '--body', body, '--out', str(tmp_path)])
    assert json.loads((tmp_path / body / PREVIEW_JSON).read_text())['dataset_folder'] == str(folder)


def test_out_of_band_frames_are_flagged_and_summarised_both_ways(tiny):
    """MASTER_PLAN 4.7: a method's frames outside its band carry OUT_OF_FLEX_BAND (plain Kabsch none); the
    summary reports the errors with the flagged frames included and excluded."""
    _, _, out = tiny
    meta = json.loads((out / PREVIEW_JSON).read_text())
    # round_trip: the flags are re-checked against band edges exactly (holds_only_0's band is one point), and the
    # default float parser can be 1 ulp off, which flipped the reference frame's flag in CI
    errors = pd.read_csv(out / 'errors.csv', keep_default_na=False, na_values=[''], float_precision='round_trip')
    errors['flags'] = errors['flags'].fillna('')
    assert meta['bands']['kabsch'] is None
    reference, ninety = (meta['holds'][i]['flexion_deg'] for i in (0, 1))
    # the reference hold is in every fitted band: alone a point, with the 90 deg hold their range
    assert meta['bands']['holds_only_0']['intervals_deg'] == [[reference, reference]]
    assert meta['bands']['holds_only_1']['intervals_deg'] == [[reference, ninety]]
    prior_0 = FlexionBand.of(meta['fit']['flexion_range_deg']).union(FlexionBand.of([reference]))
    assert meta['bands']['prior_0'] == json.loads(json.dumps(prior_0.to_dict()))  # training range + reference
    for method, part in errors.groupby('method'):
        flagged = part['flags'] == 'OUT_OF_FLEX_BAND'
        assert set(part['flags']) <= {'', 'OUT_OF_FLEX_BAND'}
        if meta['bands'][method] is None:
            assert not flagged.any()
            continue
        x = part['first_pass_flexion_deg'].to_numpy()
        inside = np.zeros(len(x), bool)
        for low, high in meta['bands'][method]['intervals_deg']:
            inside |= (x >= low) & (x <= high)
        np.testing.assert_array_equal(flagged.to_numpy(), np.isfinite(x) & ~inside, err_msg=method)
    assert (errors.loc[errors['method'] == 'holds_only_0', 'flags'] == 'OUT_OF_FLEX_BAND').any()
    summary = pd.read_csv(out / 'summary.csv')
    assert (summary['n_frames'] == summary['n_in_band'] + summary['n_flagged']).all()
    for method in ('holds_only_0', 'holds_only_3'):  # holds_only_0's band is one point: no frame in it
        one = summary[(summary['method'] == method) & (summary['dof'] == 'flexion_deg')].iloc[0]
        part = errors[(errors['method'] == method) & np.isfinite(errors['flexion_deg'])]  # the flexion error
        in_band = np.abs(part.loc[part['flags'] == '', 'flexion_deg'])
        assert (one['n_flagged'], one['n_in_band']) == ((part['flags'] != '').sum(), len(in_band))
        if len(in_band):
            assert one['median_abs_in_band'] == pytest.approx(np.median(in_band))
        else:
            assert np.isnan(one['median_abs_in_band'])
