"""The learning slice (learning/preview.py): hold order, train split, and an end-to-end run on a tiny dataset.

Synthetic: three stand-in bodies (ASSUMED amplitudes), oracle calibration and simulator holds: TRACKING-ONLY.
"""

import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch import cli, paths
from calibrated_kabsch.core import knee_angles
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


def hold(index: int, flexion: float) -> HoldObservation:
    return HoldObservation(index, [index], flexion, {})


def test_hold_order_starts_in_the_middle_and_ends_with_the_reference():
    holds = [hold(0, 0.0), hold(1, 30.0), hold(2, 60.0), hold(3, 90.0)]
    assert [h.index for h in hold_order(holds)] == [2, 1, 3, 0]  # median 60: 60, then 30 and 90 (tie: lower)
    assert [h.index for h in hold_order([hold(0, 0.0), hold(1, 45.0)])] == [1, 0]
    assert hold_order([hold(0, 0.0)]) == [hold(0, 0.0)]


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
    """(dataset folder, test body id, preview output folder) after one run with K = 1, 3, 5."""
    root = tmp_path_factory.mktemp('preview')
    folder = gen.generate(config_from_dict(TINY), root / 'tiny', workers=1)
    rows = dataset.read_manifest(folder).shards
    test = sorted(set(rows['body_id']) - set(train_body_ids(rows)))
    assert len(test) == 1
    run_preview(folder, test, root / 'out', holds_k=(1, 3, 5), git_commit='abc', git_dirty=False)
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
    # the stand-in holds shard has 4 holds: K = 5 is capped at 4, and the reference hold comes last
    assert meta['holds_k'] == [1, 3, 4] and meta['holds_k_asked'] == [1, 3, 5] and meta['curve_holds'] == 3
    assert [h['index'] for h in meta['holds']][-1] == 0
    for name in meta['files']:
        assert (out / name).exists()
    errors = pd.read_csv(out / 'errors.csv')
    assert (
        list(dict.fromkeys(errors['method']))
        == meta['methods']
        == [
            'kabsch',
            'prior',
            'prior_1',
            'holds_only_1',
            'prior_3',
            'holds_only_3',
            'prior_4',
            'holds_only_4',
        ]
    )
    assert set(errors['motion']) == {'knee_bend'}
    assert set(knee_angles.DOF) <= set(errors.columns)
    curves = set(pd.read_csv(out / 'curves.csv')['curve'])
    assert curves == {'prior_mean', 'prior_sd', 'prior_3_mean', 'prior_3_sd', 'holds_only_3_mean'}


def test_the_holds_pull_the_curve_to_the_hold_targets(tiny):
    """At its holds, the holds-only curve passes through the hold targets (flat prior, 3 holds < 7 functions)."""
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
    assert 'TRACKING-ONLY' in printed and 'K = [1, 4] (asked [1, 5])' in printed
    meta = json.loads((tmp_path / body / PREVIEW_JSON).read_text())
    assert meta['holds_k'] == [1, 4] and meta['curve_holds'] == 3  # the curves' K is fitted though not asked
    with pytest.raises(SystemExit, match='preview: '):
        cli.main(['preview', '--dataset', str(folder), '--body', 'nobody', '--out', str(tmp_path)])


def test_cli_defaults_to_the_main_dataset(tiny, tmp_path, monkeypatch, capsys):
    """M8c: without --dataset the preview runs on paths.MAIN_DATASET (skel_pop32 outside this test)."""
    assert paths.MAIN_DATASET.name == 'skel_pop32'
    folder, body, _ = tiny
    monkeypatch.setattr(paths, 'MAIN_DATASET', folder)
    cli.main(['preview', '--body', body, '--out', str(tmp_path)])
    assert json.loads((tmp_path / body / PREVIEW_JSON).read_text())['dataset_folder'] == str(folder)


def test_out_of_band_frames_are_flagged_and_summarised_both_ways(tiny):
    """MASTER_PLAN 4.7: a method's frames outside its band carry OUT_OF_FLEX_BAND (plain Kabsch none); the
    summary reports the errors with the flagged frames included and excluded."""
    _, _, out = tiny
    meta = json.loads((out / PREVIEW_JSON).read_text())
    errors = pd.read_csv(out / 'errors.csv', keep_default_na=False, na_values=[''])
    errors['flags'] = errors['flags'].fillna('')
    assert meta['bands']['kabsch'] is None
    holds_flexion = [h['flexion_deg'] for h in meta['holds']]
    assert meta['bands']['holds_only_1']['intervals_deg'] == [[holds_flexion[0], holds_flexion[0]]]
    assert meta['bands']['prior']['intervals_deg'] == [meta['fit']['flexion_range_deg']]
    for method, part in errors.groupby('method'):
        flagged = part['flags'] == 'OUT_OF_FLEX_BAND'
        assert set(part['flags']) <= {'', 'OUT_OF_FLEX_BAND'}
        if meta['bands'][method] is None:
            assert not flagged.any()
            continue
        (low, high), *rest = meta['bands'][method]['intervals_deg']
        assert not rest
        x = part['first_pass_flexion_deg'].to_numpy()
        np.testing.assert_array_equal(flagged.to_numpy(), np.isfinite(x) & ((x < low) | (x > high)), err_msg=method)
    assert (errors.loc[errors['method'] == 'holds_only_1', 'flags'] == 'OUT_OF_FLEX_BAND').any()
    summary = pd.read_csv(out / 'summary.csv')
    assert (summary['n_frames'] == summary['n_in_band'] + summary['n_flagged']).all()
    for method in ('holds_only_1', 'holds_only_3'):  # holds_only_1's band is one point: no frame in it
        one = summary[(summary['method'] == method) & (summary['dof'] == 'flexion_deg')].iloc[0]
        part = errors[(errors['method'] == method) & np.isfinite(errors['flexion_deg'])]  # the flexion error
        in_band = np.abs(part.loc[part['flags'] == '', 'flexion_deg'])
        assert (one['n_flagged'], one['n_in_band']) == ((part['flags'] != '').sum(), len(in_band))
        if len(in_band):
            assert one['median_abs_in_band'] == pytest.approx(np.median(in_band))
        else:
            assert np.isnan(one['median_abs_in_band'])
