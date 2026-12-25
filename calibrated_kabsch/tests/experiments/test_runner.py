import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch import cli, paths
from calibrated_kabsch.experiments import config as cfg
from calibrated_kabsch.experiments import runner
from calibrated_kabsch.learning.folds import load_fold_data

TINY_TABLE = Path(__file__).parent / 'data' / 'tiny_table.csv'
METHODS = ['kabsch', 'holds_only', 'row_A', 'row_B', 'oracle_floor', 'oracle_angle']
# With CI=true (Linux LAPACK) the numbers are compared to 1e-9 relative, else exactly.
ON_CI = os.environ.get('CI', '').lower() == 'true'


def config_for(folder, **change):
    raw = {
        'name': 'e_tiny',
        'datasets': [str(folder)],
        'split': {'type': 'body_kfold', 'n_folds': 4},
        'ks': [0, 1, 2],
        'methods': METHODS,
    }
    return cfg.from_dict({**raw, **change})


@pytest.fixture(scope='module')
def tiny_run(tiny, tmp_path_factory):
    config = config_for(tiny)
    return config, runner.run(config, tmp_path_factory.mktemp('runs'), command='test')


@pytest.mark.slow
def test_the_runner_reproduces_the_recorded_table(tiny_run):
    """data/tiny_table.csv is this run's table.csv from the code before the evaluation loop was unified (v0.2-xmas)."""
    _, out = tiny_run
    want = pd.read_csv(TINY_TABLE, float_precision='round_trip')
    have = pd.read_csv(out / 'table.csv', float_precision='round_trip')[want.columns]
    if ON_CI:
        # The rest pose lies on the edge of the calibrated flexion range (about 1e-14 deg from it), so rounding decides
        # whether that frame counts as inside: these columns can move by one frame per body between platforms.
        edge = [c for c in want.columns if c.endswith('_in_band') or c == 'n_flagged']
        pd.testing.assert_frame_equal(have.drop(columns=edge), want.drop(columns=edge), rtol=1e-9, atol=1e-12)
        assert ((have['n_in_band'] - want['n_in_band']).abs() <= want['n_bodies']).all()
        assert (have['n_in_band'] + have['n_flagged'] == want['n_in_band'] + want['n_flagged']).all()
    else:
        pd.testing.assert_frame_equal(have, want, check_exact=True)


@pytest.mark.slow
def test_outputs_carry_the_config_hash_and_labels(tiny_run):
    config, out = tiny_run
    assert out.name == config.config_hash and out.parent.name == 'e_tiny'
    assert {p.name for p in out.iterdir()} == set(runner.FILES)
    table = pd.read_csv(out / 'table.csv')
    assert set(table['config_hash']) == {config.config_hash} and set(table['feature_set']) == {'knee_angle'}
    assert (table['n_bodies'] == 3).all()
    record = json.loads((out / 'run.json').read_text())
    assert record['config_hash'] == config.config_hash and record['config'] == config.to_dict()
    assert 'TRACKING-ONLY' in record['labels'] and any('CALIB_ORACLE' in x for x in record['labels'])
    assert record['bodies_short_of_k'] == []
    assert [f['name'] for f in record['folds']] == ['fold 0', 'fold 1', 'fold 2', 'fold 3'][: len(record['folds'])]
    assert set(record['folds'][0]['fits']) == {'holds_only', 'row_A', 'row_B'}  # holds only: its noise
    md = (out / 'table.md').read_text()
    assert config.config_hash in md and 'flexion REPORT, varus QUALIFY' in md and '| oracle_floor | 0 |' in md
    assert 'TRACKING-ONLY' in md and 'Bodies short of an asked K' in md
    # Summary.csv and its table.md sections; band 'all' is the pooled RMSE of table.csv
    assert 'RMSE per knee-angle band' in md and 'Change errors at matched flexion' in md
    assert 'Coverage of the bands' in md and '| predictive |' in md
    summ = pd.read_csv(out / 'summary.csv', float_precision='round_trip')
    assert set(summ['kind']) == {'band', 'change', 'coverage'}
    cov = summ[summ['kind'] == 'coverage']
    kinds = cov.groupby('method')['sd_kind'].agg(lambda x: tuple(sorted(set(x)))).to_dict()
    assert kinds == {'holds_only': ('predictive',), 'row_A': ('posterior', 'predictive'), 'row_B': ('posterior',)}
    table = pd.read_csv(out / 'table.csv', float_precision='round_trip')
    pooled = summ[(summ['kind'] == 'band') & (summ['band'] == 'all')]
    keys = ['dataset', 'train_dataset', 'family', 'method', 'holds', 'dof']
    both = table.merge(pooled, on=keys, suffixes=('', '_summary'))
    assert len(both) == len(table)
    np.testing.assert_allclose(both['rmse_abs_summary'], both['rmse_abs'], rtol=1e-12)


@pytest.mark.slow
def test_a_k_beyond_the_holds_lists_every_body(tiny, tmp_path):
    config = config_for(tiny, ks=[0, 9], methods=['kabsch', 'holds_only'])
    out = runner.run(config, tmp_path)
    record = json.loads((out / 'run.json').read_text())
    assert len(record['bodies_short_of_k']) == 6
    assert all(s['ks_missing'] == [9] for s in record['bodies_short_of_k'])
    table = pd.read_csv(out / 'table.csv')
    assert set(table.loc[table['method'] == 'holds_only', 'holds']) == {0}
    assert 'no K [9]' in (out / 'table.md').read_text()


@pytest.fixture(scope='module')
def tiny_twin(tmp_path_factory, tiny_config):
    """The tiny dataset's config under another name: the same bodies and mixes."""
    from calibrated_kabsch.sim import generate
    from calibrated_kabsch.sim.dataset_config import config_from_dict

    twin = {**tiny_config, 'name': 'tiny_twin'}
    return generate.generate(config_from_dict(twin), tmp_path_factory.mktemp('twin') / 'tiny_twin', workers=1)


@pytest.mark.slow
def test_leave_family_out_cross_body_model_and_amplitude_shift_run(tiny, tiny_twin, tmp_path):
    methods = ['kabsch', 'holds_only', 'row_A']
    lfo = runner.run(config_for(tiny, split={'type': 'leave_family_out'}, ks=[0, 1], methods=methods), tmp_path)
    folds = json.loads((lfo / 'run.json').read_text())['folds']
    assert [f['name'] for f in folds] == ['family hip_driven left out', 'family linear_rigid left out']
    both = [str(tiny), str(tiny_twin)]
    cross = runner.run(
        config_for(tiny, datasets=both, split={'type': 'cross_body_model'}, ks=[0, 1], methods=methods), tmp_path
    )
    table = pd.read_csv(cross / 'table.csv')
    assert set(table['dataset']) == {'tiny_twin'} and set(table['train_dataset']) == {'tiny'}
    assert (table['n_bodies'] == 3).all()
    shift = runner.run(
        config_for(tiny, datasets=both, split={'type': 'amplitude_shift'}, ks=[0, 1], methods=methods), tmp_path
    )
    record = json.loads((shift / 'run.json').read_text())
    kfold = runner.assignments(config_for(tiny), {str(tiny): load_fold_data(tiny).rows})
    assert [f['test_bodies'] for f in record['folds']] == [a.test_bodies for a in kfold]
    assert {(f['train_dataset'], f['test_dataset']) for f in record['folds']} == {('tiny', 'tiny_twin')}


def test_dry_run_names_a_missing_dataset_and_its_generate_command(tmp_path, monkeypatch):
    configs = tmp_path / 'configs' / 'datasets'
    configs.mkdir(parents=True)
    (configs / 'base.json').write_text(json.dumps({'hold_flexions_deg': [0, 15, 30, 60, 90, 110]}))
    future = {'name': 'future', 'label': 'synthetic', 'extends': 'base'}  # the holds are in the config it extends
    (configs / 'future.json').write_text(json.dumps(future))
    monkeypatch.setattr(runner, 'DATASET_CONFIGS', configs)
    monkeypatch.setattr(paths, 'DATASETS', tmp_path / 'datasets')
    check = runner.dry_run(config_for('future', ks=[0, 5]))
    assert check['ok'] and check['folds'] == []
    assert (
        check['datasets'][0]['generate'] == 'python -m calibrated_kabsch generate --config configs/datasets/future.json'
    )
    assert check['datasets'][0]['nominal_extra_holds'] == 5
    too_many = runner.dry_run(config_for('future', ks=[0, 6]))
    assert not too_many['ok'] and 'K up to 6' in too_many['problems'][0]
    nothing = runner.dry_run(config_for('nowhere'))
    assert not nothing['ok'] and 'no dataset and no config' in nothing['problems'][0]


@pytest.mark.slow
def test_dry_run_lists_the_folds_of_a_present_dataset(tiny, tmp_path, capsys):
    path = tmp_path / 'e_tiny.json'
    path.write_text(json.dumps(config_for(tiny).to_dict()))
    cli.main(['experiment', 'dry-run', str(path)])
    printed = capsys.readouterr().out
    assert 'fold 2: train' in printed and printed.strip().endswith('dry run ok')


def test_nominal_extra_holds_counts_the_angles_of_the_hold_order():
    assert runner.nominal_extra_holds([0, 15, 30, 60, 90, 110]) == 5
    assert runner.nominal_extra_holds([0, 90]) == 1
    assert runner.nominal_extra_holds(None) == 0
    assert np.isclose(runner.nominal_extra_holds([0, 91.5]), 1)
