import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch.experiments import __main__ as cli
from calibrated_kabsch.experiments import config as cfg
from calibrated_kabsch.experiments import runner
from calibrated_kabsch.learning import consistency as con

M8C_NAME = {
    ('kabsch', ''): 'kabsch',
    ('holds_only', ''): 'holds_only',
    ('prior_holds', 'A'): 'row_A',
    ('prior_holds', 'B'): 'row_B',
    ('oracle_floor', ''): 'oracle_floor',
}
KEYS = ['dataset', 'family', 'method', 'holds', 'dof']
STATS = [
    'median_abs',
    'p95_abs',
    'rmse_abs',
    'n_frames',
    'median_abs_in_band',
    'p95_abs_in_band',
    'rmse_abs_in_band',
    'n_in_band',
    'n_flagged',
]


def m8c_rows(table: pd.DataFrame) -> pd.DataFrame:
    """The M8c table's rows of the five registry methods, renamed to the registry names."""
    row = table['row'].fillna('')
    name = [M8C_NAME.get(key) for key in zip(table['method'], row, strict=True)]
    out = table.assign(method=name).dropna(subset=['method'])
    return out[[*KEYS, *STATS]].sort_values(KEYS).reset_index(drop=True)


def runner_rows(table: pd.DataFrame) -> pd.DataFrame:
    return table[[*KEYS, *STATS]].sort_values(KEYS).reset_index(drop=True)


def config_for(folder, **change):
    raw = {
        'name': 'e_tiny',
        'datasets': [str(folder)],
        'split': {'type': 'body_kfold', 'n_folds': 4},
        'ks': [0, 1, 2],
        'methods': ['kabsch', 'holds_only', 'row_A', 'row_B', 'oracle_floor'],
    }
    return cfg.from_dict({**raw, **change})


@pytest.fixture(scope='module')
def tiny_run(tiny_exp, tmp_path_factory):
    config = config_for(tiny_exp)
    return config, runner.run(config, tmp_path_factory.mktemp('runs'), command='test')


@pytest.mark.slow
def test_the_runner_gives_the_m8c_table_exactly(tiny_exp, tiny_run):
    """Same dataset, folds and K: every statistic of every shared row equals consistency.dataset_errors' table."""
    _, out = tiny_run
    errors, _ = con.dataset_errors(tiny_exp, (0, 1, 2))
    want = m8c_rows(con.table_rows(errors))
    have = runner_rows(pd.read_csv(out / 'table.csv', float_precision='round_trip'))
    assert len(have) == len(want) == 2 * 2 * (1 + 3 + 3 + 3 + 1)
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
    assert set(record['folds'][0]['fits']) == {'holds_only', 'row_A', 'row_B'}  # holds only: its noise (M13b)
    md = (out / 'table.md').read_text()
    assert config.config_hash in md and 'flexion REPORT, varus QUALIFY' in md and '| oracle_floor | 0 |' in md
    assert 'TRACKING-ONLY' in md and 'Bodies short of an asked K' in md
    # M13: summary.csv and its table.md sections; band 'all' is the pooled RMSE of table.csv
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
def test_a_k_beyond_the_holds_lists_every_body(tiny_exp, tmp_path):
    config = config_for(tiny_exp, ks=[0, 9], methods=['kabsch', 'holds_only'])
    out = runner.run(config, tmp_path)
    record = json.loads((out / 'run.json').read_text())
    assert len(record['bodies_short_of_k']) == 6
    assert all(s['ks_missing'] == [9] for s in record['bodies_short_of_k'])
    table = pd.read_csv(out / 'table.csv')
    assert set(table.loc[table['method'] == 'holds_only', 'holds']) == {0}
    assert 'no K [9]' in (out / 'table.md').read_text()


@pytest.fixture(scope='module')
def tiny_twin(tmp_path_factory, tiny_exp_config):
    """The tiny dataset's config under another name: the same bodies and mixes."""
    from calibrated_kabsch.sim import generate
    from calibrated_kabsch.sim.dataset_config import config_from_dict

    twin = {**tiny_exp_config, 'name': 'tiny_twin'}
    return generate.generate(config_from_dict(twin), tmp_path_factory.mktemp('twin') / 'tiny_twin', workers=1)


@pytest.mark.slow
def test_leave_family_out_cross_body_model_and_amplitude_shift_run(tiny_exp, tiny_twin, tmp_path):
    methods = ['kabsch', 'holds_only', 'row_A']
    lfo = runner.run(config_for(tiny_exp, split={'type': 'leave_family_out'}, ks=[0, 1], methods=methods), tmp_path)
    folds = json.loads((lfo / 'run.json').read_text())['folds']
    assert [f['name'] for f in folds] == ['family hip_driven left out', 'family linear_rigid left out']
    both = [str(tiny_exp), str(tiny_twin)]
    cross = runner.run(
        config_for(tiny_exp, datasets=both, split={'type': 'cross_body_model'}, ks=[0, 1], methods=methods), tmp_path
    )
    table = pd.read_csv(cross / 'table.csv')
    assert set(table['dataset']) == {'tiny_twin'} and set(table['train_dataset']) == {'tiny_exp'}
    assert (table['n_bodies'] == 3).all()
    shift = runner.run(
        config_for(tiny_exp, datasets=both, split={'type': 'amplitude_shift'}, ks=[0, 1], methods=methods), tmp_path
    )
    record = json.loads((shift / 'run.json').read_text())
    kfold = runner.assignments(config_for(tiny_exp), {str(tiny_exp): con.load_fold_data(tiny_exp).rows})
    assert [f['test_bodies'] for f in record['folds']] == [a.test_bodies for a in kfold]
    assert {(f['train_dataset'], f['test_dataset']) for f in record['folds']} == {('tiny_exp', 'tiny_twin')}


def test_dry_run_names_a_missing_dataset_and_its_generate_command(tmp_path, monkeypatch):
    configs = tmp_path / 'configs' / 'datasets'
    configs.mkdir(parents=True)
    (configs / 'future.json').write_text(json.dumps({'hold_flexions_deg': [0, 15, 30, 60, 90, 110]}))
    monkeypatch.setattr(runner, 'DATASET_CONFIGS', configs)
    monkeypatch.setattr(runner, 'DATASETS', tmp_path / 'datasets')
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
def test_dry_run_lists_the_folds_of_a_present_dataset(tiny_exp, tmp_path, capsys):
    path = tmp_path / 'e_tiny.json'
    path.write_text(json.dumps(config_for(tiny_exp).to_dict()))
    assert cli.main(['dry-run', str(path)]) == 0
    printed = capsys.readouterr().out
    assert 'fold 2: train' in printed and printed.strip().endswith('dry run ok')


def test_nominal_extra_holds_counts_the_angles_of_the_hold_order():
    assert runner.nominal_extra_holds([0, 15, 30, 60, 90, 110]) == 5
    assert runner.nominal_extra_holds([0, 90]) == 1
    assert runner.nominal_extra_holds(None) == 0
    assert np.isclose(runner.nominal_extra_holds([0, 91.5]), 1)
