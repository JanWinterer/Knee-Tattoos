"""Population consistency results (learning/consistency.py): the 4-fold split stratified by mix, the
clear-margin verdicts, the sanity row, and an end-to-end run on a tiny dataset.

Synthetic: stand-in bodies (ASSUMED amplitudes), oracle calibration and simulator holds: TRACKING-ONLY.
"""

import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch import cli, paths
from calibrated_kabsch.data import dataset
from calibrated_kabsch.learning import consistency as con
from calibrated_kabsch.learning.prior_strength import ALL_DOFS, NOISE_GRID, TAU_GRID
from calibrated_kabsch.sim import generate as gen
from calibrated_kabsch.sim.dataset_config import config_from_dict

MIX_A, MIX_B = 'linear_rigid+press', 'hip_driven+press'


def manifest_rows(n_a: int, n_b: int) -> pd.DataFrame:
    ids = [f'b{i:02d}' for i in range(n_a + n_b)]
    return pd.DataFrame({'body_id': ids, 'family': [MIX_A] * n_a + [MIX_B] * n_b})


def test_fold_split_tests_every_body_once_per_mix():
    """User, 2026-12-18: 4 folds by body, stratified by mix; every body in exactly one test fold."""
    rows = manifest_rows(8, 16)
    fold = con.fold_split(rows)
    assert set(fold) == set(rows['body_id']) and set(fold.values()) == {0, 1, 2, 3}
    for mix, n in ((MIX_A, 2), (MIX_B, 4)):  # each fold holds a quarter of each mix
        ids = rows.loc[rows['family'] == mix, 'body_id']
        assert [sum(fold[b] == f for b in ids) for f in range(4)] == [n] * 4
    assert fold == con.fold_split(rows.iloc[::-1])  # row order does not matter
    assert con.fold_split(rows, seed=1) != fold
    assert sorted(con.fold_split(manifest_rows(3, 3)).values()) == [0, 0, 1, 1, 2, 2]  # fewer bodies than folds
    with pytest.raises(ValueError, match='at least 2'):
        con.fold_split(manifest_rows(1, 3))
    assert con.skin_family(MIX_A) == 'linear_rigid'
    assert con.dataset_consistency({'linear_rigid': {'population_consistency': 0.5}, 'press': {}}) == 0.5
    assert con.dataset_consistency({'linear_rigid': {}, 'press': {}}) == 0.0
    with pytest.raises(ValueError, match='different'):
        con.dataset_consistency({'a': {'population_consistency': 0.5}, 'b': {'population_consistency': 0.9}})


def frame(
    method: str, row: str, holds: int, body: str, errors: list[float], consistency: float = 0.0, family=con.MAIN_FAMILY
):
    n = len(errors)
    return pd.DataFrame(
        {
            'dataset': f'd{consistency}',
            'generator': 'standin',
            'consistency': consistency,
            'family': family,
            'body_id': body,
            'motion': 'exam',
            'method': method,
            'row': row,
            'holds': holds,
            'frame': np.arange(n),
            'flags': '',
            'first_pass_flexion_deg': np.zeros(n),
            'flexion_deg': errors,
            'varus_deg': errors,
        }
    )


def errors_for(prior_scale: dict[str, float], consistency: float = 0.0, family=con.MAIN_FAMILY) -> pd.DataFrame:
    """Holds only errors 1..20 on four bodies; prior row r is holds only times prior_scale[body] (row B equal
    to holds only)."""
    base = list(np.arange(1.0, 21.0))
    parts = []
    for body, scale in prior_scale.items():
        parts.append(frame('holds_only', '', 1, body, base, consistency, family))
        parts.append(frame('prior_holds', 'A', 1, body, [scale * e for e in base], consistency, family))
        parts.append(frame('prior_holds', 'B', 1, body, base, consistency, family))
    return pd.concat(parts, ignore_index=True)


def verdicts_of(errors: pd.DataFrame) -> pd.DataFrame:
    return con.verdict_rows(con.table_rows(errors), con.per_body_rows(errors))


def test_clear_margin_needs_all_three_conditions():
    v = verdicts_of(errors_for({'p': 0.5, 'q': 0.5, 'r': 0.5, 's': 0.5})).set_index(['row', 'dof'])
    a = v.loc[('A', 'flexion_deg')]
    assert a['ratio'] == pytest.approx(0.5) and a['wins'] == 4 and a['n_bodies'] == 4
    assert a['clear'] and v.loc[('A', 'varus_deg'), 'clear_both']
    b = v.loc[('B', 'flexion_deg')]  # equal to holds only: ratio 1, no wins
    assert b['ratio'] == 1.0 and b['wins'] == 0 and not b['median_ok'] and b['p95_ok'] and not b['clear']
    # (c): one body of four much worse keeps the pooled median and p95 low enough but leaves 3 wins of 4 (75 %)
    v = verdicts_of(errors_for({'p': 0.1, 'q': 0.1, 'r': 0.1, 's': 1.05})).set_index(['row', 'dof'])
    assert v.loc[('A', 'flexion_deg'), 'wins'] == 3 and v.loc[('A', 'flexion_deg'), 'wins_ok']
    v = verdicts_of(errors_for({'p': 0.1, 'q': 0.1, 's': 1.05, 't': 1.05})).set_index(['row', 'dof'])
    assert v.loc[('A', 'flexion_deg'), 'wins'] == 2 and not v.loc[('A', 'flexion_deg'), 'clear']
    # (b): a lower median but a larger p95 is not clear
    e = errors_for({'p': 0.5, 'q': 0.5, 'r': 0.5, 's': 0.5})
    e.loc[(e['row'] == 'A') & (e['frame'] >= 18), ['flexion_deg', 'varus_deg']] = 100.0  # 10 % of the frames
    v = verdicts_of(e).set_index(['row', 'dof'])
    assert v.loc[('A', 'flexion_deg'), 'median_ok'] and not v.loc[('A', 'flexion_deg'), 'p95_ok']


def test_clear_both_needs_flexion_and_varus():
    e = errors_for({'p': 0.5, 'q': 0.5, 'r': 0.5, 's': 0.5})
    e.loc[e['row'] == 'A', 'varus_deg'] *= 2.0  # prior A worse in varus
    v = verdicts_of(e).set_index(['row', 'dof'])
    assert v.loc[('A', 'flexion_deg'), 'clear'] and not v.loc[('A', 'flexion_deg'), 'clear_both']


def test_run_label_names_the_body_kinds_and_datasets_used():
    skel = [
        {'name': f'skel_pop32_{c}', 'generator': 'skel', 'consistency': int(c[1:]) / 10} for c in ('c00', 'c05', 'c09')
    ]
    standin = [{'name': 'standin_pop64_c00', 'generator': 'standin', 'consistency': 0.0}]
    only_skel = con.run_label(skel)
    assert only_skel.startswith('synthetic: SKEL bodies (skel_pop32_c00, skel_pop32_c05, skel_pop32_c09); ASSUMED')
    assert 'stand-in' not in only_skel and 'TRACKING-ONLY' in only_skel
    assert 'ASSUMED population consistency 0 (skel_pop32_c00), 0.5 (skel_pop32_c05), 0.9 (skel_pop32_c09)' in only_skel
    both = con.run_label(standin + skel)  # SKEL first, whatever the order of the datasets
    assert both.startswith(
        'synthetic: SKEL bodies (skel_pop32_c00, skel_pop32_c05, skel_pop32_c09) and stand-in bodies '
        '(CI and no-licence fallback) (standin_pop64_c00); '
    )


def test_first_clear_and_sanity():
    clear = errors_for({'p': 0.5, 'q': 0.5, 'r': 0.5, 's': 0.5}, consistency=0.9)
    none = errors_for({'p': 1.0, 'q': 1.0, 'r': 1.0, 's': 1.0}, consistency=0.0)
    v = verdicts_of(pd.concat([none, clear], ignore_index=True))
    assert con.first_clear(v) == {'standin': {'A': {'consistency': 0.9, 'holds': 1}, 'B': None, 'A-spline': None}}
    assert con.sanity(v, ['d0.0']) == {
        'ok': True,
        'family': con.MAIN_FAMILY,
        'datasets': ['d0.0'],
        'clear_wins_at_consistency_0': [],
        'secondary_clear_wins_at_consistency_0': [],
    }
    win = verdicts_of(errors_for({'p': 0.5, 'q': 0.5, 'r': 0.5, 's': 0.5}))
    bad = con.sanity(win, ['d0.0'])
    hit = {'dataset': 'd0.0', 'family': con.MAIN_FAMILY, 'row': 'A', 'holds': 1}
    assert not bad['ok'] and bad['clear_wins_at_consistency_0'] == [hit]
    # only datasets with an explicit consistency of 0 count; none: no sanity row
    assert con.sanity(win, ['other'])['ok'] and con.sanity(win, [])['ok'] is None
    # A-untuned (CSV only) does not decide
    untuned = verdicts_of(errors_for({'p': 0.5, 'q': 0.5, 'r': 0.5, 's': 0.5}).replace({'row': {'A': 'A-untuned'}}))
    assert con.sanity(untuned, ['d0.0'])['ok']
    # a clear win of another family at consistency 0 is listed but does not decide
    other = con.sanity(verdicts_of(errors_for({'p': 0.5, 'q': 0.5, 'r': 0.5, 's': 0.5}, family='hip_driven')), ['d0.0'])
    assert other['ok'] and other['secondary_clear_wins_at_consistency_0'][0]['family'] == 'hip_driven'
    assert con.first_clear(verdicts_of(errors_for({'p': 0.5}, family='hip_driven'))) == {}


TINY = {
    'name': 'tiny_consistency',
    'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 6,
    'motions': ['knee_bend'],
    'mixes': [['linear_rigid'], ['hip_driven']],
    'n_tattoos_per_segment': 4,
    'population_consistency': 0.5,
}


@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    """(dataset folder, output folder) after one run with K = 0, 1, 2 extra holds."""
    root = tmp_path_factory.mktemp('consistency')
    folder = gen.generate(config_from_dict(TINY), root / 'tiny', workers=1)
    out = con.run_consistency([folder], root / 'out', ks=(0, 1, 2), command='test', git_commit='abc', git_dirty=False)
    return folder, out


@pytest.mark.slow
def test_writes_every_file_with_labels_and_both_rows(tiny):
    folder, out = tiny
    for name in con.FILES:
        assert (out / name).exists()
    record = json.loads((out / paths.CONSISTENCY_JSON).read_text())
    for word in ('synthetic', 'ASSUMED', 'TRACKING-ONLY'):
        assert word in record['label'] and word in (out / 'table.md').read_text()
    (d,) = record['datasets']
    assert d['consistency'] == 0.5 and d['generator'] == 'standin' and record['git_commit'] == 'abc'
    assert f'stand-in bodies (CI and no-licence fallback) ({d["name"]})' in record['label']
    assert 'SKEL' not in record['label'] and f'Label: {record["label"]}.' in (out / 'table.md').read_text()
    rows = dataset.read_manifest(folder).shards
    # 3 bodies per mix and 4 folds: folds 0 to 2 test one body of each mix, every body once
    assert [f['fold'] for f in d['folds']] == [0, 1, 2]
    tested = [b for f in d['folds'] for b in f['test_bodies']]
    assert sorted(tested) == sorted(set(rows['body_id']))
    for f in d['folds']:
        assert (
            f['fits']['A-spline']['n_bodies'] == 4
            and f['fits']['A']['train_bodies'] == f['fits']['A-spline']['train_bodies']
        )
        assert not set(f['fits']['A']['train_bodies']) & set(f['test_bodies'])
        assert sorted(f['fits']['A']['per_k']) == ['0', '1', '2', '3']  # per K, the curve K 3 included (json keys)
        assert {fam: len(fit['train_bodies']) for fam, fit in f['fits']['B'].items()} == {
            'linear_rigid': 2,
            'hip_driven': 2,
        }
    assert record['families'] == ['linear_rigid', 'hip_driven'] and record['extra_hold_order_deg'][0] == 90.0
    table = pd.read_csv(out / 'table.csv').fillna({'row': ''})
    methods = set(zip(table['method'], table['row'], table['holds'], strict=True))
    assert methods == {
        ('kabsch', '', 0),
        ('oracle_floor', '', 0),
        *{('prior_holds', r, k) for r in con.ROWS for k in (0, 1, 2)},
        *{('holds_only', '', k) for k in (0, 1, 2)},
    }
    assert (table['n_frames'] == table['n_in_band'] + table['n_flagged']).all()
    verdicts = pd.read_csv(out / 'verdicts.csv')
    assert len(verdicts) == 2 * 4 * 3 * 2 and set(verdicts['n_bodies']) == {3}  # families x rows x K x DOF
    kabsch = pd.read_csv(out / 'kabsch_verdicts.csv')
    assert set(kabsch['family']) == {'all'} and set(kabsch['n_bodies']) == {6} and len(kabsch) == 4 * 3 * 2
    text = (out / 'table.md').read_text()
    assert '| A-untuned |' not in text and 'untuned (tau = 1),' not in text  # CSV only
    assert '| A-spline |' in text and 'Sanity' not in text  # no explicit consistency 0 for this dataset
    assert '## Main table: linear_rigid' in text and '## Secondary table: hip_driven' in text
    assert '## Prior strength: chosen tau' in text and 'against plain Kabsch, every family pooled' in text


@pytest.mark.slow
def test_tau_is_tuned_per_fold_and_recorded(tiny):
    _, out = tiny
    record = json.loads((out / paths.CONSISTENCY_JSON).read_text())
    taus = pd.read_csv(out / 'tau.csv').fillna({'family': '', 'dof': ''})
    ks = [0, 1, 2, 3]  # the run's K (0, 1, 2) and the preview's curve K (3), each its own tau in rows A and B
    # folds x (A-spline, row A per K and DOF, row B per family and K: untuned, one line)
    assert len(taus) == 3 * (1 + 6 * len(ks) + 2 * len(ks))
    assert taus.loc[taus['row'] == 'A-spline', 'holds'].isna().all()
    assert (taus.loc[taus['row'] != 'A', 'dof'] == '').all()
    a_lines = taus[taus['row'] == 'A']
    assert sorted(a_lines['holds'].unique()) == ks
    assert all(list(g['dof']) == list(ALL_DOFS) for _, g in a_lines.groupby(['fold', 'holds'], sort=False))
    for f in record['datasets'][0]['folds']:
        a_rec = f['tuning']['A']
        assert a_rec['tuned'] and sorted(map(int, a_rec['per_k'])) == ks
        for k, a in [('all', f['tuning']['A-spline']), *a_rec['per_k'].items()]:  # 4 train bodies: 2 inner folds
            assert a['tuned'] and a['inner_folds'] == 2 and a['n_bodies'] == 4 and len(a['grid']) == len(TAU_GRID)
            assert a['objective_untuned'] > 0 and a['holds_k'] == ([1, 2, 3] if k == 'all' else [int(k)])
            if k == 'all':  # A-spline: one tau, the objective's
                assert a['tau'] in TAU_GRID and a['noise_scale'] in NOISE_GRID
                assert a['objective'] == min(g['objective'] for g in a['grid'])
                assert a['at_grid_edge'] == (a['tau_at_edge'] or a['noise_at_edge'])
                continue
            # rows A and B: per DOF the grid row with that DOF's lowest median, in twist-component order
            assert a['objective_uniform'] == min(g['objective'] for g in a['grid'])
            assert a['tau_uniform'] in TAU_GRID and a['objective'] > 0
            for d, dof in enumerate(ALL_DOFS):
                c = a['per_dof'][dof]
                best = min(a['grid'], key=lambda g: g['dof_medians'][dof])
                assert (c['tau'], c['noise_scale'], c['median']) == (
                    best['tau'],
                    best['noise_scale'],
                    best['dof_medians'][dof],
                )
                assert a['tau'][d] == c['tau'] and a['noise_scale'][d] == c['noise_scale']
                assert c['median_assembled'] >= 0
            assert a['at_grid_edge'] == any(c['at_grid_edge'] for c in a['per_dof'].values())
        for rec in f['tuning']['B'].values():  # 2 bodies: too few, every K untuned
            assert not rec['tuned'] and all(not t['tuned'] and t['tau'] == 1.0 for t in rec['per_k'].values())
    assert set(taus['row']) == {'A', 'A-spline', 'B'} and (taus.loc[taus['row'] != 'B', 'tuned']).all()
    edges = record['grid_edges']
    assert set(edges) == {'A', 'A-spline'} and edges['A-spline']['choices'] == 3 and edges['A']['choices'] == 72
    assert TAU_GRID[0] == pytest.approx(1e-3) and TAU_GRID[-1] == pytest.approx(1e5) and len(TAU_GRID) == 17


@pytest.mark.slow
def test_tau_never_sees_the_test_bodies(tiny, monkeypatch):
    folder, _ = tiny
    seen = []

    def spy(real):
        def wrapped(bodies, inner_fold, data, fit, *args, **kwargs):
            seen.append(set(bodies))
            return real(bodies, inner_fold, {b: data[b] for b in bodies}, fit, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(con, 'tune_prior', spy(con.tune_prior))
    monkeypatch.setattr(con, 'tune_prior_per_k', spy(con.tune_prior_per_k))
    _, record = con.dataset_errors(folder, (1,))
    calls = iter(seen)
    for f in record['folds']:
        for _ in range(2 + len(f['tuning']['B'])):  # rows A-spline and A, then row B per test family
            assert not next(calls) & set(f['test_bodies'])
    assert next(calls, None) is None


@pytest.mark.slow
def test_cli_prints_the_sanity_row(tiny, tmp_path, capsys):
    folder, _ = tiny
    cli.main(['consistency', '--dataset', str(folder), '--out', str(tmp_path), '--holds', '1'])
    printed = capsys.readouterr().out
    assert 'TRACKING-ONLY' in printed and 'Sanity' not in printed  # no explicit consistency 0
    assert 'First clear win, linear_rigid, standin, row A' in printed and 'fold 0: tau A ' in printed
    assert 'tau A-spline' in printed and 'Grid edge, row A: tau ' in printed
    record = json.loads((tmp_path / paths.CONSISTENCY_JSON).read_text())
    assert record['command'].startswith('python -m calibrated_kabsch consistency --dataset')


def test_explicit_consistency_comes_from_the_config_file(tmp_path, monkeypatch):
    monkeypatch.setattr(con, 'DATASET_CONFIGS', tmp_path)
    (tmp_path / 'with_zero.json').write_text(json.dumps({'population_consistency': 0}))
    (tmp_path / 'without.json').write_text(json.dumps({'name': 'without'}))
    assert con.explicit_consistency('with_zero') == 0.0
    assert con.explicit_consistency('without') is None and con.explicit_consistency('missing') is None


def test_committed_configs_say_which_datasets_have_the_sanity_row():
    zero = {n for n in con.DATASET_NAMES if con.explicit_consistency(n) == 0.0}
    assert zero == {'skel_pop32_c00', 'standin_pop64_c00'}
    assert con.explicit_consistency('skel_pop32_sta_off') is None


def test_cli_prints_the_sanity_line_only_with_an_explicit_zero(tmp_path, monkeypatch, capsys):
    def fake(folders, out, *args, **kwargs):
        record = {
            'label': 'synthetic TRACKING-ONLY',
            'family': 'linear_rigid',
            'sanity': {'ok': state['ok']},
            'first_clear': {},
            'datasets': [],
            'grid_edges': {},
        }
        (tmp_path / paths.CONSISTENCY_JSON).write_text(json.dumps(record))
        return tmp_path

    state = {}
    monkeypatch.setattr(con, 'run_consistency', fake)
    for ok, line in ((False, 'explicit consistency 0, no clear win): FAILED'), (None, None)):
        state['ok'] = ok
        cli.main(['consistency', '--dataset', 'x', '--out', str(tmp_path)])
        printed = capsys.readouterr().out
        assert (line in printed) if line else ('Sanity' not in printed)


@pytest.mark.slow
def test_cli_refuses_a_dataset_whose_config_hash_differs_from_its_config_file(tiny, tmp_path, monkeypatch):
    folder, _ = tiny
    monkeypatch.setattr(paths, 'DATASET_CONFIGS', tmp_path / 'configs')
    (tmp_path / 'configs').mkdir()
    assert cli.check_config_hash(folder) is None  # no config file: not checked, no explicit consistency
    config = tmp_path / 'configs' / f'{folder.name}.json'
    config.write_text(json.dumps(TINY))
    assert cli.check_config_hash(folder) == dataset.read_manifest(folder).config_hash
    config.write_text(json.dumps({**TINY, 'label': TINY['label'] + ' (edited)'}))
    with pytest.raises(ValueError, match='config hash'):
        cli.check_config_hash(folder)
    with pytest.raises(SystemExit, match='config hash'):
        cli.main(['consistency', '--dataset', str(folder), '--out', str(tmp_path / 'out'), '--holds', '0'])
    assert not (tmp_path / 'out').exists()


def test_the_committed_step_6_configs_match_their_datasets():
    """The six consistency variants on disk were made from today's config files (skipped without them)."""
    present = [f for f in con.DEFAULT_DATASETS if (f / 'dataset.json').exists()]
    if not present:
        pytest.skip('no step 6 dataset in output/')
    for folder in present:
        assert cli.check_config_hash(folder) is not None


@pytest.mark.slow
def test_oracle_floor_row_is_labelled_never_flagged_and_never_a_verdict(tiny):
    _, out = tiny
    errors = pd.read_csv(out / 'errors.csv')
    oracle = errors[errors['method'] == 'oracle_floor']
    tested = errors.loc[errors['method'] == 'kabsch', ['body_id', 'motion', 'frame']]
    assert len(oracle) == len(tested) and set(oracle['body_id']) == set(tested['body_id'])
    assert oracle['flags'].isna().all() and (oracle['holds'] == 0).all()
    table = pd.read_csv(out / 'table.csv')
    floor = table[(table['method'] == 'oracle_floor') & (table['dof'] == 'flexion_deg')].set_index('family')
    kabsch = table[(table['method'] == 'kabsch') & (table['dof'] == 'flexion_deg')].set_index('family')
    assert (floor['median_abs'] < kabsch['median_abs']).all() and (floor['n_flagged'] == 0).all()
    assert 'oracle_floor' not in set(pd.read_csv(out / 'verdicts.csv').get('method', []))
    text = (out / 'table.md').read_text()
    assert 'oracle floor (CALIB_ORACLE, never a result)' in text and '## Holds saved' in text


def test_holds_saved_is_the_smallest_k_at_which_holds_only_reaches_the_row():
    def row(method, r, k, median):
        return {
            'dataset': 'd',
            'generator': 'g',
            'consistency': 0.9,
            'family': 'f',
            'method': method,
            'row': r,
            'holds': k,
            'dof': 'flexion_deg',
            'median_abs': median,
            'rmse_abs': 2 * median,
        }

    holds_only = [row('holds_only', '', k, v) for k, v in ((0, 1.0), (1, 0.5), (2, 0.3), (3, 0.2), (5, 0.15))]
    priors = [row('prior_holds', 'A', 0, 0.4), row('prior_holds', 'A', 1, 0.1), row('prior_holds', 'B', 0, 0.3)]
    priors.append(row('prior_holds', 'B', 1, 0.7))
    saved = con.holds_saved_rows(pd.DataFrame(holds_only + priors)).set_index(['row', 'holds'])
    assert saved.loc[('A', 0), 'holds_only_needs'] == 2 and saved.loc[('A', 0), 'holds_saved'] == 2
    assert np.isnan(saved.loc[('A', 1), 'holds_only_needs']) and saved.loc[('A', 1), 'holds_only_needs_text'] == '> 5'
    assert saved.loc[('B', 0), 'holds_only_needs'] == 2  # reaching means at most the row's median
    assert len(saved) == 4  # rows or K not in the table are left out
    # the fraction of the first hold's gain at K = 0: (1.0 - 0.4) / (1.0 - 0.5); none at K = 1
    assert saved.loc[('A', 0), 'fraction_of_first_hold'] == pytest.approx(1.2)
    assert saved.loc[('B', 0), 'fraction_of_first_hold'] == pytest.approx(1.4)
    assert np.isnan(saved.loc[('A', 1), 'fraction_of_first_hold']) and saved.loc[('A', 0), 'rmse_abs'] == 0.8
    worse = con.holds_saved_rows(pd.DataFrame([*holds_only, row('prior_holds', 'A', 0, 1.25)]))
    assert worse['fraction_of_first_hold'].iloc[0] == pytest.approx(-0.5)  # worse than holds only at K = 0
    lines = con.holds_saved_section(worse, ['d'], ['f'])
    assert '| d | f | A | 0 | 1.25 | 2.50 | 0 | 0 | -50 % |' in lines


@pytest.mark.slow
def test_table_rows_give_the_rmse_next_to_median_and_p95_and_the_cells_show_all_three(tiny):
    errors = pd.DataFrame(
        {
            **{k: v for k, v in zip(con.GROUP, ('d', 'g', 0.0, 'f', 'holds_only', '', 1), strict=True)},
            'flags': ['', '', 'OUT_OF_FLEX_BAND', ''],
            'flexion_deg': [3.0, -4.0, 12.0, np.nan],
            'varus_deg': [1.0, 1.0, 1.0, 1.0],
        }
    )
    row = con.table_rows(errors).set_index('dof').loc['flexion_deg']
    assert row['rmse_abs'] == pytest.approx(np.sqrt((9 + 16 + 144) / 3))  # NaN frames left out
    assert row['rmse_abs_in_band'] == pytest.approx(np.sqrt((9 + 16) / 2))
    _, out = tiny
    table = pd.read_csv(out / 'table.csv')
    assert {'rmse_abs', 'rmse_abs_in_band'} <= set(table.columns) and table['rmse_abs'].notna().all()
    text = (out / 'table.md').read_text()
    assert 'median / p95 / RMSE' in text and 'compare against it on RMSE and p95' in text
    assert 'flexion RMSE (prior / holds only)' in text and 'fraction of the first hold' in text
