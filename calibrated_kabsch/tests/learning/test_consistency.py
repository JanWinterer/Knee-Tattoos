"""Population consistency results (learning/consistency.py): the family-stratified split, the clear-margin
verdicts, the sanity row, and an end-to-end run on a tiny dataset.

Synthetic: stand-in bodies (ASSUMED amplitudes), oracle calibration and simulator holds: TRACKING-ONLY.
"""

import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch import cli, paths
from calibrated_kabsch.data import dataset
from calibrated_kabsch.learning import consistency as con
from calibrated_kabsch.sim import generate as gen
from calibrated_kabsch.sim.dataset_config import config_from_dict

MIX_A, MIX_B = 'linear_rigid+press', 'hip_driven+press'


def manifest_rows(n_a: int, n_b: int) -> pd.DataFrame:
    ids = [f'b{i:02d}' for i in range(n_a + n_b)]
    return pd.DataFrame({'body_id': ids, 'family': [MIX_A] * n_a + [MIX_B] * n_b})


def test_split_is_stratified_seeded_and_complete():
    rows = manifest_rows(8, 16)
    split = con.stratified_split(rows)
    assert [len(split[MIX_A]), len(split[MIX_B])] == [2, 4]
    assert split == con.stratified_split(rows.iloc[::-1])  # row order does not matter
    assert set(split[MIX_A]) <= set(rows['body_id'][:8]) and set(split[MIX_B]) <= set(rows['body_id'][8:])
    assert con.stratified_split(rows, seed=1) != split
    assert len(con.stratified_split(manifest_rows(2, 3))[MIX_A]) == 1  # at least 1, at most n - 1
    with pytest.raises(ValueError, match='at least 2'):
        con.stratified_split(manifest_rows(1, 3))


def test_split_rows_a_and_b():
    s = con.Split.of(manifest_rows(8, 16))
    assert len(s.test) == 2 and len(s.train_all) == 18 and len(s.train_family) == 6
    assert set(s.train_family) <= set(s.train_all) and not set(s.test) & set(s.train_all)
    assert con.skin_family(MIX_A) == 'linear_rigid'
    with pytest.raises(ValueError, match='no body of the family'):
        con.Split.of(manifest_rows(8, 16), family='hysteresis')


def frame(method: str, row: str, holds: int, body: str, errors: list[float], consistency: float = 0.0):
    n = len(errors)
    return pd.DataFrame(
        {
            'dataset': f'd{consistency}',
            'generator': 'standin',
            'consistency': consistency,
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


def errors_for(prior_scale: dict[str, float], consistency: float = 0.0) -> pd.DataFrame:
    """Holds only errors 1..20 on four bodies; prior row r is holds only times prior_scale[body] (row B equal
    to holds only)."""
    base = list(np.arange(1.0, 21.0))
    parts = []
    for body, scale in prior_scale.items():
        parts.append(frame('holds_only', '', 1, body, base, consistency))
        parts.append(frame('prior_holds', 'A', 1, body, [scale * e for e in base], consistency))
        parts.append(frame('prior_holds', 'B', 1, body, base, consistency))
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


def test_first_clear_and_sanity():
    clear = errors_for({'p': 0.5, 'q': 0.5, 'r': 0.5, 's': 0.5}, consistency=0.9)
    none = errors_for({'p': 1.0, 'q': 1.0, 'r': 1.0, 's': 1.0}, consistency=0.0)
    v = verdicts_of(pd.concat([none, clear], ignore_index=True))
    assert con.first_clear(v) == {'standin': {'A': {'consistency': 0.9, 'holds': 1}, 'B': None}}
    assert con.sanity(v) == {'ok': True, 'clear_wins_at_consistency_0': []}
    bad = con.sanity(verdicts_of(errors_for({'p': 0.5, 'q': 0.5, 'r': 0.5, 's': 0.5})))
    assert not bad['ok'] and bad['clear_wins_at_consistency_0'] == [{'dataset': 'd0.0', 'row': 'A', 'holds': 1}]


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
    """(dataset folder, output folder) after one run with K = 1, 2."""
    root = tmp_path_factory.mktemp('consistency')
    folder = gen.generate(config_from_dict(TINY), root / 'tiny', workers=1)
    out = con.run_consistency([folder], root / 'out', ks=(1, 2), command='test', git_commit='abc', git_dirty=False)
    return folder, out


def test_writes_every_file_with_labels_and_both_rows(tiny):
    folder, out = tiny
    for name in con.FILES:
        assert (out / name).exists()
    record = json.loads((out / paths.CONSISTENCY_JSON).read_text())
    for word in ('synthetic', 'ASSUMED', 'TRACKING-ONLY'):
        assert word in record['label'] and word in (out / 'table.md').read_text()
    (d,) = record['datasets']
    assert d['consistency'] == 0.5 and d['generator'] == 'standin' and record['git_commit'] == 'abc'
    rows = dataset.read_manifest(folder).shards
    split = con.Split.of(rows)
    assert d['test_bodies'] == split.test and len(split.test) == 1
    assert d['fits']['A']['n_bodies'] == 4 and d['fits']['B']['n_bodies'] == 2  # 3 bodies per mix, 1 held out
    table = pd.read_csv(out / 'table.csv').fillna({'row': ''})
    methods = set(zip(table['method'], table['row'], table['holds'], strict=True))
    assert methods == {
        ('kabsch', '', 0),
        ('prior', 'A', 0),
        ('prior', 'B', 0),
        *{('prior_holds', r, k) for r in 'AB' for k in (1, 2)},
        ('holds_only', '', 1),
        ('holds_only', '', 2),
    }
    assert (table['n_frames'] == table['n_in_band'] + table['n_flagged']).all()
    verdicts = pd.read_csv(out / 'verdicts.csv')
    assert len(verdicts) == 2 * 2 * 2 and set(verdicts['n_bodies']) == {1}  # rows x K x DOF


def test_cli_prints_the_sanity_row(tiny, tmp_path, capsys):
    folder, _ = tiny
    cli.main(['consistency', '--dataset', str(folder), '--out', str(tmp_path), '--holds', '1'])
    printed = capsys.readouterr().out
    assert 'TRACKING-ONLY' in printed and 'Sanity (consistency 0, no clear win): passed' in printed
    assert 'First clear win, standin, row A' in printed
    record = json.loads((tmp_path / paths.CONSISTENCY_JSON).read_text())
    assert record['command'].startswith('python -m calibrated_kabsch consistency --dataset')
