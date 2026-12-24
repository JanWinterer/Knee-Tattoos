"""Rows, tables and verdicts of the consistency study (definitions in the package docstring)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from calibrated_kabsch.evaluation.error_table import error_table
from calibrated_kabsch.experiments.methods import METHODS
from calibrated_kabsch.learning.targets import DOFS

MAIN_FAMILY = 'linear_rigid'  # the test family of the reading
MARGIN, WIN_SHARE = 0.8, 0.75  # clear margin
ROW_METHODS = {'A': 'row_A', 'B': 'row_B', 'A-spline': 'prior_spline', 'A-untuned': 'prior_spline_untuned'}
ROWS = {row: METHODS[method].label for row, method in ROW_METHODS.items()}
TABLE_ROWS = ('A', 'B', 'A-spline')  # table.md, the sanity row and the first clear wins; A-untuned: CSV only
ORACLE = 'oracle_floor'
KEYS = ['dataset', 'generator', 'consistency']
GROUP = [*KEYS, 'family', 'method', 'row', 'holds']
TAU_COLUMNS = [
    'tuned',
    'tau',
    'noise_scale',
    'median',
    'median_assembled',
    'objective',
    'objective_uniform',
    'tau_uniform',
    'objective_untuned',
    'tau_at_edge',
    'noise_at_edge',
    'at_grid_edge',
    'n_bodies',
]


def table_rows(errors: pd.DataFrame) -> pd.DataFrame:
    """table.csv: the test bodies of every fold and their motions pooled."""
    return error_table(errors, GROUP, DOFS)


def holds_saved_rows(table: pd.DataFrame, rows: tuple[str, ...] = ('A', 'B'), ks: tuple[int, ...] = (0, 1)):
    """holds_saved.csv (module docstring), from table_rows."""
    flex = table[table['dof'] == 'flexion_deg']
    out = []
    for key, part in flex.groupby([*KEYS, 'family'], sort=False):
        holds_only = part[part['method'] == 'holds_only'].set_index('holds')['median_abs'].sort_index()
        largest = int(holds_only.index.max())
        first_gain = holds_only.get(0, np.nan) - holds_only.get(1, np.nan)
        for row in rows:
            for k in ks:
                mine = part[(part['method'] == 'prior_holds') & (part['row'] == row) & (part['holds'] == k)]
                if mine.empty:
                    continue
                median = float(mine['median_abs'].iloc[0])
                fraction = (holds_only.get(0, np.nan) - median) / first_gain if k == 0 else np.nan
                reach = [int(h) for h, v in holds_only.items() if v <= median]
                need = min(reach) if reach else None
                out.append(
                    {
                        **dict(zip([*KEYS, 'family'], key, strict=True)),
                        'row': row,
                        'holds': k,
                        'median_abs': median,
                        'rmse_abs': float(mine['rmse_abs'].iloc[0]),
                        'holds_only_needs': np.nan if need is None else need,
                        'holds_only_needs_text': f'> {largest}' if need is None else str(need),
                        'holds_saved': np.nan if need is None else need - k,
                        'fraction_of_first_hold': float(fraction),
                    }
                )
    return pd.DataFrame(out)


def tau_rows(records: list[dict]) -> pd.DataFrame:
    """tau.csv: the chosen tau and noise scale per dataset, fold, row, (row B) family and (rows A, B) K."""
    out = []
    for r in records:
        base = {'dataset': r['name'], 'generator': r['generator'], 'consistency': r['consistency']}
        for f in r['folds']:
            tunings = [
                ('A-spline', '', np.nan, f['tuning']['A-spline']),
                *(('A', '', k, t) for k, t in f['tuning']['A']['per_k'].items()),
                *(('B', fam, k, t) for fam, rec in f['tuning']['B'].items() for k, t in rec['per_k'].items()),
            ]
            for row, family, k, t in tunings:
                here = {'fold': f['fold'], 'row': row, 'family': family, 'holds': k}
                per_dof = t.get('per_dof') or {'': {}}
                for dof, d in per_dof.items():
                    out.append({**base, **here, 'dof': dof, **{c: d.get(c, t.get(c)) for c in TAU_COLUMNS}})
    return pd.DataFrame(out)


def per_body_rows(errors: pd.DataFrame) -> pd.DataFrame:
    """Median |error| per test body, family, method, row, K and DOF over its motions (all frames)."""
    long = errors.melt(id_vars=[*GROUP, 'body_id'], value_vars=list(DOFS), var_name='dof', value_name='error')
    long['error'] = long['error'].abs()
    return long.groupby([*GROUP, 'body_id', 'dof'], sort=False)['error'].median().rename('median_abs').reset_index()


def verdict_rows(table: pd.DataFrame, per_body: pd.DataFrame, reference: str = 'holds_only') -> pd.DataFrame:
    """Each prior row with K extra holds against the reference, per dataset, family and DOF: conditions (a) to
    (c) of the clear margin, and clear_both (flexion and varus). reference: 'holds_only' (with the same K) or
    'kabsch' (no correction)."""
    if reference not in ('holds_only', 'kabsch'):
        raise ValueError(f'reference {reference!r}, expected holds_only or kabsch')
    tab = table.set_index([*GROUP, 'dof']).sort_index()
    body = per_body.set_index([*GROUP, 'dof', 'body_id'])['median_abs'].sort_index()
    out = []
    candidates = table[table['method'] == 'prior_holds'][[*GROUP, 'dof']].drop_duplicates()
    for c in candidates.itertuples(index=False):
        key = (c.dataset, c.generator, c.consistency, c.family, 'prior_holds', c.row, c.holds, c.dof)
        ref_k = c.holds if reference == 'holds_only' else 0
        ref = (c.dataset, c.generator, c.consistency, c.family, reference, '', ref_k, c.dof)
        mine, theirs = body.loc[key], body.loc[ref]
        wins, n = int((mine < theirs.reindex(mine.index)).sum()), len(mine)
        median, ref_median = tab.loc[key, 'median_abs'], tab.loc[ref, 'median_abs']
        p95, ref_p95 = tab.loc[key, 'p95_abs'], tab.loc[ref, 'p95_abs']
        row = {
            **{k: getattr(c, k) for k in (*KEYS, 'family', 'row', 'holds', 'dof')},
            'median_abs': median,
            'reference_median_abs': ref_median,
            'ratio': median / ref_median,
            'p95_abs': p95,
            'reference_p95_abs': ref_p95,
            'rmse_abs': tab.loc[key, 'rmse_abs'],
            'reference_rmse_abs': tab.loc[ref, 'rmse_abs'],
            'wins': wins,
            'n_bodies': n,
            'median_ok': bool(median <= MARGIN * ref_median),
            'p95_ok': bool(p95 <= ref_p95),
            'wins_ok': bool(wins >= WIN_SHARE * n),
        }
        row['clear'] = row['median_ok'] and row['p95_ok'] and row['wins_ok']
        out.append(row)
    verdicts = pd.DataFrame(out)
    both = verdicts.groupby([*KEYS, 'family', 'row', 'holds'])['clear'].transform(
        lambda s: bool(s.all() and len(s) == 2)
    )
    return verdicts.assign(clear_both=both.astype(bool))


def first_clear(verdicts: pd.DataFrame, family: str = MAIN_FAMILY) -> dict:
    """generator -> row -> the lowest consistency, then the lowest K, where the row clearly wins for the family;
    None if never."""
    verdicts = verdicts[verdicts['family'] == family]
    out: dict = {}
    for generator in sorted(verdicts['generator'].unique()):
        out[generator] = {}
        for row in TABLE_ROWS:
            hits = verdicts[(verdicts['generator'] == generator) & (verdicts['row'] == row) & verdicts['clear_both']]
            hit = hits.sort_values(['consistency', 'holds']).head(1)
            out[generator][row] = (
                None
                if hit.empty
                else {'consistency': float(hit['consistency'].iloc[0]), 'holds': int(hit['holds'].iloc[0])}
            )
    return out


def sanity(verdicts: pd.DataFrame, datasets: list[str], family: str = MAIN_FAMILY) -> dict:
    """At consistency 0 the prior must add nothing over holds only (user, 2026-12-18): no clear win of a row of
    TABLE_ROWS for the main family, on the given datasets (those with an explicit consistency of 0). Clear wins of
    the other families are listed too; they do not decide. No dataset: ok is None (no sanity row)."""
    if not datasets:
        return {'ok': None, 'family': family, 'datasets': []}
    zero = verdicts[verdicts['dataset'].isin(datasets) & verdicts['row'].isin(TABLE_ROWS) & verdicts['clear_both']]

    def hits(part: pd.DataFrame) -> list[dict]:
        found = part[['dataset', 'family', 'row', 'holds']].drop_duplicates().to_dict('records')
        return [{k: plain(v) for k, v in h.items()} for h in found]

    main = hits(zero[zero['family'] == family])
    return {
        'ok': not main,
        'family': family,
        'datasets': list(datasets),
        'clear_wins_at_consistency_0': main,
        'secondary_clear_wins_at_consistency_0': hits(zero[zero['family'] != family]),
    }


def plain(value):
    """A numpy scalar as a Python one, for JSON."""
    return value.item() if isinstance(value, np.generic) else value


def edge_counts(taus: pd.DataFrame) -> dict:
    """row -> choices (tuned ones: per fold, and per K for rows A and B), how many with tau at a grid edge, the
    noise scale at one, either; row B pools its families."""
    out = {}
    for row, part in taus[taus['tuned'].fillna(False).astype(bool)].groupby('row', sort=False):
        out[row] = {
            'choices': len(part),
            'tau_at_edge': int(part['tau_at_edge'].astype(bool).sum()),
            'noise_at_edge': int(part['noise_at_edge'].astype(bool).sum()),
            'at_grid_edge': int(part['at_grid_edge'].astype(bool).sum()),
        }
    return out
