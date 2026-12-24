"""table.md of the consistency study: the tables and verdicts in Markdown."""

from __future__ import annotations

import numpy as np
import pandas as pd

from calibrated_kabsch.experiments.methods.oracle_floor import CALIB_ORACLE
from calibrated_kabsch.experiments.studies.consistency.tables import (
    KEYS,
    MARGIN,
    ORACLE,
    ROWS,
    TABLE_ROWS,
    WIN_SHARE,
    edge_counts,
)
from calibrated_kabsch.learning.folds import N_FOLDS, SPLIT_SEED
from calibrated_kabsch.learning.holds import EXTRA_HOLD_ORDER_DEG
from calibrated_kabsch.learning.targets import DOFS
from calibrated_kabsch.learning.tuning import NOISE_GRID, TAU_GRID, TUNE_HOLDS


def _cell(median: float, p95: float, rmse_value: float) -> str:
    return f'{median:.2f} / {p95:.2f} / {rmse_value:.2f}'


def method_name(method: str, row: str, holds: int) -> str:
    """Readable method name of a table row."""
    extra = 'reference hold' + (f' + {holds} extra' if holds else ' only')
    return {
        'kabsch': 'plain Kabsch',
        'prior_holds': f'{ROWS.get(row, "")}, {extra}',
        'holds_only': f'holds only, {extra}',
        ORACLE: f'oracle floor ({CALIB_ORACLE}, never a result)',
    }[method]


def family_section(table: pd.DataFrame, verdicts: pd.DataFrame, family: str, names: list[str]) -> list[str]:
    """Markdown of one test family: per DOF and frame set, median / p95 / RMSE of |error| (deg), datasets side by side;
    then the verdicts."""
    order = {'kabsch': 0, 'holds_only': 1, 'prior_holds': 2, ORACLE: 3}
    table = table[(table['family'] == family) & (table['row'].isin(TABLE_ROWS) | (table['row'] == ''))]
    verdicts = verdicts[verdicts['family'] == family]
    methods = (
        table[['method', 'row', 'holds']]
        .drop_duplicates()
        .assign(o=lambda d: d['method'].map(order), h=lambda d: np.where(d['method'] == ORACLE, 99, d['holds']))
        .sort_values(['h', 'o', 'row'])
    )
    cells_of = table.set_index(['dataset', 'method', 'row', 'holds', 'dof'])
    lines = []
    for dof in DOFS:
        for suffix, title in (('', 'all frames, flagged included'), ('_in_band', 'flagged frames excluded')):
            lines += [f'### {family}: {dof[:-4]} |error| (deg), median / p95 / RMSE, {title}', '']
            lines += ['| method | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
            for m in methods.itertuples(index=False):
                cells = []
                for name in names:
                    key = (name, m.method, m.row, m.holds, dof)
                    if key not in cells_of.index:
                        cells.append('')
                        continue
                    h = cells_of.loc[key]
                    cell = _cell(h[f'median_abs{suffix}'], h[f'p95_abs{suffix}'], h[f'rmse_abs{suffix}'])
                    if suffix and h['n_flagged']:
                        cell += f' ({h["n_flagged"]} of {h["n_frames"]} flagged)'
                    cells.append(cell)
                lines.append(f'| {method_name(m.method, m.row, m.holds)} | ' + ' | '.join(cells) + ' |')
            lines.append('')
    title = f'### {family}: clear margin, prior + K extra holds against holds only with K extra holds'
    return [*lines, *verdict_table(verdicts, names, title, 'holds only'), '']


def verdict_table(verdicts: pd.DataFrame, names: list[str], title: str, against: str) -> list[str]:
    """Markdown of the clear-margin verdicts of one family, datasets in the order of names."""
    lines = [
        title,
        '',
        f'| dataset | row | K | flexion ratio | flexion p95 (prior / {against}) | flexion RMSE (prior / {against}) '
        f'| flexion wins | varus ratio | varus p95 (prior / {against}) | varus RMSE (prior / {against}) | varus wins '
        '| clear |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    wide = verdicts.set_index(['dataset', 'row', 'holds', 'dof'])
    for name in names:
        for row in TABLE_ROWS:
            for k in sorted(verdicts.loc[verdicts['dataset'] == name, 'holds'].unique()):
                if (name, row, k, DOFS[0]) not in wide.index:
                    continue
                f, v = wide.loc[(name, row, k, DOFS[0])], wide.loc[(name, row, k, DOFS[1])]
                lines.append(
                    f'| {name} | {row} | {k} | {f["ratio"]:.2f} | {f["p95_abs"]:.2f} / {f["reference_p95_abs"]:.2f} '
                    f'| {f["rmse_abs"]:.2f} / {f["reference_rmse_abs"]:.2f} | {f["wins"]} of {f["n_bodies"]} bodies '
                    f'| {v["ratio"]:.2f} | {v["p95_abs"]:.2f} / {v["reference_p95_abs"]:.2f} '
                    f'| {v["rmse_abs"]:.2f} / {v["reference_rmse_abs"]:.2f} | {v["wins"]} of {v["n_bodies"]} bodies '
                    f'| {"yes" if f["clear_both"] else "no"} |'
                )
    return lines


def tau_section(taus: pd.DataFrame, names: list[str], family: str) -> list[str]:
    """Markdown: the chosen tau (noise scale) per dataset and fold: A-spline one per fold; rows A and B of the main
    family one per K and DOF, flexion and varus shown (the other DOFs and families of row B in tau.csv)."""
    lines = [
        '## Prior strength: chosen tau (noise scale) per fold',
        '',
        f'Inner cross-validation over each row\'s training bodies only; tau grid {TAU_GRID[0]:g} to {TAU_GRID[-1]:g} '
        f'({len(TAU_GRID)} values), noise scale grid {NOISE_GRID[0]:g} to {NOISE_GRID[-1]:g} ({len(NOISE_GRID)}); '
        'A-spline: one tau, objective median |flexion| + median |varus| error of prior + K holds averaged over '
        f'K = {", ".join(map(str, TUNE_HOLDS))}. Rows A and B: one tau per K and DOF, the grid value with the lowest '
        'median |error| of that DOF at that K (flexion and varus here, all six DOFs in tau.csv). '
        f'* at a grid edge; "untuned": too few bodies for an inner split. Row B: {family} only here.',
        '',
    ]

    def cell(t) -> str:
        if not t['tuned']:
            return 'untuned'
        return f'{t["tau"]:g} ({t["noise_scale"]:g})' + ('*' if t['at_grid_edge'] else '')

    folds = sorted(taus['fold'].unique())
    lines += [
        '| dataset | row | K | DOF | ' + ' | '.join(f'fold {f}' for f in folds) + ' |',
        '|---|---|---|---|' + '---|' * len(folds),
    ]
    shown = taus[((taus['row'] != 'B') | (taus['family'] == family)) & taus['dof'].isin(['', *DOFS])]
    for name in names:
        part = shown[shown['dataset'] == name]
        for (row, k, dof), here in part.groupby(['row', 'holds', 'dof'], sort=False, dropna=False):
            pick = {r.fold: r._asdict() for r in here.itertuples(index=False)}
            cells = [cell(pick[f]) if f in pick else '' for f in folds]
            k_text = 'all' if pd.isna(k) else str(int(k))
            lines.append(f'| {name} | {row} | {k_text} | {dof[:-4] if dof else "all"} | ' + ' | '.join(cells) + ' |')
    return [*lines, '', *edge_lines(taus), '']


def holds_saved_section(saved: pd.DataFrame, names: list[str], families: list[str]) -> list[str]:
    """Markdown of holds_saved.csv, the main family first."""
    lines = [
        '## Holds saved (flexion, all frames)',
        '',
        'For rows A and B at K = 0 and 1: the smallest K of this run at which holds only reaches the same median '
        '|flexion error|, and the holds saved (that K minus the row\'s K; "> 5": never within the run). At K = 0 also '
        'the fraction of the first hold\'s gain, (holds only K0 - row) / (holds only K0 - holds only K1), unrounded '
        'medians; negative: worse than holds only. RMSE for reference (holds saved is defined on the median).',
        '',
        '| dataset | family | row | K | median (deg) | RMSE (deg) | holds only needs K | holds saved '
        '| fraction of the first hold |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for family in families:
        for name in names:
            for r in saved[(saved['dataset'] == name) & (saved['family'] == family)].itertuples(index=False):
                gain = '' if np.isnan(r.holds_saved) else f'{int(r.holds_saved)}'
                fraction = '' if np.isnan(r.fraction_of_first_hold) else f'{100 * r.fraction_of_first_hold:.0f} %'
                lines.append(
                    f'| {name} | {family} | {r.row} | {r.holds} | {r.median_abs:.2f} | {r.rmse_abs:.2f} '
                    f'| {r.holds_only_needs_text} | {gain if gain else r.holds_only_needs_text} | {fraction} |'
                )
    return [*lines, '']


def edge_lines(taus: pd.DataFrame) -> list[str]:
    """Markdown bullets of edge_counts."""
    return [
        f'- Row {row}: tau at a grid edge in {c["tau_at_edge"]} of {c["choices"]} choices, the noise scale in '
        f'{c["noise_at_edge"]}, either in {c["at_grid_edge"]}.'
        for row, c in edge_counts(taus).items()
    ]


def markdown(
    table: pd.DataFrame,
    verdicts: pd.DataFrame,
    record: dict,
    taus: pd.DataFrame,
    kabsch: pd.DataFrame,
    saved: pd.DataFrame,
) -> str:
    """table.md: the main family with the sanity row and first clear wins, the secondary families, the tau per
    fold, and prior + K against plain Kabsch."""
    datasets = table[KEYS].drop_duplicates().sort_values(['generator', 'consistency'])
    names = list(datasets['dataset'])
    main, secondary = record['family'], [f for f in record['families'] if f != record['family']]
    lines = ['# Population consistency results (M8c step 6)', '', f'Label: {record["label"]}.', '']
    lines += [f'- {d["name"]}: {d["label"]}' for d in record['datasets']]
    lines += [
        '',
        f'Command: `{record["command"]}`. Git commit {record["git_commit"]} (dirty: {record["git_dirty"]}).',
        f'Holds: every method gets the reference hold (0 deg) for free; K counts the extra holds, added in the '
        f'order {", ".join(f"{a:g}" for a in EXTRA_HOLD_ORDER_DEG)} deg; K = 0 is the reference hold only.',
        f'Split: {N_FOLDS}-fold by body, stratified by mix (seed {SPLIT_SEED}), every body tested once; the priors '
        'are fitted once per fold and row. Rows A and B: the residual prior, prior + K holds = the straight lines '
        'between the holds plus a learned residual (tau -> 0: holds only). Row B is an upper bound: its prior is '
        'trained on the test family only. Row A-spline: the spline posterior of the same training bodies as A. '
        'Rows A, B and A-spline are scaled by tau and the noise scale, chosen per fold by inner cross-validation '
        'over their training bodies (rows A and B: per K and per DOF). Row A-untuned (spline, tau = 1) is in the CSV '
        'files only.',
        f'Cells: median / p95 / RMSE of |error|. The oracle floor ({CALIB_ORACLE}, never a result) is a least-squares '
        'fit: compare against it on RMSE and p95, not the median.',
        f'Clear when, for flexion and varus: median at most {MARGIN} x holds only, p95 not larger, and the prior '
        f'wins in at least {WIN_SHARE:.0%} of the test bodies pooled over the folds (per-body median over its '
        'motions). All frames.',
        '',
        f'## Main table: {main}',
        '',
        *family_section(table, verdicts, main, names),
    ]
    s = record['sanity']
    if s['ok'] is not None:
        lines += [
            f'Sanity ({main}, explicit consistency 0: {", ".join(s["datasets"])}; rows {", ".join(TABLE_ROWS)}; no '
            f'clear win): {"passed" if s["ok"] else "FAILED"}.'
        ]
    if s.get('secondary_clear_wins_at_consistency_0'):
        hits = ', '.join(
            f'{h["dataset"]} {h["family"]} row {h["row"]} K = {h["holds"]}'
            for h in s['secondary_clear_wins_at_consistency_0']
        )
        lines.append(f'Secondary families with a clear win at consistency 0 (not deciding): {hits}.')
    lines.append('')
    for generator, rows in record['first_clear'].items():
        for row, hit in rows.items():
            where = 'never' if hit is None else f'consistency {hit["consistency"]}, K = {hit["holds"]}'
            lines.append(f'- First clear win, {main}, {generator}, row {row} ({ROWS[row]}): {where}.')
    if secondary:
        lines += ['', f'## Secondary table: {", ".join(secondary)} (same format, no reading)', '']
        for family in secondary:
            lines += family_section(table, verdicts, family, names)
    lines += ['', *holds_saved_section(saved, names, [main, *secondary])]
    lines += ['', *tau_section(taus, names, main)]
    title = '## Prior + K extra holds against plain Kabsch, every family pooled'
    lines += [*verdict_table(kabsch, names, title, 'Kabsch'), '']
    return '\n'.join(lines) + '\n'
