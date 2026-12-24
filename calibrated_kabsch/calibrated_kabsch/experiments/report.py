"""The tables of an experiment run: table.csv and the readable table.md."""

from __future__ import annotations

import numpy as np
import pandas as pd

from calibrated_kabsch.core.correction.calibration import POLICY
from calibrated_kabsch.evaluation import angle_bands
from calibrated_kabsch.evaluation.change import MATCH_TOL_DEG
from calibrated_kabsch.evaluation.error_table import error_table
from calibrated_kabsch.experiments.config import ExperimentConfig
from calibrated_kabsch.experiments.methods import METHODS
from calibrated_kabsch.experiments.methods.oracle_floor import CALIB_ORACLE
from calibrated_kabsch.experiments.summary import ALL_BANDS, CHANGE_DOFS
from calibrated_kabsch.learning.targets import DOFS

GROUP = ['dataset', 'train_dataset', 'generator', 'consistency', 'family', 'method', 'holds']


def results_table(errors: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    """table.csv: error_table of flexion and varus, with the number of bodies, the feature set and the config hash."""
    table = error_table(errors, GROUP, DOFS)
    bodies = errors.groupby(GROUP, sort=False)['body_id'].nunique().rename('n_bodies').reset_index()
    table = table.merge(bodies, on=GROUP, how='left')
    return table.assign(feature_set=config.feature_set, config_hash=config.config_hash)


def _cell(r) -> str:
    return f'{r.median_abs:.2f} / {r.p95_abs:.2f} / {r.rmse_abs:.2f}'


def markdown(table: pd.DataFrame, record: dict) -> str:
    """table.md: per test and train dataset and family, one line per method and K (config order)."""
    config = record['config']
    lines = [
        f'# Experiment {config["name"]}',
        '',
        f'> **{"; ".join(record["labels"])}. Research prototype, not clinically valid.** {record["label"]}',
        '',
        f'config_hash `{record["config_hash"]}`; split {config["split"]["type"]} ({config["split"]["n_folds"]} folds '
        f'where folds apply); K {config["ks"]} extra holds besides the reference hold; feature set '
        f'{record["feature_set"]["name"]} ({record["feature_set"]["label"]}); seed {config["seed"]}.',
        f'Council policy: flexion {POLICY["flexion"]}, varus {POLICY["varus"]}. Cells: median / p95 / RMSE of |error| '
        'in deg, every test body and motion pooled, flagged frames included. oracle_floor is '
        f'{CALIB_ORACLE}: a reference, never a result.',
        '',
    ]
    order = {m: i for i, m in enumerate(config['methods'])}
    flex = table[table['dof'] == 'flexion_deg']
    varus = table[table['dof'] == 'varus_deg'].set_index(['dataset', 'train_dataset', 'family', 'method', 'holds'])
    for (test, train, family), part in flex.groupby(['dataset', 'train_dataset', 'family'], sort=False):
        lines += [
            f'## {test} (trained on {train}), {family}',
            '',
            '| method | K | flexion (deg) | varus (deg) | frames | bodies | flags |',
            '|---|---|---|---|---|---|---|',
        ]
        part = part.assign(_o=part['method'].map(order)).sort_values(['_o', 'holds'], kind='stable')
        for r in part.itertuples(index=False):
            v = varus.loc[(test, train, family, r.method, r.holds)]
            flags = [f'OUT_OF_FLEX_BAND {int(r.n_flagged)}'] if r.n_flagged else []
            flags += [CALIB_ORACLE] if METHODS[r.method].oracle else []
            lines.append(
                f'| {r.method} | {r.holds} | {_cell(r)} | {_cell(v)} | {int(r.n_frames)} | {int(r.n_bodies)} '
                f'| {", ".join(flags)} |'
            )
        lines.append('')
    short = record['bodies_short_of_k']
    lines += ['## Bodies short of an asked K', '']
    lines += [f'- {s["dataset"]} {s["body_id"]}: {s["extra_holds"]} extra holds, no K {s["ks_missing"]}' for s in short]
    lines += ['- none'] if not short else []
    return '\n'.join([*lines, '']) + '\n'


def _ordered(part: pd.DataFrame, order: dict) -> pd.DataFrame:
    return part.assign(_o=part['method'].map(order)).sort_values(['_o', 'holds'], kind='stable')


def summary_markdown(summ: pd.DataFrame, record: dict) -> str:
    """The M13 sections of table.md: RMSE per knee-angle band, matched-flexion change errors, coverage."""
    config = record['config']
    order = {m: i for i, m in enumerate(config['methods'])}
    bands = angle_bands.band_names()
    lines = [
        '# M13 metrics (summary.csv)',
        '',
        'Per knee-angle band: RMSE of |error| (deg) by the true flexion, every test body and motion pooled; "all" '
        f'is the pooled RMSE of the table above. Change: |e_j - e_i| over frame pairs of one body and motion with '
        f'first-pass flexions within {MATCH_TOL_DEG:g} deg (council policy: varus QUALIFY, IE CHANGE_ONLY), median / '
        'p95 / RMSE. Coverage: share of frames with |error| inside the 68 and 95 % bands of the posterior sd '
        '(between-body curve uncertainty only), methods with an sd.',
        '',
    ]
    groups = ['dataset', 'train_dataset', 'family']
    for (test, train, family), part in summ.groupby(groups, sort=False):
        lines += [f'## {test} (trained on {train}), {family}', '']
        b = part[part['kind'] == 'band']
        for dof in ('flexion_deg', 'varus_deg'):
            wide = b[b['dof'] == dof].pivot_table(
                index=['method', 'holds'], columns='band', values='rmse_abs', sort=False
            )
            wide = _ordered(wide.reset_index(), order)
            lines += [
                f'RMSE per knee-angle band, {dof} (deg):',
                '',
                f'| method | K | {ALL_BANDS} | ' + ' | '.join(bands) + ' |',
                '|---|---|---|' + '---|' * len(bands),
            ]
            for r in wide.to_dict('records'):
                cells = ' | '.join(f'{r.get(n, np.nan):.2f}' for n in [ALL_BANDS, *bands])
                lines.append(f'| {r["method"]} | {r["holds"]} | {cells} |')
            lines.append('')
        c = part[part['kind'] == 'change']
        if len(c):
            lines += [
                'Change errors at matched flexion (deg, median / p95 / RMSE):',
                '',
                '| method | K | ' + ' | '.join(CHANGE_DOFS) + ' | pairs |',
                '|---|---|' + '---|' * len(CHANGE_DOFS) + '---|',
            ]
            idx = c.set_index(['method', 'holds', 'dof'])
            for (m, k), _ in _ordered(c, order).groupby(['method', 'holds'], sort=False):
                cells = [idx.loc[(m, k, d)] for d in CHANGE_DOFS]
                text = ' | '.join(f'{x.median_abs:.2f} / {x.p95_abs:.2f} / {x.rmse_abs:.2f}' for x in cells)
                lines.append(f'| {m} | {k} | {text} | {int(cells[0].n)} |')
            lines.append('')
        v = part[part['kind'] == 'coverage']
        if len(v):
            lines += [
                'Coverage of the bands (share of frames; nominal 0.68 / 0.95; median sd in deg); posterior: the '
                'posterior sd alone, predictive: posterior plus frame-level noise (M13b):',
                '',
                '| method | K | sd | flexion 68 / 95 | varus 68 / 95 | median sd flexion / varus | frames |',
                '|---|---|---|---|---|---|---|',
            ]
            idx = v.set_index(['method', 'holds', 'sd_kind', 'dof'])
            for (m, k, sk), _ in _ordered(v, order).groupby(['method', 'holds', 'sd_kind'], sort=False):
                f, w = idx.loc[(m, k, sk, 'flexion_deg')], idx.loc[(m, k, sk, 'varus_deg')]
                lines.append(
                    f'| {m} | {k} | {sk} | {f.coverage_68:.3f} / {f.coverage_95:.3f} | {w.coverage_68:.3f} / '
                    f'{w.coverage_95:.3f} | {f.median_sd:.2f} / {w.median_sd:.2f} | {int(f.n)} |'
                )
            lines.append('')
    return '\n'.join(lines) + '\n'
