"""The result tables of the explorer page, read from saved files only.

Sources: the experiment runner's folders (outputs/experiments/<name>/<hash>/: summary.csv, errors.csv, stress.csv,
run.json) and the viewer files (held-out poses of every body, which carry all six DOFs and the joint centre). Every number
comes from fold models on their own test bodies (split by body); nothing is fitted here.

Each table is a DataFrame with one row per plotted value. Methods have the ids of the runner (row_A: prior plus holds).
Pooling over tissue families is exact: RMSE = sqrt(sum n rmse^2 / sum n), coverage = sum n coverage / sum n.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.paths import REPO

BANDS = ('-5..15', '15..30', '30..45', '45..60', '60..75', '75..90', '90..105')
# before/after table -> part of the dataset name before and after, and the motions both share (None: all)
TWINS = {'layout': ('_', '_strict_', ('exam', 'random')), 'cover': ('_strict_', '_covered_', None)}
BASE = ['method', 'holds', 'dof']
HELD_OUT_SPLITS = ('body_kfold', 'placement_shift')


def latest(folder: Path) -> Path:
    """The newest runner output <folder>/<hash>/ (by run.json time)."""
    runs = sorted(folder.glob('*/run.json'), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise ValueError(
            f'{folder}: no runner output (<hash>/run.json); run python -m calibrated_kabsch experiment run'
        )
    return runs[-1].parent


def run_record(folder: Path) -> dict:
    """run.json of a runner folder; refuses a split that tests bodies the models were trained on."""
    record = json.loads((folder / 'run.json').read_text())
    split = record['config']['split']['type']
    if split not in HELD_OUT_SPLITS:
        raise ValueError(
            f'{folder}: split {split!r}, the page shows test bodies of {" or ".join(HELD_OUT_SPLITS)} only'
        )
    return record


def check_dataset(folder: Path, dataset: str) -> None:
    """Refuses a run that does not include this dataset, so a page never shows results of other bodies as its own."""
    names = [Path(d).name for d in run_record(folder)['config']['datasets']]
    if dataset not in names:
        raise ValueError(f'{folder}: a run on {", ".join(names)}, the page shows {dataset}; give another run or none')


def source_line(folder: Path) -> str:
    record = run_record(folder)
    return f'{record["config"]["name"]} ({record["config_hash"][:12]})'


def pooled(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """summary.csv rows pooled over the families: by, n, rmse, coverage_68, coverage_95."""
    columns = {'n': rows['n'], 'sq': rows['n'] * rows['rmse_abs'] ** 2}
    for level in (68, 95):
        columns[f'c{level}'] = rows['n'] * rows.get(f'coverage_{level}', np.nan)
    g = rows[by].assign(**columns).groupby(by, sort=False)[list(columns)].sum(min_count=1).reset_index()
    out = g[[*by, 'n']].assign(rmse=np.sqrt(g['sq'] / g['n']))
    return out.assign(**{f'coverage_{level}': g[f'c{level}'] / g['n'] for level in (68, 95)})


def errors_rmse(errors: pd.DataFrame, by: list[str], dofs: tuple[str, ...]) -> pd.DataFrame:
    """Per-frame errors (errors.csv) -> by, dof, rmse, n; frames without an estimate left out."""
    parts = []
    for dof in dofs:
        e = errors.loc[errors[dof].notna(), [*by, dof]]
        g = e.assign(sq=e[dof] ** 2).groupby(by, sort=False)['sq'].agg(['sum', 'size']).reset_index()
        parts.append(g[by].assign(dof=dof, rmse=np.sqrt(g['sum'] / g['size']), n=g['size']))
    return pd.concat(parts, ignore_index=True)


def _bands(summary: pd.DataFrame) -> pd.DataFrame:
    return summary[summary['kind'] == 'band']


def floor_table(e0: Path, dataset: str) -> pd.DataFrame:
    """RMSE of the angle-space floor (fitted with truth: a reference, never a result): dof, rmse, n."""
    errors = pd.read_csv(e0 / 'errors.csv', usecols=['dataset', 'method', 'flexion_deg', 'varus_deg', 'ie_deg'])
    rows = errors[(errors['dataset'] == dataset) & (errors['method'] == 'oracle_angle')]
    return errors_rmse(rows, ['method'], ('flexion_deg', 'varus_deg', 'ie_deg')).drop(columns='method')


def band_table(e0: Path, dataset: str) -> pd.DataFrame:
    """RMSE per band of true knee flexion, flexion and varus."""
    rows = _bands(pd.read_csv(e0 / 'summary.csv'))
    rows = rows[(rows['dataset'] == dataset) & (rows['band'] != 'all')]
    table = pooled(rows, [*BASE, 'band'])[[*BASE, 'band', 'rmse', 'n']]
    order = table['band'].map({name: i for i, name in enumerate(BANDS)})
    return table.assign(_o=order).sort_values([*BASE, '_o']).drop(columns='_o')


def coverage_table(folder: Path) -> pd.DataFrame:
    """Share of test frames inside the 68 and 95 % predictive bands, per dataset."""
    rows = pd.read_csv(folder / 'summary.csv')
    rows = rows[(rows['kind'] == 'coverage') & (rows['sd_kind'] == 'predictive')]
    return pooled(rows, ['dataset', *BASE])[['dataset', *BASE, 'coverage_68', 'coverage_95', 'n']]


def stress_table(folder: Path) -> pd.DataFrame:
    """stress.csv: error, share of frames without an estimate and 95 % coverage per disturbance and level."""
    table = pd.read_csv(folder / 'stress.csv')
    names = {'rmse_abs': 'rmse', 'median_abs': 'median', 'p95_abs': 'p95'}
    return table.rename(columns=names).drop(columns=['n_bodies'])


def twins_table(e0: Path, which: str) -> pd.DataFrame:
    """RMSE of the datasets that are in the run before and after a change (TWINS: strict tattoo layout, skin repair)."""
    before, after, motions = TWINS[which]
    columns = ['dataset', 'motion', 'method', 'holds', 'flexion_deg', 'varus_deg', 'ie_deg']
    errors = pd.read_csv(e0 / 'errors.csv', usecols=columns)
    names = set(errors['dataset'])
    pairs = {(name.replace(after, before), name) for name in names if after in name}
    rows = errors[errors['dataset'].isin({name for pair in pairs if names.issuperset(pair) for name in pair})]
    if motions is not None:
        rows = rows[rows['motion'].isin(motions)]
    return errors_rmse(rows, ['dataset', 'method', 'holds'], ('flexion_deg', 'varus_deg', 'ie_deg'))


def shift_table(folder: Path, dataset: str, id_of: dict[str, str]) -> pd.DataFrame:
    """RMSE of prior plus holds trained on dataset and tested on other placements (split placement_shift). id_of: test
    dataset -> placement; a dataset without one is left out."""
    if (trained := run_record(folder)['config']['datasets'][0]) != dataset:
        raise ValueError(f'{folder}: priors trained on {trained}, the page shows {dataset}')
    columns = ['dataset', 'method', 'holds', 'flexion_deg', 'varus_deg', 'ie_deg']
    errors = pd.read_csv(folder / 'errors.csv', usecols=columns)
    rows = errors[(errors['method'] == 'row_A') & errors['dataset'].isin(id_of)]
    table = errors_rmse(rows, ['dataset', 'method', 'holds'], ('flexion_deg', 'varus_deg', 'ie_deg'))
    return table.assign(placement=table['dataset'].map(id_of))


def sta_off_table(folder: Path) -> pd.DataFrame:
    """RMSE with every skin artefact on and with all of them off (SKEL skinning is then the only error)."""
    columns = ['dataset', 'method', 'holds', 'flexion_deg', 'varus_deg', 'ie_deg']
    errors = pd.read_csv(folder / 'errors.csv', usecols=columns)
    return errors_rmse(errors, ['dataset', 'method', 'holds'], ('flexion_deg', 'varus_deg', 'ie_deg'))


def story_points(path: Path) -> dict:
    """The limit paragraph, the numbered findings and (if there) the note on the numbers of a findings file such as
    docs/plan/STORY.md, as HTML (only **bold** kept), and which file it is."""
    text = path.read_text()

    def section(name: str) -> str:
        m = re.search(rf'^## {re.escape(name)}\n(.*?)(?=^## |\Z)', text, re.S | re.M)
        if not m:
            raise ValueError(f'{path}: no section "## {name}"')
        return m.group(1).strip()

    def bold(s: str) -> str:
        return re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html.escape(s))

    points = re.findall(r'^\d+\. (.+)$', section('Findings so far'), re.M)
    if not points:
        raise ValueError(f'{path}: no numbered findings')
    note = bold(section('About the numbers')) if re.search(r'^## About the numbers$', text, re.M) else ''
    source = path.resolve().relative_to(REPO).as_posix() if path.resolve().is_relative_to(REPO) else path.name
    return {'limit': bold(section('The limit')), 'findings': [bold(p) for p in points], 'note': note, 'source': source}
