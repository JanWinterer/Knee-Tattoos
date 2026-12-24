"""Runs the consistency study: the evaluation loop on every dataset, then the tables, verdicts and table.md."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.experiments.evaluate import FoldResult, evaluate, kfold
from calibrated_kabsch.experiments.studies.consistency.report import markdown
from calibrated_kabsch.experiments.studies.consistency.tables import (
    KEYS,
    MAIN_FAMILY,
    MARGIN,
    ORACLE,
    ROW_METHODS,
    ROWS,
    TABLE_ROWS,
    WIN_SHARE,
    edge_counts,
    first_clear,
    holds_saved_rows,
    per_body_rows,
    plain,
    sanity,
    table_rows,
    tau_rows,
    verdict_rows,
)
from calibrated_kabsch.learning.folds import HOLDS, N_FOLDS, SPLIT_SEED, load_fold_data
from calibrated_kabsch.learning.holds import EXTRA_HOLD_ORDER_DEG
from calibrated_kabsch.learning.labels import dataset_record, explicit_consistency, run_label
from calibrated_kabsch.learning.targets import DOFS
from calibrated_kabsch.learning.tuning import NOISE_GRID, TAU_GRID, TUNE_HOLDS
from calibrated_kabsch.paths import CONSISTENCY_JSON, DATASETS

STUDY_METHODS = ('kabsch', 'holds_only', ORACLE, *ROW_METHODS.values())
DATASET_NAMES = tuple(f'{base}_{c}' for base in ('skel_pop32', 'standin_pop64') for c in ('c00', 'c05', 'c09'))
DEFAULT_DATASETS = tuple(DATASETS / name for name in DATASET_NAMES)
FILES = (
    'errors.csv',
    'per_body.csv',
    'table.csv',
    'verdicts.csv',
    'kabsch_verdicts.csv',
    'holds_saved.csv',
    'tau.csv',
    'table.md',
    CONSISTENCY_JSON,
)


def body_rows(table: pd.DataFrame) -> pd.DataFrame:
    """A BodyResult.table with each prior's method id split into method 'prior_holds' and its row."""
    row_of = {method: row for row, method in ROW_METHODS.items()}
    row = table['method'].map(row_of).fillna('')
    out = table.assign(method=np.where(row != '', 'prior_holds', table['method']), row=row)
    return out[['motion', 'method', 'row', 'holds', 'frame', 'flags', 'first_pass_flexion_deg', *DOFS]]


def fold_record(index: int, result: FoldResult) -> dict:
    """The fits and tuning records of one fold, by row."""
    a, b, spline = (dict(result.records[ROW_METHODS[row]]) for row in ('A', 'B', 'A-spline'))
    return {
        'fold': index,
        'test_bodies': result.fold.test_bodies,
        'fits': {
            'A-spline': {k: v for k, v in spline.items() if k != 'tuning'},
            'A': {k: a[k] for k in ('train_bodies', 'per_k')},
            'B': {family: {k: r[k] for k in ('train_bodies', 'per_k')} for family, r in b.items()},
        },
        'tuning': {
            'A-spline': spline['tuning'],
            'A': a['tuning'],
            'B': {family: r['tuning'] for family, r in b.items()},
        },
    }


def dataset_errors(folder: str | Path, ks: tuple[int, ...]) -> tuple[pd.DataFrame, dict]:
    """Per-frame errors of every body of one dataset, each tested in its fold, and the dataset's record."""
    d = load_fold_data(folder)
    record = dataset_record(d.manifest)
    parts, folds = [], []
    for index, result in enumerate(evaluate(kfold(d, ks), STUDY_METHODS)):
        for r in result.bodies:
            source = {**record, 'dataset': record['name'], 'family': r.body.family, 'fold': index}
            parts.append(body_rows(r.table()).assign(**source, body_id=r.body.body_id))
        folds.append(fold_record(index, result))
    columns = ['motion', 'method', 'row', 'holds', 'frame', 'flags', 'first_pass_flexion_deg', *DOFS]
    errors = pd.concat(parts, ignore_index=True)[[*KEYS, 'family', 'fold', 'body_id', *columns]]
    return errors, {
        **record,
        'folder': str(folder),
        'label': d.manifest.config['label'],
        'consistency_explicit': explicit_consistency(d.manifest.name),
        'config_hash': d.manifest.config_hash,
        'folds': folds,
    }


def run_consistency(
    folders: list[str | Path],
    out: str | Path,
    ks: tuple[int, ...] = HOLDS,
    family: str = MAIN_FAMILY,
    command: str = '',
    git_commit: str | None = None,
    git_dirty: bool | None = None,
) -> Path:
    """Write every file of the module docstring to out for the given dataset folders; family gets the
    sanity row and the first clear wins."""
    out = Path(out)
    parts, records = [], []
    for folder in folders:
        errors, record = dataset_errors(Path(folder), tuple(ks))
        parts.append(errors)
        records.append(record)
    errors = pd.concat(parts, ignore_index=True)
    families = sorted(errors['family'].unique())
    if family not in families:
        raise ValueError(f'no body of the family {family!r}; the datasets have {families}')
    table, per_body = table_rows(errors), per_body_rows(errors)
    verdicts = verdict_rows(table, per_body)
    pooled = errors.assign(family='all')
    kabsch = verdict_rows(table_rows(pooled), per_body_rows(pooled), reference='kabsch')
    taus = tau_rows(records)
    saved = holds_saved_rows(table)
    record = {
        'label': run_label(records),
        'family': family,
        'families': [family, *(f for f in families if f != family)],
        'holds_k_asked': list(ks),
        'extra_hold_order_deg': list(EXTRA_HOLD_ORDER_DEG),
        'rows': ROWS,
        'rule': {'median_ratio_at_most': MARGIN, 'p95': 'not larger than holds only', 'win_share_at_least': WIN_SHARE},
        'prior_strength': {
            'tau_grid': list(TAU_GRID),
            'noise_grid': list(NOISE_GRID),
            'holds_k': list(TUNE_HOLDS),
            'objective': 'mean over K of median |flexion error| + median |varus error|, deg, pooled',
        },
        'split': {'folds': N_FOLDS, 'seed': SPLIT_SEED, 'stratified_by': 'mix', 'every_body_tested_once': True},
        'table_rows': list(TABLE_ROWS),
        'grid_edges': edge_counts(taus),
        'command': command,
        'git_commit': git_commit,
        'git_dirty': git_dirty,
        'datasets': records,
        'sanity': sanity(verdicts, [r['name'] for r in records if r['consistency_explicit'] == 0.0], family),
        'first_clear': first_clear(verdicts, family),
        'files': list(FILES),
    }
    out.mkdir(parents=True, exist_ok=True)
    errors.to_csv(out / 'errors.csv', index=False)
    per_body.to_csv(out / 'per_body.csv', index=False)
    table.to_csv(out / 'table.csv', index=False)
    verdicts.to_csv(out / 'verdicts.csv', index=False)
    kabsch.to_csv(out / 'kabsch_verdicts.csv', index=False)
    taus.to_csv(out / 'tau.csv', index=False)
    saved.to_csv(out / 'holds_saved.csv', index=False)
    (out / 'table.md').write_text(markdown(table, verdicts, record, taus, kabsch, saved))
    (out / CONSISTENCY_JSON).write_text(json.dumps(record, indent=2, default=plain) + '\n')
    return out
