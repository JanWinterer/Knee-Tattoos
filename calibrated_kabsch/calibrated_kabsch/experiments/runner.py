"""The experiment runner (M12): one config, every split and method, one output folder.

run(config) writes outputs/experiments/<name>/<config_hash>/:
    errors.csv  per frame: dataset (the test dataset), train_dataset, generator, consistency, family, fold, body_id,
                motion, method, holds, frame, flags, first_pass_flexion_deg, flexion_deg, varus_deg (deg)
    table.csv   consistency.table_rows per train and test dataset, family, method, K and DOF (median, p95 and RMSE
                of |error|, all frames and in band, n_frames, n_flagged), plus n_bodies, feature_set, config_hash
    table.md    median / p95 / RMSE for flexion and varus, the council flags and policy, the bodies short of a K
    run.json    config, config_hash, labels, datasets, folds with every fit record, bodies short of a K
Methods run per fold in the config's order; per test body every method in that order, so within a method and K
the frames are pooled fold by fold, body by body, motion by motion, as in M8c (the RMSE sums in that order).
CSV floats are written with full precision: read them with pd.read_csv(..., float_precision='round_trip') to get
the exact values back (the default parser can be one bit off).
dry_run(config): the checks, the datasets found or missing (with the config that generates a missing one), the
folds, the nominal holds against the asked K; nothing is fitted.
Synthetic data, ASSUMED artefact amplitudes, oracle reference-hold calibration and simulator holds: TRACKING-ONLY.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core.correction.calibration import POLICY
from calibrated_kabsch.data import dataset
from calibrated_kabsch.evaluation import angle_bands
from calibrated_kabsch.evaluation.change import MATCH_TOL_DEG
from calibrated_kabsch.experiments import splits
from calibrated_kabsch.experiments.config import ExperimentConfig
from calibrated_kabsch.experiments.features import FEATURE_SETS
from calibrated_kabsch.experiments.methods import METHODS
from calibrated_kabsch.experiments.methods.base import Fold, eval_body
from calibrated_kabsch.experiments.summary import ALL_BANDS, CHANGE_DOFS, summary
from calibrated_kabsch.learning.consistency import (
    GROUP,
    FoldData,
    dataset_record,
    load_fold_data,
    run_label,
    table_rows,
)
from calibrated_kabsch.learning.oracle_floor import CALIB_ORACLE
from calibrated_kabsch.learning.preview import EXTRA_HOLD_ORDER_DEG, HOLD_MATCH_DEG
from calibrated_kabsch.paths import DATASET_CONFIGS, DATASETS, EXPERIMENTS

logger = logging.getLogger(__name__)

FILES = ('errors.csv', 'table.csv', 'summary.csv', 'table.md', 'run.json')
ERROR_KEYS = ['dataset', 'train_dataset', 'generator', 'consistency', 'family', 'fold', 'body_id']
LABELS = ('SYNTHETIC', 'ASSUMED artefact amplitudes', 'TRACKING-ONLY')


def resolve(name: str) -> Path | None:
    """A dataset folder, or the folder of that name under paths.DATASETS; None if neither holds a dataset."""
    for folder in (Path(name), DATASETS / name):
        if (folder / 'dataset.json').exists():
            return folder
    return None


def assignments(config: ExperimentConfig, rows: dict[str, pd.DataFrame]) -> list[splits.Assignment]:
    """The folds of the config's split, from each dataset's manifest rows (name -> rows)."""
    s, names = config.split, config.datasets
    if s.type == 'body_kfold':
        return [a for n in names for a in splits.body_kfold(n, rows[n], s.n_folds, config.seed)]
    if s.type == 'leave_family_out':
        return [a for n in names for a in splits.leave_family_out(n, rows[n])]
    train, test = names
    if s.type == 'cross_body_model':
        return splits.cross_body_model(train, rows[train], test, rows[test])
    return splits.amplitude_shift(train, rows[train], test, rows[test], s.n_folds, config.seed)


def nominal_extra_holds(hold_flexions_deg) -> int:
    """Extra holds a body of this dataset config reaches by design: hold angles at an angle of the extra-hold order."""
    angles = [float(a) for a in hold_flexions_deg or []]
    return sum(any(abs(a - x) <= HOLD_MATCH_DEG for a in angles) for x in EXTRA_HOLD_ORDER_DEG)


def dry_run(config: ExperimentConfig) -> dict:
    """Everything the run would do, nothing fitted: {'ok', 'problems', 'datasets', 'folds', 'lines'}."""
    problems, found, records = [], {}, []
    for name in config.datasets:
        folder = resolve(name)
        config_file = DATASET_CONFIGS / f'{name}.json'
        record = {'name': name, 'folder': None if folder is None else str(folder)}
        if folder is not None:
            manifest = dataset.read_manifest(folder)
            found[name] = manifest.shards
            hold_angles = manifest.config.get('hold_flexions_deg')
            record['bodies'] = int(manifest.shards['body_id'].nunique())
        elif config_file.exists():
            hold_angles = json.loads(config_file.read_text()).get('hold_flexions_deg')
            record['generate'] = (
                f'python -m calibrated_kabsch generate --config {config_file.relative_to(DATASET_CONFIGS.parents[1])}'
            )
        else:
            hold_angles = None
            problems.append(f'{name}: no dataset and no config {config_file}')
        if hold_angles is not None:
            record['nominal_extra_holds'] = nominal_extra_holds(hold_angles)
            if record['nominal_extra_holds'] < max(config.ks):
                problems.append(
                    f'{name}: {record["nominal_extra_holds"]} extra holds by design, K up to {max(config.ks)} asked'
                )
        records.append(record)
    folds = []
    if len(found) == len(config.datasets):
        try:
            folds = [
                {
                    'name': a.name,
                    'train': a.train_dataset,
                    'n_train': len(a.train_bodies),
                    'test': a.test_dataset,
                    'n_test': len(a.test_bodies),
                }
                for a in assignments(config, found)
            ]
        except ValueError as error:
            problems.append(str(error))
    lines = [
        f'{config.name} ({config.config_hash[:12]}): split {config.split.type}, K {config.ks}, '
        f'methods {config.methods}, features {config.feature_set}, seed {config.seed}'
    ]
    for r in records:
        where = r['folder'] or f'missing; {r.get("generate", "no config")}'
        lines.append(f'  dataset {r["name"]}: {where}; nominal extra holds {r.get("nominal_extra_holds", "?")}')
    lines += [f'  {f["name"]}: train {f["n_train"]} of {f["train"]}, test {f["n_test"]} of {f["test"]}' for f in folds]
    lines += [f'  PROBLEM {p}' for p in problems]
    return {'ok': not problems, 'problems': problems, 'datasets': records, 'folds': folds, 'lines': lines}


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'not JSON: {type(value).__name__}')


def run(config: ExperimentConfig, root: str | Path = EXPERIMENTS, command: str = '', git: dict | None = None) -> Path:
    """Run the config and write FILES to <root>/<name>/<config_hash>/; returns that folder."""
    start = time.time()
    folders = {name: resolve(name) for name in config.datasets}
    missing = [n for n, f in folders.items() if f is None]
    if missing:
        raise FileNotFoundError(f'datasets not found: {missing} (dry-run names the configs that generate them)')
    data: dict[str, FoldData] = {n: load_fold_data(f, config.split.n_folds) for n, f in folders.items()}
    records = {n: dataset_record(d.manifest) for n, d in data.items()}
    named = {n: d.manifest.name for n, d in data.items()}  # config entry (name or folder) -> dataset name
    ks, methods = tuple(config.ks), [METHODS[m] for m in config.methods]
    parts, folds, short = [], [], []
    for a in assignments(config, {n: d.rows for n, d in data.items()}):
        tag = f'{named[a.train_dataset]}, {a.name}'
        fold = Fold(
            a.name,
            data[a.train_dataset],
            a.train_bodies,
            data[a.test_dataset],
            a.test_bodies,
            config.split.n_folds,
            ks,
            config.feature_set,
            tag,
        )
        logger.info('%s: %s, %d train and %d test bodies', config.name, a.name, len(a.train_bodies), len(a.test_bodies))
        fitted = {m.name: m.fit(fold) for m in methods}
        test = records[a.test_dataset]
        for body in a.test_bodies:
            b = eval_body(fold.test_data, body, ks)
            if b.ks != ks:
                short.append(
                    {
                        'dataset': named[a.test_dataset],
                        'body_id': body,
                        'extra_holds': b.extra_holds,
                        'ks_missing': [k for k in ks if k not in b.ks],
                    }
                )
            meta = {
                'dataset': named[a.test_dataset],
                'train_dataset': named[a.train_dataset],
                'generator': test['generator'],
                'consistency': test['consistency'],
                'family': b.family,
                'fold': a.name,
                'body_id': body,
            }
            parts += [m.errors(fitted[m.name][0], b).assign(**meta) for m in methods]
        folds.append(
            {
                'name': a.name,
                'train_dataset': named[a.train_dataset],
                'train_bodies': a.train_bodies,
                'test_dataset': named[a.test_dataset],
                'test_bodies': a.test_bodies,
                'fits': {name: record for name, (_, record) in fitted.items() if record},
            }
        )
    errors = pd.concat(parts, ignore_index=True)
    errors = errors[[*ERROR_KEYS, *(c for c in errors.columns if c not in ERROR_KEYS and c != 'row')]]
    table = results_table(errors, config)
    summ = summary(errors).assign(feature_set=config.feature_set, config_hash=config.config_hash)
    out = Path(root) / config.name / config.config_hash
    out.mkdir(parents=True, exist_ok=True)
    datasets = [
        {
            **records[n],
            'folder': str(folders[n]),
            'config_hash': data[n].manifest.config_hash,
            'dataset_label': data[n].manifest.config['label'],
        }
        for n in config.datasets
    ]
    labels = [*LABELS, *([CALIB_ORACLE + ' (oracle_floor row)'] if any(m.oracle for m in methods) else [])]
    record = {
        'label': run_label(list(records.values())),
        'labels': labels,
        'config': config.to_dict(),
        'config_hash': config.config_hash,
        'config_file': config.source,
        'methods': {m.name: m.label for m in methods},
        'feature_set': {'name': config.feature_set, 'label': FEATURE_SETS[config.feature_set].label},
        'policy': POLICY,
        'datasets': datasets,
        'folds': folds,
        'bodies_short_of_k': short,
        'command': command,
        **(git or {}),
        'wall_s': round(time.time() - start, 1),
        'files': list(FILES),
    }
    errors.to_csv(out / 'errors.csv', index=False)
    table.to_csv(out / 'table.csv', index=False)
    summ.to_csv(out / 'summary.csv', index=False)
    (out / 'table.md').write_text(markdown(table, record) + summary_markdown(summ, record))
    (out / 'run.json').write_text(json.dumps(record, indent=2, default=_plain) + '\n')
    return out


def results_table(errors: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    """consistency.table_rows per train dataset, with n_bodies, the feature set and the config hash."""
    parts = []
    for train, part in errors.groupby('train_dataset', sort=False):
        part = part.assign(row='')
        rows = table_rows(part)
        bodies = part.groupby(GROUP, sort=False)['body_id'].nunique().rename('n_bodies').reset_index()
        parts.append(rows.merge(bodies, on=GROUP, how='left').assign(train_dataset=train))
    table = pd.concat(parts, ignore_index=True).drop(columns='row')
    lead = ['dataset', 'train_dataset']
    table = table[[*lead, *(c for c in table.columns if c not in lead)]]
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
