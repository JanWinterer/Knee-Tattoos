"""The experiment runner: one config, every split and method, one output folder.

run(config) writes outputs/experiments/<name>/<config_hash>/:
    errors.csv   per frame: dataset (the test dataset), train_dataset, generator, consistency, family, fold, body_id,
                 motion, method, holds, frame, flags, first_pass_flexion_deg, the errors flexion_deg, varus_deg, ie_deg
                 (deg), true_flexion_deg, sd_* (posterior sd) and psd_* (predictive sd) of flexion and varus
    table.csv    median, p95 and RMSE of |error| per train and test dataset, family, method, K and DOF
    summary.csv  per knee-angle band, change errors at matched flexion, coverage of the bands (summary.py)
    table.md     both tables to read, with the policy per DOF and the bodies short of a K (report.py)
    run.json     config, config_hash, labels, datasets, folds with every fit record, bodies short of a K
With a stress key (stress.py) the three CSV files are replaced by stress.csv and stress_bodies.csv (stress_tables.py).
CSV floats have full precision: read them with pd.read_csv(..., float_precision='round_trip').

dry_run(config): the checks, the datasets found or missing (with the command that generates a missing one), the folds
and the holds each dataset has by design; nothing is fitted.
Synthetic data, ASSUMED artefact amplitudes, oracle reference-hold calibration and simulator holds: TRACKING-ONLY.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core.correction.calibration import POLICY
from calibrated_kabsch.data import dataset, io
from calibrated_kabsch.experiments import splits, stress_tables
from calibrated_kabsch.experiments.config import ExperimentConfig
from calibrated_kabsch.experiments.evaluate import FoldResult, as_recorded, evaluate, make_folds
from calibrated_kabsch.experiments.features import FEATURE_SETS
from calibrated_kabsch.experiments.methods import METHODS
from calibrated_kabsch.experiments.methods.oracle_floor import CALIB_ORACLE
from calibrated_kabsch.experiments.report import markdown, results_table, summary_markdown
from calibrated_kabsch.experiments.stress import stressed_bodies
from calibrated_kabsch.experiments.summary import summary
from calibrated_kabsch.learning.folds import load_fold_data
from calibrated_kabsch.learning.holds import EXTRA_HOLD_ORDER_DEG, HOLD_MATCH_DEG
from calibrated_kabsch.learning.labels import dataset_record, run_label
from calibrated_kabsch.paths import DATASET_CONFIGS, EXPERIMENTS

FILES = ('errors.csv', 'table.csv', 'summary.csv', 'table.md', 'run.json')
STRESS_FILES = ('stress.csv', 'stress_bodies.csv', 'table.md', 'run.json')
LABELS = ('SYNTHETIC', 'ASSUMED artefact amplitudes', 'TRACKING-ONLY')


def assignments(config: ExperimentConfig, rows: dict[str, pd.DataFrame]) -> list[splits.Assignment]:
    """The folds of the config's split, from each dataset's manifest rows (name -> rows)."""
    s, names = config.split, config.datasets
    if s.type == 'body_kfold':
        return [a for n in names for a in splits.body_kfold(n, rows[n], s.n_folds, config.seed)]
    if s.type == 'leave_family_out':
        return [a for n in names for a in splits.leave_family_out(n, rows[n])]
    if s.type == 'placement_shift':
        return splits.placement_shift(names, rows, s.n_folds, config.seed)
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
        folder = dataset.find_dataset(name)
        config_file = DATASET_CONFIGS / f'{name}.json'
        record = {'name': name, 'folder': None if folder is None else str(folder)}
        if folder is not None:
            manifest = dataset.read_manifest(folder)
            found[name] = manifest.shards
            hold_angles = manifest.config.get('hold_flexions_deg')
            record['bodies'] = int(manifest.shards['body_id'].nunique())
        elif config_file.exists():
            hold_angles = io.read_config(config_file).get('hold_flexions_deg')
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


def fold_errors(result: FoldResult, test: dict) -> pd.DataFrame:
    """Per-frame errors of a fold's test bodies, after the columns that say where they come from (test: the
    dataset_record of the test dataset)."""
    parts = []
    for r in result.bodies:
        table = r.table()
        source = {
            'dataset': test['name'],
            'train_dataset': result.fold.train_data.manifest.name,
            'generator': test['generator'],
            'consistency': test['consistency'],
            'family': r.body.family,
            'fold': result.fold.name,
            'body_id': r.body.body_id,
        }
        parts.append(pd.concat([pd.DataFrame(source, index=table.index), table], axis=1))
    return pd.concat(parts, ignore_index=True)


def bodies_short_of_k(result: FoldResult) -> list[dict]:
    """The test bodies with fewer extra holds than an asked K, and the K they miss."""
    return [
        {
            'dataset': result.fold.test_data.manifest.name,
            'body_id': r.body.body_id,
            'extra_holds': r.body.extra_holds,
            'ks_missing': [k for k in result.fold.ks if k not in r.body.ks],
            **r.body.tags,
        }
        for r in result.bodies
        if r.body.ks != result.fold.ks
    ]


def fold_record(result: FoldResult) -> dict:
    fold = result.fold
    return {
        'name': fold.name,
        'train_dataset': fold.train_data.manifest.name,
        'train_bodies': fold.train_bodies,
        'test_dataset': fold.test_data.manifest.name,
        'test_bodies': fold.test_bodies,
        'fits': {name: record for name, record in result.records.items() if record},
    }


def versions_to_test(config: ExperimentConfig, data: dict, workers: int | None):
    """What evaluate() tests: each body as recorded, or under every condition of the stress test."""
    if config.stress is None:
        return as_recorded
    (d,) = data.values()
    bodies = stressed_bodies(d, config.stress, tuple(config.ks), config.seed, workers)
    return lambda fold, body_id: bodies[body_id]


def run(
    config: ExperimentConfig,
    root: str | Path = EXPERIMENTS,
    command: str = '',
    git: dict | None = None,
    workers: int | None = None,
) -> Path:
    """Run the config and write its files (FILES or STRESS_FILES) to <root>/<name>/<config_hash>/; returns that folder.
    workers: processes for the disturbed bodies of a stress test (None: chosen from the cores)."""
    start = time.time()
    folders = {name: dataset.find_dataset(name) for name in config.datasets}
    missing = [n for n, f in folders.items() if f is None]
    if missing:
        raise FileNotFoundError(
            f'datasets not found: {missing} (experiment dry-run names the configs that generate them)'
        )
    data = {n: load_fold_data(f, config.split.n_folds) for n, f in folders.items()}
    records = {d.manifest.name: dataset_record(d.manifest) for d in data.values()}
    folds = make_folds(
        assignments(config, {n: d.rows for n, d in data.items()}), data, tuple(config.ks), config.split.n_folds
    )
    parts, fold_records, short = [], [], []
    for result in evaluate(folds, config.methods, versions_to_test(config, data, workers)):
        if config.stress is None:
            parts.append(fold_errors(result, records[result.fold.test_data.manifest.name]))
        else:
            parts.append(stress_tables.frame_errors(result))
        fold_records.append(fold_record(result))
        short += bodies_short_of_k(result)
    errors = pd.concat(parts, ignore_index=True)
    methods = [METHODS[m] for m in config.methods]
    record = {
        'label': run_label(list(records.values())),
        'labels': [
            *LABELS,
            *([stress_tables.STRESS_LABEL] if config.stress else []),
            *([CALIB_ORACLE + ' (oracle_floor row)'] if any(m.oracle for m in methods) else []),
        ],
        'config': config.to_dict(),
        'config_hash': config.config_hash,
        'config_file': config.source,
        'methods': {m.name: m.label for m in methods},
        'feature_set': {'name': config.feature_set, 'label': FEATURE_SETS[config.feature_set].label},
        'policy': POLICY,
        'datasets': [
            {
                **records[d.manifest.name],
                'folder': str(folders[n]),
                'config_hash': d.manifest.config_hash,
                'dataset_label': d.manifest.config['label'],
            }
            for n, d in data.items()
        ],
        'folds': fold_records,
        'bodies_short_of_k': short,
        'command': command,
        **(git or {}),
        'wall_s': round(time.time() - start, 1),
        'files': list(FILES if config.stress is None else STRESS_FILES),
    }
    out = Path(root) / config.name / config.config_hash
    out.mkdir(parents=True, exist_ok=True)
    if config.stress is None:
        table = results_table(errors, config)
        summ = summary(errors).assign(feature_set=config.feature_set, config_hash=config.config_hash)
        files = {'errors.csv': errors, 'table.csv': table, 'summary.csv': summ}
        text = markdown(table, record) + summary_markdown(summ, record)
    else:
        table = stress_tables.stress_table(errors, config.stress)
        files = {
            'stress.csv': table,
            'stress_bodies.csv': stress_tables.stress_table(errors, config.stress, by_body=True),
        }
        text = stress_tables.markdown(table, record)
    for name, content in files.items():
        content.to_csv(out / name, index=False)
    (out / 'table.md').write_text(text)
    (out / 'run.json').write_text(json.dumps(record, indent=2, default=_plain) + '\n')
    return out
