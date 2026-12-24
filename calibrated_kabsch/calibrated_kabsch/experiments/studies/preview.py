"""Preview study: what the correction looks like on one test body. The spline prior as fitted on the dataset's train
bodies (tag body:train), updated by K holds, next to holds only and plain Kabsch. python -m knee_viz preview draws it.

Names in the files: prior_<K> is the prior after the reference hold and K extra holds, holds_only_<K> the straight
lines between the same holds. A K above a body's extra holds is left out.

Files in <out>/<body_id>/ (SI units unless a name ends in _deg or _mm):
    preview.json   labels, dataset, body, basis, fit summary, holds and their order, methods
    curves.csv     segment, curve, flexion_deg, rx_rad .. tz_m: prior_mean, prior_sd (the population prior,
                   between bodies, no hold), prior_<K>_mean, prior_<K>_sd, holds_only_<K>_mean for K = curve_holds
    targets.csv    the body's targets on its motion shards: segment, motion, frame, flexion_deg, rx_rad .. tz_m
    holds.csv      segment, hold, rank (0: the reference hold, k: the k-th extra hold), flexion_deg,
                   true_flexion_deg, rx_rad .. tz_m
    errors.csv     motion, method, holds, frame, time_s, status, flags ('' or OUT_OF_FLEX_BAND),
                   first_pass_flexion_deg, true_flexion_deg, error per DOF (deg, mm; flexion_deg is the error)
    summary.csv    motion, method, holds, dof, median_abs, p95_abs, n_frames (flagged frames included),
                   median_abs_in_band, p95_abs_in_band, n_in_band (flagged frames excluded), n_flagged

Synthetic data, ASSUMED artefact amplitudes, oracle calibration and simulator holds: TRACKING-ONLY.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.correction.band import flags
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.evaluation.error_table import error_table
from calibrated_kabsch.experiments.evaluate import BodyResult, evaluate
from calibrated_kabsch.experiments.methods import EvalBody, Fold
from calibrated_kabsch.learning.folds import N_FOLDS, load_fold_data
from calibrated_kabsch.learning.holds import (
    CURVE_HOLDS,
    EXTRA_HOLD_ORDER_DEG,
    Correction,
    Prior,
    holds_only,
    prior_plus_holds,
)
from calibrated_kabsch.learning.labels import SLICE_LABEL
from calibrated_kabsch.learning.targets import ok_rows
from calibrated_kabsch.paths import PREVIEW_JSON

COLUMNS = ('rx_rad', 'ry_rad', 'rz_rad', 'tx_m', 'ty_m', 'tz_m')  # the twist components, as targets.COMPONENTS
HOLDS = (0, 1, 3, 5)  # default K
FLEXION_GRID_DEG = np.arange(0.0, 121.0, 1.0)
PRIOR = 'prior_spline_untuned'
METHODS = ('kabsch', PRIOR, 'holds_only')
SUMMARY_COLUMNS = [
    'motion',
    'method',
    'holds',
    'dof',
    'median_abs',
    'p95_abs',
    'n_frames',
    'median_abs_in_band',
    'p95_abs_in_band',
    'n_in_band',
    'n_flagged',
]


def saved_runs(body: EvalBody) -> dict[str, tuple[str, int]]:
    """Name in the files -> (method id, K)."""
    per_k = {f'{name}_{k}': (m, k) for k in body.ks for name, m in (('prior', PRIOR), ('holds_only', 'holds_only'))}
    return {'kabsch': ('kabsch', 0), **per_k}


def twist_frame(segment: str, y: np.ndarray, **columns) -> pd.DataFrame:
    """Rows of (P, 6) twists with their columns named COLUMNS, after the given leading columns."""
    frame = pd.DataFrame({'segment': segment, **columns})
    return pd.concat([frame, pd.DataFrame(np.asarray(y).reshape(-1, 6), columns=list(COLUMNS))], axis=1)


def curve_rows(models: dict[str, Correction]) -> pd.DataFrame:
    """curves.csv: the mean (and the between-body SD where it is a Gaussian) of each model on the grid."""
    parts = []
    for seg in SEGMENTS:
        for name, model in models.items():
            mean, cov = model.predict(seg, FLEXION_GRID_DEG)
            parts.append(twist_frame(seg, mean, curve=f'{name}_mean', flexion_deg=FLEXION_GRID_DEG))
            if not name.startswith('holds_only'):
                sd = np.sqrt(np.clip(np.diagonal(cov, axis1=1, axis2=2), 0.0, None))
                parts.append(twist_frame(seg, sd, curve=f'{name}_sd', flexion_deg=FLEXION_GRID_DEG))
    return pd.concat(parts, ignore_index=True)


def curve_models(prior: Prior, body: EvalBody) -> dict[str, Correction]:
    """The curves drawn: the prior alone, and prior + K and holds only at K = CURVE_HOLDS (or all the body has)."""
    k = min(CURVE_HOLDS, body.extra_holds)
    holds = body.order[: k + 1]
    return {
        'prior': prior,
        f'prior_{k}': prior_plus_holds(prior, holds, f'{prior.label}; the reference hold and {k} extra holds'),
        f'holds_only_{k}': holds_only(holds, f'holds only: the reference hold and {k} extra holds'),
    }


def error_rows(result: BodyResult, trials: dict[str, Trial]) -> pd.DataFrame:
    """errors.csv of one body."""
    parts = []
    for motion, t in result.body.targets.items():
        for name, (method, holds) in saved_runs(result.body).items():
            e = result.of(method, holds)[motion]
            columns = {
                'motion': motion,
                'method': name,
                'holds': holds,
                'frame': t.frames,
                'time_s': [trials[motion].time_s(f) for f in t.frames],
                'status': t.status,
                'flags': flags(e.out_of_band),
                'first_pass_flexion_deg': t.flexion_deg,
                'true_flexion_deg': t.true_angles['flexion_deg'],
            }
            parts.append(pd.DataFrame({**columns, **e.errors}))
    return pd.concat(parts, ignore_index=True)


def target_rows(body: EvalBody) -> pd.DataFrame:
    """targets.csv of one body: its usable frames."""
    parts = []
    for motion, t in body.targets.items():
        keep = ok_rows(t)
        frames = np.asarray(t.frames)[keep]
        for seg in SEGMENTS:
            parts.append(twist_frame(seg, t.y[seg][keep], motion=motion, frame=frames, flexion_deg=t.flexion_deg[keep]))
    return pd.concat(parts, ignore_index=True)


def hold_rows(body: EvalBody) -> pd.DataFrame:
    """holds.csv of one body, in the order the holds are used."""
    columns = {
        'hold': [h.index for h in body.order],
        'rank': list(range(len(body.order))),
        'flexion_deg': [h.flexion_deg for h in body.order],
        'true_flexion_deg': [h.true_flexion_deg for h in body.order],
    }
    return pd.concat(
        [twist_frame(seg, [h.y[seg] for h in body.order], **columns) for seg in SEGMENTS], ignore_index=True
    )


def summary_rows(errors: pd.DataFrame) -> pd.DataFrame:
    """summary.csv from error_rows."""
    return error_table(errors, ['motion', 'method', 'holds'], knee_angles.DOF)[SUMMARY_COLUMNS]


def train_body_ids(rows: pd.DataFrame) -> list[str]:
    """Bodies tagged body:train in the manifest (M7 split tags)."""
    tagged = rows['split_tags'].str.split(';').apply(lambda tags: 'body:train' in tags)
    return sorted(rows.loc[tagged, 'body_id'].unique())


def run_preview(
    folder: str | Path,
    body_ids: list[str],
    out: str | Path,
    holds_k: tuple[int, ...] = HOLDS,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
) -> list[Path]:
    """Fit on the train bodies of the dataset folder, then write <out>/<body_id>/ for each test body."""
    folder, out = Path(folder), Path(out)
    rows = dataset.read_manifest(folder).shards
    train = train_body_ids(rows)
    for body_id in body_ids:
        if body_id in train:
            raise ValueError(f'{body_id} is a train body of {folder.name}; preview a test body (body:test)')
        if body_id not in set(rows['body_id']):
            raise ValueError(f'{folder}: no body {body_id!r} in the manifest')
    ks = tuple(sorted(set(holds_k)))
    if ks[0] < 0:
        raise ValueError(f'K counts extra holds and cannot be negative: {list(holds_k)}')
    d = load_fold_data(folder, bodies=[*train, *body_ids])
    (fold,) = evaluate([Fold('train bodies', d, train, d, list(body_ids), ks, N_FOLDS)], METHODS)
    written = []
    for result in fold.bodies:
        body = result.body
        errors = error_rows(result, d.trials[body.body_id])
        curves = curve_models(fold.fitted[PRIOR], body)
        tables = {
            'curves': curve_rows(curves),
            'targets': target_rows(body),
            'holds': hold_rows(body),
            'errors': errors,
            'summary': summary_rows(errors),
        }
        body_out = out / body.body_id
        body_out.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(body_out / f'{name}.csv', index=False)
        runs = saved_runs(body)
        bands = {name: next(iter(result.of(*run).values())).band for name, run in runs.items()}
        meta = {
            'label': f'{d.manifest.config["label"]}; {SLICE_LABEL}',
            'dataset': d.manifest.name,
            'dataset_folder': str(folder),
            'body_id': body.body_id,
            'family': rows.loc[rows['body_id'] == body.body_id, 'family'].iloc[0],
            'git_commit': git_commit,
            'git_dirty': git_dirty,
            'basis': d.basis.to_dict(),
            'fit': {**fold.records[PRIOR], 'targets': 'tracked points, calibrated on the holds shard'},
            'holds': [
                {
                    'index': h.index,
                    'rank': rank,
                    'frames': [h.frames[0], h.frames[-1]],
                    'flexion_deg': h.flexion_deg,
                    'true_flexion_deg': h.true_flexion_deg,
                }
                for rank, h in enumerate(body.order)
            ],
            'extra_hold_order_deg': list(EXTRA_HOLD_ORDER_DEG),
            'holds_k': list(body.ks),
            'holds_k_asked': list(holds_k),
            'curve_holds': min(CURVE_HOLDS, body.extra_holds),
            'methods': list(runs),
            'bands': {name: None if band is None else band.to_dict() for name, band in bands.items()},
            'files': [f'{name}.csv' for name in tables],
        }
        (body_out / PREVIEW_JSON).write_text(json.dumps(meta, indent=2) + '\n')
        written.append(body_out)
    return written
