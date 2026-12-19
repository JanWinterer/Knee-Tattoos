"""Predictions files for the learning viewer (M8c step 7, user 2026-12-18): per test body, the bone poses of truth,
plain Kabsch, holds only and prior plus holds (row A of consistency.py) with K extra holds, for every motion.

Every body is tested in its fold (consistency.fold_split, 4 folds) with that fold's row A prior: the residual prior
on the fold's train bodies of every mix, tau and the noise scale tuned per K by inner cross-validation over those
bodies only. So every prediction is held out. knee_viz reads only these files.

Ranking (my choice, M8c step 7): per body, the improvement of row A over holds only at RANK_HOLDS extra holds,
holds only's median |flexion error| minus row A's (deg), each pooled over every frame of the body's motions, as the
per-body medians of consistency.py. Rank 1 is the largest improvement. The median body is at rank
(n + 1) // 2 (the lower one for an even n), the worst at rank n.

Files in <out>/ (poses in the camera frame of the shard, metres; angles in deg):
    <body>.npz        per motion m, keys '<m>__<name>': frames; true_flexion_deg; first_pass_flexion_deg;
                      true__FEMUR, true__TIBIA (P, 4, 4); markers (P, N, 3), NaN where missing; and per method
                      <method>__FEMUR, <method>__TIBIA (P, 4, 4), <method>__flags (P,) True where OUT_OF_FLEX_BAND,
                      <method>__flexion_err_deg, <method>__varus_err_deg (P,) estimate minus truth; methods
                      kabsch, holds_only_<K>, prior_A_<K>
    <body>.json       body_id, dataset, config_hash, label, fold, family, side, motions, holds (rank, nominal,
                      true and first-pass flexion), methods (name -> method, row, K, holds used, band), marker
                      ids and segments, T_world_cam, tau per K of the fold's row A
    ranking.csv       body_id, family, fold, holds_only_median_abs_deg, prior_A_median_abs_deg, improvement_deg,
                      rank
    predictions.json  label, dataset, config_hash, holds, rank_holds, bodies, median and worst body with ranks

Synthetic data, ASSUMED artefact amplitudes and population consistency, oracle calibration and simulator holds:
TRACKING-ONLY.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.correction.band import OUT_OF_FLEX_BAND
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.learning.consistency import (
    N_FOLDS,
    FoldData,
    dataset_record,
    load_fold_data,
    row_a_prior,
    run_label,
)
from calibrated_kabsch.learning.preview import EXTRA_HOLD_ORDER_DEG, holds_only, knee_errors, prior_plus_holds

HOLDS = (0, 1, 2, 3)  # the viewer's K selector (user, 2026-12-18)
RANK_HOLDS = 2  # default K of the ranking: row A against holds only (user, 2026-12-18; --rank-k)
METHODS = ('kabsch', 'holds_only', 'prior_A')
INDEX_JSON = 'predictions.json'
RANKING_CSV = 'ranking.csv'
ERRORS = {'flexion_err_deg': 'flexion_deg', 'varus_err_deg': 'varus_deg'}
FORMAT_VERSION = 1

logger = logging.getLogger(__name__)


def dataset_label(d: FoldData) -> str:
    """The run label of consistency, naming this one dataset and its body kind."""
    return run_label([dataset_record(d.manifest)])


def method_name(method: str, k: int | None = None) -> str:
    return method if k is None else f'{method}_{k}'


def marker_array(trial: Trial, frames: list[int], ids: list[int]) -> np.ndarray:
    """(P, N, 3) observed marker positions (camera frame, m) for these frames and ids, NaN where missing."""
    out = np.full((len(frames), len(ids), 3), np.nan)
    for p, frame in enumerate(frames):
        seen = trial.markers.get(frame, {})
        for n, marker in enumerate(ids):
            if marker in seen:
                out[p, n] = seen[marker]
    return out


def hold_record(rank: int, hold) -> dict:
    nominal = 0.0 if rank == 0 else EXTRA_HOLD_ORDER_DEG[rank - 1]
    return {
        'rank': rank,
        'nominal_deg': nominal,
        'true_flexion_deg': float(hold.true_flexion_deg),
        'first_pass_flexion_deg': float(hold.flexion_deg),
        'frames': [int(f) for f in hold.frames],
    }


def body_predictions(d: FoldData, body: str, prior, ks: tuple[int, ...]) -> tuple[dict, dict]:
    """(npz arrays, json record) of one test body with its fold's row A prior."""
    order = d.data[body].order
    ks = tuple(k for k in ks if k <= len(order) - 1)
    models = {method_name('kabsch'): (None, None)}
    for k in ks:
        label = f'{body}, reference hold and {k} extra holds'
        models[method_name('holds_only', k)] = (holds_only(order[: k + 1], f'holds only; {label}'), k)
        models[method_name('prior_A', k)] = (prior_plus_holds(prior, order[: k + 1], label=label), k)
    arrays, motions = {}, []
    for motion, t in d.targets[body].items():
        if motion == HOLDS_MOTION:
            continue
        motions.append(motion)
        trial = d.trials[body][motion]
        ids = sorted(trial.segment_map)
        true = knee_angles.decompose(inv_T(t.B_true['FEMUR']) @ t.B_true['TIBIA'], t.side)
        arrays[f'{motion}__frames'] = np.asarray(t.frames)
        arrays[f'{motion}__true_flexion_deg'] = np.asarray(true['flexion_deg'], dtype=float)
        arrays[f'{motion}__first_pass_flexion_deg'] = np.asarray(t.flexion_deg, dtype=float)
        arrays[f'{motion}__markers'] = marker_array(trial, list(t.frames), ids)
        for seg in SEGMENTS:
            arrays[f'{motion}__true__{seg}'] = t.B_true[seg]
        for name, (model, _) in models.items():
            B = dict(t.K) if model is None else model.correct(t.K, t.flexion_deg)
            errors = knee_errors(inv_T(B['FEMUR']) @ B['TIBIA'], t)
            band = None if model is None else model.band
            flagged = np.zeros(len(t.frames), bool) if band is None else band.out_of_band(t.flexion_deg)
            for seg in SEGMENTS:
                arrays[f'{motion}__{name}__{seg}'] = B[seg]
            arrays[f'{motion}__{name}__flags'] = flagged
            for key, dof in ERRORS.items():
                arrays[f'{motion}__{name}__{key}'] = np.asarray(errors[dof], dtype=float)
    first = d.trials[body][motions[0]]
    record = {
        'format_version': FORMAT_VERSION,
        'body_id': body,
        'dataset': d.manifest.name,
        'config_hash': d.manifest.config_hash,
        'label': f'{dataset_label(d)}; {d.manifest.config["label"]}',
        'fold': int(d.fold_of[body]),
        'family': d.family_of[body],
        'mix': str(d.rows.loc[d.rows['body_id'] == body, 'family'].iloc[0]),
        'side': first.side,
        'motions': motions,
        'holds': [hold_record(rank, hold) for rank, hold in enumerate(order)],
        'methods': {
            name: {
                'method': name.rsplit('_', 1)[0] if k is not None else name,
                'row': 'A' if name.startswith('prior_A') else '',
                'holds': k,
                'holds_used': [] if k is None else list(range(k + 1)),
                'band': None if model is None or model.band is None else model.band.to_dict(),
                'label': 'plain Kabsch (no correction)' if model is None else model.label,
            }
            for name, (model, k) in models.items()
        },
        'flag': OUT_OF_FLEX_BAND,
        'marker_ids': [int(m) for m in sorted(first.segment_map)],
        'marker_segments': [first.segment_map[m][0] for m in sorted(first.segment_map)],
        'T_world_cam': [float(x) for x in first.extras['T_world_cam']],
        'tattoo_vertices': [int(v) for v in first.extras['tattoo_vertices']],
        'tau_per_k': {str(k): list(prior.strength(k)) for k in sorted(prior.per_k)},
    }
    return arrays, record


def body_ranking(records: dict[str, tuple[dict, dict]], k: int = RANK_HOLDS) -> pd.DataFrame:
    """ranking.csv rows (module docstring): per body, holds only and row A median |flexion error| at k."""
    out = []
    for body, (arrays, record) in records.items():
        medians = {}
        for method in ('holds_only', 'prior_A'):
            name = method_name(method, k)
            parts = [arrays[f'{m}__{name}__flexion_err_deg'] for m in record['motions']]
            medians[method] = float(np.nanmedian(np.abs(np.concatenate(parts))))
        out.append(
            {
                'body_id': body,
                'family': record['family'],
                'fold': record['fold'],
                'holds_only_median_abs_deg': medians['holds_only'],
                'prior_A_median_abs_deg': medians['prior_A'],
                'improvement_deg': medians['holds_only'] - medians['prior_A'],
            }
        )
    table = pd.DataFrame(out).sort_values(['improvement_deg', 'body_id'], ascending=[False, True], kind='stable')
    return table.assign(rank=np.arange(1, len(table) + 1)).reset_index(drop=True)


def chosen_bodies(ranking: pd.DataFrame) -> dict:
    """The median body (rank (n + 1) // 2) and the worst (rank n), with their rank and numbers."""
    n = len(ranking)

    def pick(rank: int) -> dict:
        row = ranking[ranking['rank'] == rank].iloc[0]
        return {
            'body_id': str(row['body_id']),
            'rank': int(rank),
            'of': n,
            'family': str(row['family']),
            'improvement_deg': float(row['improvement_deg']),
            'holds_only_median_abs_deg': float(row['holds_only_median_abs_deg']),
            'prior_A_median_abs_deg': float(row['prior_A_median_abs_deg']),
        }

    return {'median': pick((n + 1) // 2), 'worst': pick(n)}


def write_predictions(
    folder: str | Path,
    out: str | Path,
    ks: tuple[int, ...] = HOLDS,
    n_folds: int = N_FOLDS,
    rank_holds: int = RANK_HOLDS,
) -> dict:
    """Write <out>/<body>.npz and .json for every body (each in its fold), ranking.csv (at rank_holds) and
    predictions.json; returns the predictions.json record."""
    if rank_holds not in ks:
        raise ValueError(f'the ranking needs K = {rank_holds} among the holds computed, {ks}')
    d = load_fold_data(Path(folder), n_folds)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    for fold in sorted(set(d.fold_of.values())):
        train = [b for b in d.bodies if d.fold_of[b] != fold]
        prior, _, _ = row_a_prior(d, train, f'{d.manifest.name}, fold {fold}', tuple(ks), n_folds)
        for body in (b for b in d.bodies if d.fold_of[b] == fold):
            arrays, record = body_predictions(d, body, prior, tuple(ks))
            np.savez_compressed(out / f'{body}.npz', **arrays)
            (out / f'{body}.json').write_text(json.dumps(record, indent=1))
            records[body] = (arrays, record)
        logger.info('%s fold %d: predictions written', d.manifest.name, fold)
    ranking = body_ranking(records, rank_holds)
    ranking.to_csv(out / RANKING_CSV, index=False)
    index = {
        'format_version': FORMAT_VERSION,
        'label': f'{dataset_label(d)}; {d.manifest.config["label"]}',
        'population_consistency': dataset_record(d.manifest)['consistency'],
        'dataset': d.manifest.name,
        'dataset_folder': str(folder),
        'config_hash': d.manifest.config_hash,
        'generator': d.manifest.config['generator'],
        'holds': [int(k) for k in ks],
        'rank_holds': int(rank_holds),
        'ranking': 'improvement of row A over holds only, median |flexion error| per body over its motions (deg)',
        'bodies': sorted(records),
        **chosen_bodies(ranking),
    }
    (out / INDEX_JSON).write_text(json.dumps(index, indent=1))
    return index
