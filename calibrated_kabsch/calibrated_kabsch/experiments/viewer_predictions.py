"""The files the explorer page reads: per body the bone poses of truth, plain Kabsch, holds only and prior plus holds with
K extra holds, on every motion.

Every body is tested in its fold (evaluate.py), so every prediction is held out. knee_viz reads only these files.

Ranking: per body, how much prior plus holds improves on holds only with RANK_HOLDS extra holds, in median |flexion
error| (deg) over every frame of the body's motions. Rank 1 improves most. The page opens on the median body, rank
(n + 1) // 2, and offers the worst, rank n.

Files in <out>/ (poses in the camera frame of the shard, metres; angles in deg):
    <body>.npz        per motion m, keys '<m>__<name>': frames; true_flexion_deg; first_pass_flexion_deg; status (P,)
                      the estimator's status; rms_mm__FEMUR, rms_mm__TIBIA (P,) fit residual;
                      true__FEMUR, true__TIBIA (P, 4, 4); markers (P, N, 3), NaN where missing; and per method
                      <method>__FEMUR, <method>__TIBIA (P, 4, 4), <method>__flags (P,) True where OUT_OF_FLEX_BAND,
                      <method>__flexion_err_deg, <method>__varus_err_deg (P,) estimate minus truth, and with holds
                      <method>__flexion_sd_deg, <method>__varus_sd_deg (P,) predictive sd; methods kabsch, holds_only_<K>, prior_A_<K>.
                      For a fit with fewer tattoos (the page makes it): the holds shard as '<holds motion>__frames',
                      __markers and __true__<SEG>, and calibration__P0 (N, 3), calibration__<SEG> (4, 4): the tattoo
                      positions and the bone frame of the reference hold
    <body>.json       body_id, dataset, config_hash, label, fold, family, side, motions, holds (rank, nominal,
                      true and first-pass flexion, frames of the holds shard), methods (name -> method, row, K, holds
                      used, band), marker
                      ids and segments, T_world_cam, tau per K of the fold's row A
    ranking.csv       body_id, family, fold, holds_only_median_abs_deg, prior_A_median_abs_deg, improvement_deg,
                      rank
    predictions.json  label, dataset, config (as generated), config_hash, holds, rank_holds, bodies, median and worst
                      body with ranks
    priors.npz, .json the fitted priors, one per fold and K (prior_record, prior_arrays)

With the hip (hip_folder, learning/folds.add_hip) also: the motion with the hip moved on its own, for every method; the
methods holds_hip_<K> and prior_hip_<K>; in <body>.npz the arrays of the second holds shard, as those of the first; in
<body>.json extra_motions and hip_holds (knee, hip, shard and frames of each hold); in predictions.json hip (the second
dataset); in the priors the entries 'hip_<K>', whose band is {knee, hip}. The ranking and everything else stay as without.

Saved names: prior_A is prior plus holds (method id row_A). Synthetic data, ASSUMED artefact amplitudes and population
consistency, oracle calibration and simulator holds: TRACKING-ONLY.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core.correction.band import OUT_OF_FLEX_BAND
from calibrated_kabsch.core.correction.hip import KneeHipBand
from calibrated_kabsch.core.correction.residual import is_zero
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.dataset import HIP_HOLDS_MOTION, HIP_MOTION, HOLDS_MOTION
from calibrated_kabsch.data.holds import reference_calibration
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.experiments.evaluate import BodyResult, FoldResult, evaluate, kfold
from calibrated_kabsch.learning.folds import HOLDS, N_FOLDS, FoldData, add_hip, load_fold_data
from calibrated_kabsch.learning.holds import EXTRA_HOLD_ORDER_DEG, HoldObservation
from calibrated_kabsch.learning.labels import dataset_label, dataset_record
from calibrated_kabsch.learning.targets import Targets

RANK_HOLDS = 2  # K of the ranking
SAVED_AS = {'kabsch': 'kabsch', 'holds_only': 'holds_only', 'row_A': 'prior_A'}  # method id -> name in the files
WITH_HIP = ('holds_hip', 'prior_hip')  # method ids, saved under the same names
INDEX_JSON = 'predictions.json'
RANKING_CSV = 'ranking.csv'
PRIORS = 'priors'  # .npz and .json
ERRORS = {'flexion_err_deg': 'flexion_deg', 'varus_err_deg': 'varus_deg'}
SDS = {'flexion_sd_deg': 'flexion_deg', 'varus_sd_deg': 'varus_deg'}
FORMAT_VERSION = 3

logger = logging.getLogger(__name__)


def marker_array(trial: Trial, frames: list[int], ids: list[int]) -> np.ndarray:
    """(P, N, 3) observed marker positions (camera frame, m) for these frames and ids, NaN where missing."""
    out = np.full((len(frames), len(ids), 3), np.nan)
    for p, frame in enumerate(frames):
        seen = trial.markers.get(frame, {})
        for n, marker in enumerate(ids):
            if marker in seen:
                out[p, n] = seen[marker]
    return out


def saved_runs(result: BodyResult) -> dict[str, tuple[str, int]]:
    """Name in the files -> (method id, K): Kabsch, then holds only and prior plus holds for each K, then with the hip."""
    per_k = {f'{SAVED_AS[m]}_{k}': (m, k) for k in result.body.ks for m in SAVED_AS if m != 'kabsch'}
    hip = {f'{m}_{e.holds}': (m, e.holds) for m in WITH_HIP for e in result.estimates.get(m, [])}
    return {'kabsch': ('kabsch', 0), **per_k, **hip}


def body_arrays(result: BodyResult, trials: dict[str, Trial]) -> dict[str, np.ndarray]:
    """The npz arrays of one test body."""
    runs = {name: result.of(*run) for name, run in saved_runs(result).items()}
    arrays = {}
    for motion, t in result.body.targets.items():
        arrays[f'{motion}__frames'] = np.asarray(t.frames)
        arrays[f'{motion}__true_flexion_deg'] = t.true_angles['flexion_deg']
        arrays[f'{motion}__first_pass_flexion_deg'] = np.asarray(t.flexion_deg, dtype=float)
        arrays[f'{motion}__status'] = np.asarray(t.status)
        arrays[f'{motion}__markers'] = marker_array(trials[motion], t.frames, sorted(trials[motion].segment_map))
        for seg in SEGMENTS:
            arrays[f'{motion}__true__{seg}'] = t.B_true[seg]
            arrays[f'{motion}__rms_mm__{seg}'] = t.rms_mm[seg]
        for name, by_motion in runs.items():
            e = by_motion[motion]
            for seg in SEGMENTS:
                arrays[f'{motion}__{name}__{seg}'] = e.bones[seg]
            arrays[f'{motion}__{name}__flags'] = e.out_of_band
            for key, dof in ERRORS.items():
                arrays[f'{motion}__{name}__{key}'] = np.asarray(e.errors[dof], dtype=float)
            for key, dof in SDS.items():
                if dof in e.predictive_sd:
                    arrays[f'{motion}__{name}__{key}'] = e.predictive_sd[dof]
    return arrays


def holds_arrays(motion: str, trial: Trial, holds: Targets) -> dict[str, np.ndarray]:
    """The tattoos and true bones of a holds shard (module docstring)."""
    return {
        **{f'{motion}__true__{seg}': holds.B_true[seg] for seg in SEGMENTS},
        f'{motion}__frames': np.asarray(holds.frames),
        f'{motion}__markers': marker_array(trial, holds.frames, sorted(trial.segment_map)),
    }


def calibration_arrays(trial: Trial, holds: Targets) -> dict[str, np.ndarray]:
    """What the calibration of a body is made from: its holds shard and the reference hold (module docstring)."""
    ids = sorted(trial.segment_map)
    calibration = reference_calibration(trial)
    P0 = np.full((len(ids), 3), np.nan)
    arrays = {}
    for seg in SEGMENTS:
        positions, bone = calibration.reference(seg)
        arrays[f'calibration__{seg}'] = bone
        for marker, xyz in positions.items():
            P0[ids.index(marker)] = xyz
    return arrays | {'calibration__P0': P0} | holds_arrays(HOLDS_MOTION, trial, holds)


def prior_arrays(fold: FoldResult) -> dict[str, np.ndarray]:
    """The residual priors of a fold as the holds update them (tau and noise scale applied), per K: '<K>__mean'
    (2, 6 p), '<K>__cov' (2, 6 p, 6 p), '<K>__noise' (2, 6, 6), femur then tibia (core/correction/model.py)."""
    out = {}
    for method, prefix in (('row_A', ''), ('prior_hip', 'hip_')):
        if method not in fold.fitted:
            continue
        prior, noise = fold.fitted[method]
        for k in noise.ks:
            model = prior.model(k)
            for name, part in (('mean', model.mean), ('cov', model.cov), ('noise', model.noise)):
                out[f'{prefix}{k}__{name}'] = np.stack([part[seg] for seg in SEGMENTS])
    return out


def prior_record(fold: FoldResult) -> dict:
    """The rest of a fold's priors, per K: the flexion band of the prior (None where its strength is 0, which is holds
    only) and the noise variances (deg^2) of the predictive sd, per method and DOF."""

    def intervals(band):
        if isinstance(band, KneeHipBand):
            return {'knee': intervals(band.knee), 'hip': intervals(band.hip)}
        return [list(i) for i in band.intervals]

    out = {}
    for method, holds, prefix in (('row_A', 'holds_only', ''), ('prior_hip', 'holds_hip', 'hip_')):
        if method not in fold.fitted:
            continue
        prior, noise = fold.fitted[method]
        noises = {method: noise, holds: fold.fitted[holds]}
        for k in noise.ks:
            out[f'{prefix}{k}'] = {
                'band': None if is_zero(prior.strength(k)[0]) else intervals(prior.models[k].band),
                'noise_var': {m: {dof: v.tolist() for dof, v in n.var[k].items()} for m, n in noises.items()},
            }
    return out


def write_priors(out: Path, folds: dict[int, tuple[dict, dict]], basis: dict, edges_deg: tuple[float, ...]) -> None:
    """priors.npz ('<fold>__' before the names of prior_arrays) and priors.json."""
    np.savez_compressed(
        out / f'{PRIORS}.npz', **{f'{f}__{name}': a for f, (arrays, _) in folds.items() for name, a in arrays.items()}
    )
    record = {
        'basis': basis,
        'noise_edges_deg': [float(e) for e in edges_deg],
        'folds': {str(f): record for f, (_, record) in folds.items()},
    }
    (out / f'{PRIORS}.json').write_text(json.dumps(record))


def hold_record(rank: int, hold: HoldObservation) -> dict:
    return {
        'rank': rank,
        'nominal_deg': 0.0 if rank == 0 else EXTRA_HOLD_ORDER_DEG[rank - 1],
        'true_flexion_deg': float(hold.true_flexion_deg),
        'first_pass_flexion_deg': float(hold.flexion_deg),
        'frames': [int(f) for f in hold.frames],
    }


def hip_hold_record(hold: HoldObservation) -> dict:
    return {
        'knee_deg': float(hold.true_flexion_deg),
        'hip_deg': float(hold.true_hip_deg),
        'motion': hold.motion,
        'frames': [int(f) for f in hold.frames],
    }


def method_record(result: BodyResult, method: str, k: int) -> dict:
    """What the page says about one saved method."""
    if method == 'kabsch':
        return {
            'method': 'kabsch',
            'row': '',
            'holds': None,
            'holds_used': [],
            'band': None,
            'label': 'plain Kabsch (no correction)',
        }
    label = f'{result.body.body_id}, reference hold and {k} extra holds'
    return {
        'method': SAVED_AS.get(method, method),
        'row': 'A' if method == 'row_A' else '',
        'holds': k,
        'holds_used': list(range(k + 1)),
        'band': next(iter(result.of(method, k).values())).band.to_dict(),
        'label': f'holds only; {label}' if method.startswith('holds') else label,
    }


def body_record(fold: FoldResult, result: BodyResult) -> dict:
    """The JSON of one test body."""
    d, body = fold.fold.test_data, result.body
    motions = [m for m in body.targets if m != HIP_MOTION]
    hip = (
        {'extra_motions': [HIP_MOTION], 'hip_holds': [hip_hold_record(h) for h in body.hip_order]} if d.with_hip else {}
    )
    first = d.trials[body.body_id][motions[0]]
    ids = sorted(first.segment_map)
    prior, _ = fold.fitted['row_A']
    return {
        'format_version': FORMAT_VERSION,
        'body_id': body.body_id,
        'dataset': d.manifest.name,
        'config_hash': d.manifest.config_hash,
        'label': dataset_label(d.manifest),
        'fold': int(d.fold_of[body.body_id]),
        'family': body.family,
        'mix': str(d.rows.loc[d.rows['body_id'] == body.body_id, 'family'].iloc[0]),
        'side': first.side,
        'motions': motions,
        'holds': [hold_record(rank, hold) for rank, hold in enumerate(body.order)],
        'methods': {name: method_record(result, *run) for name, run in saved_runs(result).items()},
        'flag': OUT_OF_FLEX_BAND,
        'marker_ids': [int(m) for m in ids],
        'marker_segments': [first.segment_map[m][0] for m in ids],
        'T_world_cam': [float(x) for x in first.extras['T_world_cam']],
        'tattoo_vertices': [int(v) for v in first.extras['tattoo_vertices']],
        'tau_per_k': {str(k): list(prior.strength(k)) for k in sorted(prior.per_k)},
        **hip,
    }


def body_ranking(records: dict[str, tuple[dict, dict]], k: int = RANK_HOLDS) -> pd.DataFrame:
    """ranking.csv rows (module docstring): per body, the median |flexion error| of both methods at k."""
    out = []
    for body, (arrays, record) in records.items():
        medians = {}
        for method in ('holds_only', 'prior_A'):
            parts = [arrays[f'{m}__{method}_{k}__flexion_err_deg'] for m in record['motions']]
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


def hip_record(d: FoldData) -> dict:
    """The second dataset, for predictions.json."""
    if d.with_hip is None:
        return {}
    manifest = d.with_hip.manifest
    return {'hip': {'dataset': manifest.name, 'config_hash': manifest.config_hash, 'config': manifest.config}}


def write_predictions(
    folder: str | Path,
    out: str | Path,
    ks: tuple[int, ...] = HOLDS,
    n_folds: int = N_FOLDS,
    rank_holds: int = RANK_HOLDS,
    hip_folder: str | Path | None = None,
) -> dict:
    """Write <out>/<body>.npz and .json for every body, ranking.csv (at rank_holds) and predictions.json; returns the
    predictions.json record. hip_folder: the dataset with the hip moved on its own (module docstring)."""
    if rank_holds not in ks:
        raise ValueError(f'the ranking needs K = {rank_holds} among the holds computed, {ks}')
    d = load_fold_data(folder, n_folds)
    if hip_folder is not None:
        d = add_hip(d, hip_folder)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records, priors = {}, {}
    for fold in evaluate(kfold(d, ks, n_folds), [*SAVED_AS, *(WITH_HIP if d.with_hip else ())]):
        number = int(d.fold_of[fold.fold.test_bodies[0]])
        priors[number] = prior_arrays(fold), prior_record(fold)
        edges = fold.fitted['row_A'][1].edges_deg
        for result in fold.bodies:
            body = result.body.body_id
            trials = (d.with_hip or d).trials[body]
            arrays, record = body_arrays(result, trials), body_record(fold, result)
            arrays |= calibration_arrays(d.trials[body][HOLDS_MOTION], d.targets[body][HOLDS_MOTION])
            if d.with_hip:
                varied = d.with_hip.targets[body][HIP_HOLDS_MOTION]
                arrays |= holds_arrays(HIP_HOLDS_MOTION, trials[HIP_HOLDS_MOTION], varied)
            np.savez_compressed(out / f'{body}.npz', **arrays)
            (out / f'{body}.json').write_text(json.dumps(record, indent=1))
            records[body] = (arrays, record)
    write_priors(out, priors, d.basis.to_dict(), edges)
    ranking = body_ranking(records, rank_holds)
    ranking.to_csv(out / RANKING_CSV, index=False)
    index = {
        'format_version': FORMAT_VERSION,
        'label': dataset_label(d.manifest),
        'population_consistency': dataset_record(d.manifest)['consistency'],
        'dataset': d.manifest.name,
        'dataset_folder': str(folder),
        'config_hash': d.manifest.config_hash,
        'generator': d.manifest.config['generator'],
        'config': d.manifest.config,
        'holds': [int(k) for k in ks],
        'rank_holds': int(rank_holds),
        'ranking': 'improvement of row A over holds only, median |flexion error| per body over its motions (deg)',
        'bodies': sorted(records),
        **chosen_bodies(ranking),
        **hip_record(d),
    }
    (out / INDEX_JSON).write_text(json.dumps(index, indent=1))
    return index
