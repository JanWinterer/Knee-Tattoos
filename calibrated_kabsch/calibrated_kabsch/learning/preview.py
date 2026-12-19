"""The learning slice (M8b): fit the correction on a dataset's train bodies, fine-tune it on K holds of a test
body, apply it offline to that body's motion shards, and write the numbers that knee_viz preview draws.

Per body, every shard gets its targets (targets.py) on the tracked points, calibrated on the body's holds
shard (its reference hold); the feature is the first-pass flexion (features.py). A hold is a frame group of
the holds shard (Trial.calib_poses); its observation is the mean target and flexion over its frames (a
simulator hold measures the true bone pose).

Holds (user, 2026-12-18; MASTER_PLAN 5.5): every method gets the reference hold (index 0, where the calibration
was made) for free; K counts the extra holds, added in the fixed order EXTRA_HOLD_ORDER_DEG. hold_order finds
each by its true flexion (the nominal angles are in the dataset config, which learning does not read).

Methods, applied offline (the estimator does not change): kabsch (plain), prior_<K> (posterior after the
reference hold and K extra holds; prior_0 is the prior with the reference hold only), holds_only_<K> (the
same holds, piecewise linear between them in se(3) log coordinates, edge value outside: no population;
core/correction/piecewise.py, user 2026-12-18).

Flexion band (core/correction/band.py, MASTER_PLAN 4.7): each fitted method holds its edge value outside the
flexion range it was fitted on (prior: the train rows; holds only: the holds used, the reference hold among
them; prior + holds: both), and its frames there carry the flag OUT_OF_FLEX_BAND. Plain Kabsch has no
correction and no flag.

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
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.correction.band import flags
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.model import CorrectionModel
from calibrated_kabsch.core.correction.piecewise import PiecewiseLinearCorrection
from calibrated_kabsch.core.correction.posterior import fine_tune
from calibrated_kabsch.core.correction.residual import ResidualCorrection, ResidualPrior
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.dataset import HOLDS_MOTION, SHARDS_DIR
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.learning.fit_population import RIDGE, BodyRows, fit_population
from calibrated_kabsch.learning.targets import Targets, trial_targets
from calibrated_kabsch.paths import PREVIEW_JSON

COLUMNS = ('rx_rad', 'ry_rad', 'rz_rad', 'tx_m', 'ty_m', 'tz_m')  # the twist components, as targets.COMPONENTS
HOLDS = (0, 1, 3, 5)  # K extra holds asked for; capped at the extra holds a body has
CURVE_HOLDS = 3
EXTRA_HOLD_ORDER_DEG = (90.0, 30.0, 60.0, 110.0, 15.0)  # user, 2026-12-18, fixed before any result
HOLD_MATCH_DEG = 2.5  # a hold is the one at a named angle when its true flexion is this close
FLEXION_GRID_DEG = np.arange(0.0, 121.0, 1.0)
SLICE_LABEL = (
    'oracle reference-hold calibration and simulator holds (true bone poses): TRACKING-ONLY; '
    'learning slice M8b (feature: first-pass flexion only)'
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HoldObservation:
    """One hold: its index in the holds shard (0 = the reference hold), frames, mean first-pass and true
    flexion (deg) and mean target per segment (6,)."""

    index: int
    frames: list[int]
    flexion_deg: float
    true_flexion_deg: float
    y: dict[str, np.ndarray]


def body_trials(folder: Path, rows: pd.DataFrame, body_id: str) -> dict[str, Trial]:
    """motion -> Trial of every shard of one body."""
    mine = rows[rows['body_id'] == body_id]
    if mine.empty:
        raise ValueError(f'{folder}: no body {body_id!r} in the manifest')
    return {
        row.motion: dataset.trial_from_shard(dataset.read_shard(folder / SHARDS_DIR / row.file))
        for row in mine.itertuples()
    }


def body_targets(trials: dict[str, Trial]) -> dict[str, Targets]:
    """motion -> targets on the tracked points, every shard calibrated on the holds shard's reference hold."""
    holds = trials[HOLDS_MOTION]
    return {motion: trial_targets(trial, calibration_trial=holds) for motion, trial in trials.items()}


def ok_rows(targets: Targets) -> np.ndarray:
    """(P,) True where the frame was fitted and its flexion and targets are finite."""
    finite = np.isfinite(targets.flexion_deg)
    for seg in SEGMENTS:
        finite &= np.isfinite(targets.y[seg]).all(axis=1)
    return finite & np.array([s == 'OK' for s in targets.status])


def training_rows(body_id: str, targets: dict[str, Targets]) -> BodyRows:
    """Every usable frame of every shard of a body, the holds shard included."""
    keep = {motion: ok_rows(t) for motion, t in targets.items()}
    return BodyRows(
        body_id=body_id,
        flexion_deg=np.concatenate([t.flexion_deg[keep[m]] for m, t in targets.items()]),
        y={seg: np.concatenate([t.y[seg][keep[m]] for m, t in targets.items()]) for seg in SEGMENTS},
    )


def hold_observations(holds: Trial, targets: Targets) -> list[HoldObservation]:
    """The mean target and flexion of each hold over its usable frames; a hold without one is left out."""
    keep = ok_rows(targets)
    row_of = {frame: i for i, frame in enumerate(targets.frames)}
    true_flexion = knee_angles.decompose(inv_T(targets.B_true['FEMUR']) @ targets.B_true['TIBIA'], targets.side)[
        'flexion_deg'
    ]
    out = []
    for index, frames in enumerate(holds.calib_poses or []):
        rows = [row_of[f] for f in frames if keep[row_of[f]]]
        if not rows:
            logger.warning('%s: hold %d has no usable frame', holds.name, index)
            continue
        y = {seg: targets.y[seg][rows].mean(axis=0) for seg in SEGMENTS}
        flexion, true = float(targets.flexion_deg[rows].mean()), float(np.mean(np.asarray(true_flexion)[rows]))
        out.append(HoldObservation(index, list(frames), flexion, true, y))
    return out


def hold_order(
    holds: list[HoldObservation], order_deg: tuple[float, ...] = EXTRA_HOLD_ORDER_DEG
) -> list[HoldObservation]:
    """The reference hold (index 0) first, then the extra holds in the order of order_deg, each the hold whose
    true flexion is within HOLD_MATCH_DEG of the angle. An angle without a hold is skipped; a hold at no named
    angle is left out (logged)."""
    reference = [h for h in holds if h.index == 0]
    if not reference:
        raise ValueError('no usable reference hold (index 0): every method needs it')
    extra = []
    for angle in order_deg:
        near = [h for h in holds if h.index != 0 and abs(h.true_flexion_deg - angle) <= HOLD_MATCH_DEG]
        if len(near) > 1:
            raise ValueError(f'holds {[h.index for h in near]} are all within {HOLD_MATCH_DEG} deg of {angle} deg')
        extra += near
    used = {h.index for h in reference + extra}
    left = [h.index for h in holds if h.index not in used]
    if left:
        logger.warning('holds %s are at no angle of %s deg: left out', left, list(order_deg))
    return reference + extra


def tuned(model: CorrectionModel, holds: list[HoldObservation], label: str) -> CorrectionModel:
    """fine_tune on these holds."""
    flexion = [h.flexion_deg for h in holds]
    y = {seg: np.array([h.y[seg] for h in holds]).reshape(len(holds), 6) for seg in SEGMENTS}
    return fine_tune(model, flexion, y, label=label)


def prior_plus_holds(
    prior: CorrectionModel | ResidualPrior, holds: list[HoldObservation], label: str
) -> CorrectionModel | ResidualCorrection:
    """Prior + these holds (the reference hold first): the spline posterior (tuned) or, for a residual prior, the
    line through the holds plus the residual posterior (core/correction/residual.py)."""
    if isinstance(prior, ResidualPrior):
        y = {seg: np.array([h.y[seg] for h in holds]).reshape(len(holds), 6) for seg in SEGMENTS}
        return prior.posterior([h.flexion_deg for h in holds], y, label=label)
    return tuned(prior, holds, label)


def holds_only(holds: list[HoldObservation], label: str) -> PiecewiseLinearCorrection:
    """Piecewise linear between these holds (user, 2026-12-18)."""
    y = {seg: np.array([h.y[seg] for h in holds]).reshape(len(holds), 6) for seg in SEGMENTS}
    return PiecewiseLinearCorrection.from_holds([h.flexion_deg for h in holds], y, label)


def knee_errors(T_FT: np.ndarray, targets: Targets) -> dict[str, np.ndarray]:
    """Estimated minus true value of each DOF (deg, mm) per frame."""
    T_true = inv_T(targets.B_true['FEMUR']) @ targets.B_true['TIBIA']
    est, true = knee_angles.decompose(T_FT, targets.side), knee_angles.decompose(T_true, targets.side)
    return {dof: np.asarray(est[dof]) - np.asarray(true[dof]) for dof in knee_angles.DOF}


def corrected_knee(
    model: CorrectionModel | PiecewiseLinearCorrection | ResidualCorrection, targets: Targets
) -> np.ndarray:
    """(P, 4, 4) knee pose from the corrected bone poses K @ se3_exp(prediction at the first-pass flexion)."""
    B = model.correct(targets.K, targets.flexion_deg)
    return inv_T(B['FEMUR']) @ B['TIBIA']


def twist_frame(segment: str, y: np.ndarray, **columns) -> pd.DataFrame:
    """Rows of (P, 6) twists with their columns named COLUMNS, after the given leading columns."""
    frame = pd.DataFrame({'segment': segment, **columns})
    return pd.concat([frame, pd.DataFrame(np.asarray(y).reshape(-1, 6), columns=list(COLUMNS))], axis=1)


def curve_rows(models: dict[str, CorrectionModel | PiecewiseLinearCorrection | ResidualCorrection]) -> pd.DataFrame:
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


def abs_stats(values: np.ndarray) -> tuple[float, float, int]:
    """Median and 95th percentile of |values| over the finite ones, and their count."""
    values = np.abs(values[np.isfinite(values)])
    if not len(values):
        return np.nan, np.nan, 0
    return float(np.median(values)), float(np.percentile(values, 95)), len(values)


def summary_rows(errors: pd.DataFrame) -> pd.DataFrame:
    """Median and 95th percentile of the absolute error per motion, method and DOF (usable frames only), with
    the flagged frames included and excluded."""
    rows = []
    for (motion, method, holds), part in errors.groupby(['motion', 'method', 'holds'], sort=False):
        flagged = part['flags'].to_numpy() != ''
        for dof in knee_angles.DOF:
            values = part[dof].to_numpy()
            median, p95, n = abs_stats(values)
            median_in, p95_in, n_in = abs_stats(values[~flagged])
            rows.append(
                {
                    'motion': motion,
                    'method': method,
                    'holds': holds,
                    'dof': dof,
                    'median_abs': median,
                    'p95_abs': p95,
                    'n_frames': n,
                    'median_abs_in_band': median_in,
                    'p95_abs_in_band': p95_in,
                    'n_in_band': n_in,
                    'n_flagged': n - n_in,
                }
            )
    return pd.DataFrame(rows)


def preview_body(
    prior: CorrectionModel | ResidualPrior,
    trials: dict[str, Trial],
    holds_k: tuple[int, ...] = HOLDS,
    curve_holds: int = CURVE_HOLDS,
    targets: dict[str, Targets] | None = None,
) -> dict:
    """Every table of one test body (module docstring), plus its holds in order and the methods run. prior: a
    spline prior or a residual prior (prior_plus_holds; its curves.csv has no prior_mean row). targets:
    body_targets(trials) when the caller has them already."""
    if any(k < 0 for k in (*holds_k, curve_holds)):
        raise ValueError(f'K counts extra holds and cannot be negative: {list(holds_k)}, curve {curve_holds}')
    targets = body_targets(trials) if targets is None else targets
    order = hold_order(hold_observations(trials[HOLDS_MOTION], targets[HOLDS_MOTION]))
    extra = len(order) - 1
    ks = sorted({min(k, extra) for k in holds_k})
    curve_k = min(curve_holds, extra)
    fitted = {  # K -> (prior + K, holds only), on the reference hold and K extra holds; curve_k fitted anyway
        k: (
            prior_plus_holds(prior, order[: k + 1], f'{prior.label}; the reference hold and {k} extra holds'),
            holds_only(order[: k + 1], f'holds only, piecewise linear: the reference hold and {k} extra holds'),
        )
        for k in sorted({*ks, curve_k})
    }
    methods = {'kabsch': (None, 0)}  # name -> (model, extra holds)
    for k in ks:
        methods[f'prior_{k}'], methods[f'holds_only_{k}'] = (fitted[k][0], k), (fitted[k][1], k)
    error_parts, target_parts = [], []
    for motion, t in targets.items():
        if motion == HOLDS_MOTION:
            continue
        trial = trials[motion]
        T_true = inv_T(t.B_true['FEMUR']) @ t.B_true['TIBIA']
        base = {
            'motion': motion,
            'frame': t.frames,
            'time_s': [trial.time_s(f) for f in t.frames],
            'status': t.status,
            'true_flexion_deg': knee_angles.decompose(T_true, t.side)['flexion_deg'],
        }
        for name, (model, holds) in methods.items():
            T_FT = t.T_FT if model is None else corrected_knee(model, t)
            out = model is not None and model.band is not None
            frame_flags = flags(model.band.out_of_band(t.flexion_deg) if out else np.zeros(len(t.frames), bool))
            columns = {'method': name, 'holds': holds, 'flags': frame_flags, 'first_pass_flexion_deg': t.flexion_deg}
            error_parts.append(pd.DataFrame({**base, **columns, **knee_errors(T_FT, t)}))
        keep = ok_rows(t)
        frames = np.asarray(t.frames)[keep]
        for seg in SEGMENTS:
            target_parts.append(
                twist_frame(seg, t.y[seg][keep], motion=motion, frame=frames, flexion_deg=t.flexion_deg[keep])
            )
    errors = pd.concat(error_parts, ignore_index=True)
    leading = [
        'motion',
        'method',
        'holds',
        'frame',
        'time_s',
        'status',
        'flags',
        'first_pass_flexion_deg',
        'true_flexion_deg',
    ]
    errors = errors[[*leading, *knee_angles.DOF]]
    hold_parts = [
        twist_frame(
            seg,
            [h.y[seg] for h in order],
            hold=[h.index for h in order],
            rank=list(range(len(order))),
            flexion_deg=[h.flexion_deg for h in order],
            true_flexion_deg=[h.true_flexion_deg for h in order],
        )
        for seg in SEGMENTS
    ]
    curve_models = {'prior': prior} if isinstance(prior, CorrectionModel) else {}
    curve_models[f'prior_{curve_k}'], curve_models[f'holds_only_{curve_k}'] = fitted[curve_k]
    return {
        'errors': errors,
        'summary': summary_rows(errors),
        'targets': pd.concat(target_parts, ignore_index=True),
        'holds': pd.concat(hold_parts, ignore_index=True),
        'curves': curve_rows(curve_models),
        'order': order,
        'ks': ks,
        'curve_holds': curve_k,
        'methods': list(methods),
        'bands': {
            name: model.band.to_dict() if model is not None and model.band else None
            for name, (model, _) in methods.items()
        },
    }


def train_body_ids(rows: pd.DataFrame) -> list[str]:
    """Bodies tagged body:train in the manifest (M7 split tags)."""
    tagged = rows['split_tags'].str.split(';').apply(lambda tags: 'body:train' in tags)
    return sorted(rows.loc[tagged, 'body_id'].unique())


def run_preview(
    folder: str | Path,
    body_ids: list[str],
    out: str | Path,
    holds_k: tuple[int, ...] = HOLDS,
    curve_holds: int = CURVE_HOLDS,
    ridge: float = RIDGE,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
) -> list[Path]:
    """Fit on the train bodies of the dataset folder, then write <out>/<body_id>/ for each test body."""
    folder, out = Path(folder), Path(out)
    manifest = dataset.read_manifest(folder)
    rows = manifest.shards
    train = train_body_ids(rows)
    for body_id in body_ids:
        if body_id in train:
            raise ValueError(f'{body_id} is a train body of {folder.name}; preview a test body (body:test)')
        if body_id not in set(rows['body_id']):
            raise ValueError(f'{folder}: no body {body_id!r} in the manifest')
    logger.info('targets of %d train bodies', len(train))
    bodies = [training_rows(b, body_targets(body_trials(folder, rows, b))) for b in train]
    basis = FlexionBasis()
    prior, info = fit_population(bodies, basis, ridge, label=f'prior: {len(train)} train bodies of {manifest.name}')
    label = f'{manifest.config["label"]}; {SLICE_LABEL}'
    written = []
    for body_id in body_ids:
        trials = body_trials(folder, rows, body_id)
        tables = preview_body(prior, trials, holds_k, curve_holds)
        body_out = out / body_id
        body_out.mkdir(parents=True, exist_ok=True)
        for name in ('curves', 'targets', 'holds', 'errors', 'summary'):
            tables[name].to_csv(body_out / f'{name}.csv', index=False)
        family = rows.loc[rows['body_id'] == body_id, 'family'].iloc[0]
        meta = {
            'label': label,
            'dataset': manifest.name,
            'dataset_folder': str(folder),
            'body_id': body_id,
            'family': family,
            'git_commit': git_commit,
            'git_dirty': git_dirty,
            'basis': basis.to_dict(),
            'fit': {**info, 'train_bodies': train, 'targets': 'tracked points, calibrated on the holds shard'},
            'holds': [
                {
                    'index': h.index,
                    'rank': rank,
                    'frames': [h.frames[0], h.frames[-1]],
                    'flexion_deg': h.flexion_deg,
                    'true_flexion_deg': h.true_flexion_deg,
                }
                for rank, h in enumerate(tables['order'])
            ],
            'extra_hold_order_deg': list(EXTRA_HOLD_ORDER_DEG),
            'holds_k': tables['ks'],
            'holds_k_asked': list(holds_k),
            'curve_holds': tables['curve_holds'],
            'methods': tables['methods'],
            'bands': tables['bands'],
            'files': ['curves.csv', 'targets.csv', 'holds.csv', 'errors.csv', 'summary.csv'],
        }
        (body_out / PREVIEW_JSON).write_text(json.dumps(meta, indent=2) + '\n')
        written.append(body_out)
    return written
