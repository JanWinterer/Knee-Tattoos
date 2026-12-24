"""Fit the learned correction on training bodies: the tuned priors, and the model the estimator loads.

The main method is a residual prior on straight lines through the holds, fitted on the training bodies of every skin
family, with tau and the noise scale per K and per DOF from inner cross-validation (tuning.py) and the frame-level
noise of its predictive sd (noise.py). fit_model saves exactly the prior the experiments test: fold None trains on
every body of the dataset (the model to deploy), fold f on the bodies outside test fold f.

Synthetic data, ASSUMED artefact amplitudes, oracle calibration and simulator holds: TRACKING-ONLY.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from calibrated_kabsch.core.correction.model import CorrectionModel
from calibrated_kabsch.core.correction.noise import PredictiveNoise
from calibrated_kabsch.core.correction.residual import ResidualPrior
from calibrated_kabsch.core.correction.store import HIGH_RESIDUAL_PERCENTILE, LABELS, FittedCorrection
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.learning.fit_population import RIDGE
from calibrated_kabsch.learning.folds import HOLDS, N_FOLDS, SPLIT_SEED, FoldData, fold_split, load_fold_data
from calibrated_kabsch.learning.holds import CURVE_HOLDS, EXTRA_HOLD_ORDER_DEG
from calibrated_kabsch.learning.labels import dataset_label, dataset_record
from calibrated_kabsch.learning.noise import prior_noise
from calibrated_kabsch.learning.targets import Targets
from calibrated_kabsch.learning.tuning import NOISE_GRID, TAU_GRID, tune_prior, tune_prior_per_k
from calibrated_kabsch.paths import DATASETS

logger = logging.getLogger(__name__)

METHOD = 'row A: residual prior on straight lines through the holds, all families, tau per K and DOF (M8c)'
ALL_FAMILIES_LABEL = 'residual prior, all families, tau per K and DOF'


@dataclass(frozen=True)
class TunedPrior:
    """A prior scaled by its tuned tau and noise scale, the summary of its population fit and the tuning record."""

    prior: CorrectionModel | ResidualPrior
    fit_info: dict
    tuning: dict


def tune_holds(ks: tuple[int, ...]) -> tuple[int, ...]:
    """The K that get their own tau: the run's K and CURVE_HOLDS."""
    return tuple(sorted({*ks, CURVE_HOLDS}))


def tuned_residual_prior(
    d: FoldData, bodies: list[str], label: str, ks: tuple[int, ...], n_folds: int = N_FOLDS
) -> TunedPrior:
    """The residual prior on these training bodies, a tau and noise scale per K and DOF."""
    tuned_ks = tune_holds(ks)
    fit = d.residual_fit(range(max(tuned_ks) + 1))
    raw = fit(bodies, label)
    inner = fold_split(d.rows[d.rows['body_id'].isin(bodies)], n_folds)
    record = tune_prior_per_k(bodies, inner, d.tuning_bodies(bodies), fit, tuned_ks, per_dof=True)
    prior = raw.scaled_per_k({k: (t['tau'], t['noise_scale']) for k, t in record['per_k'].items()})
    return TunedPrior(prior, raw.info, record)


def tuned_spline_prior(d: FoldData, bodies: list[str], label: str, n_folds: int = N_FOLDS) -> TunedPrior:
    """The spline prior on these training bodies, one tau and noise scale for every K."""
    raw, info = d.spline_fit(bodies, label)
    inner = fold_split(d.rows[d.rows['body_id'].isin(bodies)], n_folds)
    record = tune_prior(bodies, inner, d.tuning_bodies(bodies), lambda train, name: d.spline_fit(train, name)[0])
    tau, noise = record['tau'], record['noise_scale']
    prior = raw.scaled(tau, noise, label=f'{label}; tau {tau:g}, noise scale {noise:g}')
    return TunedPrior(prior, info, record)


def fit_all_families(
    d: FoldData, bodies: list[str], tag: str, ks: tuple[int, ...], n_folds: int = N_FOLDS
) -> tuple[TunedPrior, PredictiveNoise]:
    """The main method on these training bodies: the tuned residual prior and the noise of its predictive sd at ks.
    tag names the dataset and fold in the prior's label."""
    tuned = tuned_residual_prior(d, bodies, f'{ALL_FAMILIES_LABEL}: {tag}', ks, n_folds)
    return tuned, prior_noise(d, bodies, tuned.prior, ks, n_folds)


def resolve_dataset(name: str | Path) -> Path:
    """A dataset folder, or the name of one under paths.DATASETS."""
    folder = Path(name)
    if (folder / 'dataset.json').exists():
        return folder
    if (DATASETS / str(name) / 'dataset.json').exists():
        return DATASETS / str(name)
    raise FileNotFoundError(f'no dataset {name!r} (neither a dataset folder nor a name under {DATASETS})')


def fit_model(
    folder: str | Path, fold: int | None = None, ks: tuple[int, ...] = HOLDS, n_folds: int = N_FOLDS
) -> FittedCorrection:
    """The main method on the dataset folder: every body (fold None) or the bodies outside test fold `fold`."""
    d = load_fold_data(folder, n_folds)
    if fold is not None and fold not in set(d.fold_of.values()):
        raise ValueError(f'fold {fold}: the dataset has folds {sorted(set(d.fold_of.values()))}')
    test = [] if fold is None else [b for b in d.bodies if d.fold_of[b] == fold]
    train = [b for b in d.bodies if b not in test]
    tag = f'{d.manifest.name}, ' + ('every body' if fold is None else f'fold {fold}')
    keep = tune_holds(tuple(ks))  # the fit covers every K up to the largest; an untuned K cannot be used
    tuned, noise = fit_all_families(d, train, tag, keep, n_folds)
    prior = ResidualPrior(
        {k: tuned.prior.models[k] for k in keep},
        tuned.prior.label,
        info={k: v for k, v in tuned.prior.info.items() if k in keep},
        per_k=dict(tuned.prior.per_k),
    )
    fit = {
        'method': METHOD,
        'datasets': [{'name': d.manifest.name, 'config_hash': d.manifest.config_hash}],
        'fold': fold,
        'n_folds': n_folds,
        'split_seed': SPLIT_SEED,
        'train_bodies': train,
        'test_bodies': test,
        'basis': d.basis.to_dict(),
        'ridge': RIDGE,
        'ks': sorted(prior.models),
        'tuned_ks': list(keep),
        'hold_order_deg': list(EXTRA_HOLD_ORDER_DEG),
        'tuning': {'per_dof': True, 'tau_grid': list(TAU_GRID), 'noise_grid': list(NOISE_GRID)},
        'predictive_noise': noise.label,
        'population_consistency': dataset_record(d.manifest)['consistency'],
        'high_residual_percentile': HIGH_RESIDUAL_PERCENTILE,
    }
    families = tuple(sorted({d.family_of[b] for b in train}))
    gate = residual_gate([d.targets[b] for b in train])
    logger.info('%s: fitted on %d bodies (%s)', d.manifest.name, len(train), ', '.join(families))
    label = dataset_label(d.manifest)
    return FittedCorrection(prior, tuple(EXTRA_HOLD_ORDER_DEG), fit, families, LABELS, label, gate, noise=noise)


def residual_gate(targets: list[dict[str, Targets]], percentile: float = HIGH_RESIDUAL_PERCENTILE) -> dict[str, float]:
    """segment -> the percentile of the Kabsch fit rms (mm) over every fitted frame of these bodies (motion ->
    Targets each), every motion; the HIGH_RESIDUAL gate (ASSUMED rule, core/correction/store.py). Per segment:
    a frame counts when that segment's fit worked, even if the other segment's failed. Plain Kabsch (the default
    EstimatorConfig of the targets)."""
    gate = {}
    for seg in SEGMENTS:
        rms = np.concatenate([t.rms_mm[seg] for body in targets for t in body.values()])
        gate[seg] = float(np.percentile(rms[np.isfinite(rms)], percentile))
    return gate
