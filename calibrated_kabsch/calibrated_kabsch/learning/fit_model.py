"""Fit the correction the estimator uses (M10): row A of M8c on one dataset, as a FittedCorrection
(core/correction/store.py) ready to save.

Row A (learning/consistency.py): the residual prior on straight lines through the holds, fitted on the training
bodies of every mix, with tau and the noise scale per K and per DOF from inner cross-validation over those bodies.
fold None trains on every body of the dataset (the model to deploy); fold f trains on the bodies not in test fold
f of the M8c split and gives the prior M8c used for that fold, bit for bit. M13b: the model carries the frame-level
noise of its predictive sd, from row A's own errors in inner cross-validation over the train bodies
(learning/noise.py).

Synthetic data, ASSUMED artefact amplitudes, oracle calibration and simulator holds: TRACKING-ONLY.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from calibrated_kabsch.core.correction.residual import ResidualPrior
from calibrated_kabsch.core.correction.store import HIGH_RESIDUAL_PERCENTILE, LABELS, FittedCorrection
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.learning.consistency import (
    HOLDS,
    N_FOLDS,
    SPLIT_SEED,
    dataset_record,
    load_fold_data,
    row_a_prior,
    run_label,
    tune_holds,
)
from calibrated_kabsch.learning.fit_population import RIDGE
from calibrated_kabsch.learning.noise import row_a_noise
from calibrated_kabsch.learning.preview import EXTRA_HOLD_ORDER_DEG
from calibrated_kabsch.learning.prior_strength import NOISE_GRID, TAU_GRID
from calibrated_kabsch.learning.targets import Targets
from calibrated_kabsch.paths import DATASETS

logger = logging.getLogger(__name__)

METHOD = 'row A: residual prior on straight lines through the holds, all families, tau per K and DOF (M8c)'


def resolve_dataset(name: str | Path) -> Path:
    """A dataset folder, or the name of one under paths.DATASETS."""
    folder = Path(name)
    if (folder / 'dataset.json').exists():
        return folder
    if (DATASETS / str(name) / 'dataset.json').exists():
        return DATASETS / str(name)
    raise FileNotFoundError(f'no dataset {name!r} (neither a dataset folder nor a name under {DATASETS})')


def fit_model(folder: str | Path, fold: int | None = None, ks=HOLDS, n_folds: int = N_FOLDS) -> FittedCorrection:
    """Row A on the dataset folder: every body (fold None) or the bodies outside test fold `fold`."""
    d = load_fold_data(Path(folder), n_folds)
    if fold is not None and fold not in set(d.fold_of.values()):
        raise ValueError(f'fold {fold}: the dataset has folds {sorted(set(d.fold_of.values()))}')
    test = [] if fold is None else [b for b in d.bodies if d.fold_of[b] == fold]
    train = [b for b in d.bodies if b not in test]
    tag = f'{d.manifest.name}, ' + ('every body' if fold is None else f'fold {fold}')
    tuned, _, _ = row_a_prior(d, train, tag, tuple(ks), n_folds)
    # row A fits every K up to the largest and tunes the asked ones: keep those (an untuned K cannot be used)
    keep = sorted(tuned.per_k)
    info = {k: v for k, v in tuned.info.items() if k in keep}
    prior = ResidualPrior({k: tuned.models[k] for k in keep}, tuned.label, info=info, per_k=dict(tuned.per_k))
    noise = row_a_noise(d, train, tuned, keep, n_folds)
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
        'tuned_ks': list(tune_holds(tuple(ks))),
        'hold_order_deg': list(EXTRA_HOLD_ORDER_DEG),
        'tuning': {'per_dof': True, 'tau_grid': list(TAU_GRID), 'noise_grid': list(NOISE_GRID)},
        'predictive_noise': noise.label,
    }
    record = dataset_record(d.manifest)
    fit['population_consistency'] = record['consistency']
    fit['high_residual_percentile'] = HIGH_RESIDUAL_PERCENTILE
    label = f'{run_label([record])}; {d.manifest.config["label"]}'
    families = tuple(sorted({d.family_of[b] for b in train}))
    gate = residual_gate([d.targets[b] for b in train])
    logger.info('%s: row A fitted on %d bodies (%s)', d.manifest.name, len(train), ', '.join(families))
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
