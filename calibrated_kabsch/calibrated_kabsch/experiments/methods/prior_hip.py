"""Prior + holds with the hip: the main method (prior_all_families.py) over knee and hip flexion, trained on motions where the
hip also moves on its own and updated by holds that vary the hip."""

from __future__ import annotations

from dataclasses import replace

from calibrated_kabsch.experiments.methods.base import EvalBody, Fold, Method, apply_prior
from calibrated_kabsch.experiments.methods.holds_hip import hip_data, hip_ks
from calibrated_kabsch.learning.fit_model import ALL_FAMILIES_LABEL, fit_all_families


def fit(fold: Fold):
    d, ks = hip_data(fold)
    tuned, noise = fit_all_families(d, fold.train_bodies, f'{fold.tag}, knee and hip', ks, fold.n_folds)
    record = {'train_bodies': fold.train_bodies, 'per_k': tuned.fit_info, 'tuning': tuned.tuning}
    return (tuned.prior, noise), {**record, 'noise': noise.to_dict()}


def estimate(state, body: EvalBody):
    prior, noise = state
    return apply_prior(prior, replace(body, order=body.hip_order, ks=hip_ks(body, noise)), 'prior_hip', noise)


METHOD = Method('prior_hip', f'{ALL_FAMILIES_LABEL}, over knee and hip', fit, estimate)
