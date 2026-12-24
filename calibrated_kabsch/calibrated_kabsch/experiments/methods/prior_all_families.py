"""Prior + holds, the main method (id row_A): the residual prior trained on the bodies of every skin family, updated by
the patient's K holds. The same fit as the model the estimator loads (learning/fit_model.py)."""

from __future__ import annotations

from calibrated_kabsch.experiments.methods.base import EvalBody, Fold, Method, apply_prior
from calibrated_kabsch.learning.fit_model import ALL_FAMILIES_LABEL, fit_all_families


def fit(fold: Fold):
    tuned, noise = fit_all_families(fold.train_data, fold.train_bodies, fold.tag, fold.ks, fold.n_folds)
    record = {'train_bodies': fold.train_bodies, 'per_k': tuned.fit_info, 'tuning': tuned.tuning}
    return (tuned.prior, noise), {**record, 'noise': noise.to_dict()}


def estimate(state, body: EvalBody):
    prior, noise = state
    return apply_prior(prior, body, 'row_A', noise)


METHOD = Method('row_A', ALL_FAMILIES_LABEL, fit, estimate)
