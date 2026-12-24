"""Spline prior + holds: the population's flexion curves themselves (not what the holds leave over), one tau for every
K. The first version of the method, kept for comparison."""

from __future__ import annotations

from calibrated_kabsch.experiments.methods.base import EvalBody, Fold, Method, apply_prior
from calibrated_kabsch.learning.fit_model import tuned_spline_prior

LABEL = 'spline prior, all families, tau tuned'


def fit(fold: Fold):
    tuned = tuned_spline_prior(fold.train_data, fold.train_bodies, f'{LABEL}: {fold.tag}', fold.n_folds)
    return tuned.prior, {**tuned.fit_info, 'train_bodies': fold.train_bodies, 'tuning': tuned.tuning}


def estimate(prior, body: EvalBody):
    return apply_prior(prior, body, 'prior_spline')


METHOD = Method('prior_spline', LABEL, fit, estimate)
