"""Spline prior + holds exactly as fitted (tau = 1): shows what the tuning is for."""

from __future__ import annotations

from calibrated_kabsch.experiments.methods.base import EvalBody, Fold, Method, apply_prior

LABEL = 'spline prior, all families, untuned (tau = 1)'


def fit(fold: Fold):
    prior, info = fold.train_data.spline_fit(fold.train_bodies, f'{LABEL}: {fold.tag}')
    return prior, {**info, 'train_bodies': fold.train_bodies}


def estimate(prior, body: EvalBody):
    return apply_prior(prior, body, 'prior_spline_untuned')


METHOD = Method('prior_spline_untuned', LABEL, fit, estimate)
