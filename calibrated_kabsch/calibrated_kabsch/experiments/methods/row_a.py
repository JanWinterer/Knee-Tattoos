"""Row A: the residual prior on the fold's train bodies of every family, tau per K and DOF by inner
cross-validation over those bodies (consistency.row_a_prior), then prior + K holds (preview.prior_plus_holds)."""

from __future__ import annotations

import pandas as pd

from calibrated_kabsch.experiments.methods.base import EvalBody, Fold, Method, model_rows
from calibrated_kabsch.learning.consistency import ROWS, row_a_prior
from calibrated_kabsch.learning.preview import prior_plus_holds


def fit(fold: Fold):
    prior, raw, tuning = row_a_prior(fold.train_data, fold.train_bodies, fold.tag, fold.ks, fold.n_folds)
    return prior, {'train_bodies': fold.train_bodies, 'per_k': raw.info, 'tuning': tuning}


def prior_errors(prior, body: EvalBody, method: str) -> pd.DataFrame:
    """prior + K holds for every K the body reaches (shared with row B)."""
    parts = []
    for k in body.ks:
        model = prior_plus_holds(prior, body.order[: k + 1], f'{prior.label}; the reference hold and {k} extra holds')
        parts.append(model_rows(model, body.targets, method, k, with_sd=True))
    return pd.concat(parts, ignore_index=True)


def errors(prior, body: EvalBody) -> pd.DataFrame:
    return prior_errors(prior, body, 'row_A')


METHOD = Method('row_A', ROWS['A'], fit, errors, uses_features=True)
