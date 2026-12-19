"""Row B: the residual prior on the fold's train bodies of the test body's family, tau per K and DOF (an upper
bound; the M8c calls of consistency.dataset_errors)."""

from __future__ import annotations

from calibrated_kabsch.experiments.methods.base import EvalBody, Fold, Method
from calibrated_kabsch.experiments.methods.row_a import prior_errors
from calibrated_kabsch.learning.consistency import ROWS, tune_holds, tuned_prior_per_k


def fit(fold: Fold):
    d, tune_ks = fold.train_data, tune_holds(fold.ks)
    residual = d.residual_fit(range(max(tune_ks) + 1))
    priors, record = {}, {}
    for family in sorted({fold.family_of_test(b) for b in fold.test_bodies}):
        mine = [b for b in fold.train_bodies if d.family_of[b] == family]
        if not mine:
            raise ValueError(f'row_B: no train body of the family {family!r} in {fold.name}')
        raw = residual(mine, f'{ROWS["B"]} {family}: {fold.tag}')
        priors[family], tuning = tuned_prior_per_k(raw, mine, d.rows, d.data, residual, fold.n_folds, tune_ks)
        record[family] = {'train_bodies': mine, 'per_k': raw.info, 'tuning': tuning}
    return priors, record


def errors(priors, body: EvalBody):
    return prior_errors(priors[body.family], body, 'row_B')


METHOD = Method('row_B', ROWS['B'], fit, errors, same_family=True, uses_features=True)
