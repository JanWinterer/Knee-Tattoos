"""Prior + holds, upper bound (id row_B): the residual prior trained only on bodies of the test body's skin family,
which a clinic could not know."""

from __future__ import annotations

from calibrated_kabsch.experiments.methods.base import EvalBody, Fold, Method, apply_prior
from calibrated_kabsch.learning.fit_model import tuned_residual_prior

LABEL = 'residual prior, same family, tau per K and DOF (upper bound)'


def fit(fold: Fold):
    d, priors, record = fold.train_data, {}, {}
    for family in fold.test_families:
        mine = [b for b in fold.train_bodies if d.family_of[b] == family]
        if not mine:
            raise ValueError(f'row_B: no train body of the family {family!r} in {fold.name}')
        tuned = tuned_residual_prior(d, mine, f'{LABEL} {family}: {fold.tag}', fold.ks, fold.n_folds)
        priors[family] = tuned.prior
        record[family] = {'train_bodies': mine, 'per_k': tuned.fit_info, 'tuning': tuned.tuning}
    return priors, record


def estimate(priors, body: EvalBody):
    return apply_prior(priors[body.family], body, 'row_B')


METHOD = Method('row_B', LABEL, fit, estimate, same_family=True)
