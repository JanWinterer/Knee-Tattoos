"""The evaluation loop, the only one: every fold, method, test body and K.

evaluate(folds, methods) fits each method on a fold's training bodies and applies it to every motion of the fold's test
bodies. The experiment runner, the viewer files and the studies all consume its results.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import pandas as pd

from calibrated_kabsch.experiments.methods import METHODS, Estimate, EvalBody, Fold
from calibrated_kabsch.experiments.methods.base import eval_body
from calibrated_kabsch.experiments.splits import Assignment, body_kfold
from calibrated_kabsch.learning.folds import N_FOLDS, SPLIT_SEED, FoldData

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BodyResult:
    """Every estimate of one test body (one version of it): method id -> one Estimate per K and motion."""

    body: EvalBody
    estimates: dict[str, list[Estimate]]

    def of(self, method: str, holds: int) -> dict[str, Estimate]:
        """motion -> the estimate of this method with this K."""
        return {e.motion: e for e in self.estimates[method] if e.holds == holds}

    def table(self) -> pd.DataFrame:
        """Per-frame errors, method after method."""
        return pd.concat([e.table() for part in self.estimates.values() for e in part], ignore_index=True)


@dataclass(frozen=True)
class FoldResult:
    """One fold: per method id its fitted state and JSON-ready fit record, and the results of the test bodies."""

    fold: Fold
    fitted: dict[str, object]
    records: dict[str, dict]
    bodies: list[BodyResult]


def make_folds(
    assignments: list[Assignment], data: dict[str, FoldData], ks: tuple[int, ...], n_folds: int = N_FOLDS
) -> list[Fold]:
    """The folds of these assignments on loaded datasets (keyed by the names the assignments use)."""
    return [
        Fold(a.name, data[a.train_dataset], a.train_bodies, data[a.test_dataset], a.test_bodies, tuple(ks), n_folds)
        for a in assignments
    ]


def kfold(d: FoldData, ks: tuple[int, ...], n_folds: int = N_FOLDS) -> list[Fold]:
    """The standard split of one dataset: every body tested once."""
    name = d.manifest.name
    return make_folds(body_kfold(name, d.rows, n_folds, SPLIT_SEED), {name: d}, ks, n_folds)


def as_recorded(fold: Fold, body_id: str) -> list[EvalBody]:
    """The test body as the dataset has it, once."""
    return [eval_body(fold.test_data, body_id, fold.ks)]


def evaluate(
    folds: Iterable[Fold],
    methods: Iterable[str],
    test_bodies: Callable[[Fold, str], Iterable[EvalBody]] = as_recorded,
) -> Iterator[FoldResult]:
    """Fit and apply these methods (registry ids) fold by fold. test_bodies(fold, body id): the test body, once or in
    several versions (stress.py); the training data never changes."""
    chosen = [METHODS[m] for m in methods]
    for fold in folds:
        logger.info('%s: %d train and %d test bodies', fold.tag, len(fold.train_bodies), len(fold.test_bodies))
        fits = {m.name: m.fit(fold) for m in chosen}
        bodies = []
        for body_id in fold.test_bodies:
            for body in test_bodies(fold, body_id):
                bodies.append(BodyResult(body, {m.name: m.estimate(fits[m.name][0], body) for m in chosen}))
        yield FoldResult(fold, {n: s for n, (s, _) in fits.items()}, {n: r for n, (_, r) in fits.items()}, bodies)
