"""One dataset loaded for training and testing by body: its folds, targets, training rows and holds.

Split: k folds by body, stratified by artefact mix, so every body is tested once and no body is in both the training
and the test set. The skin family of a body is the first family of its mix.

With the hip: a second dataset of the same bodies and tattoos (dataset config key layout_from) adds holds and a motion with
the hip moved on its own. FoldData.with_hip is the training data of a correction that knows the hip: every motion of both
datasets. What the knee-only methods train on does not change.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.hip import KneeHipBasis
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.dataset import HIP_HOLDS_MOTION, HOLDS_MOTION, SHARDS_DIR
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.learning.fit_population import RIDGE, BodyRows, fit_population
from calibrated_kabsch.learning.holds import HoldObservation, hip_hold_order, hold_observations, hold_order
from calibrated_kabsch.learning.residual import fit_residual_prior
from calibrated_kabsch.learning.targets import Targets, ok_rows, trial_targets
from calibrated_kabsch.learning.tuning import TuningBody

HOLDS = (0, 1, 2, 3, 4, 5)  # default K: extra holds besides the reference hold
N_FOLDS, SPLIT_SEED = 4, 0

logger = logging.getLogger(__name__)


def skin_family(mix: str) -> str:
    """The skin family of a mix: its first family ('linear_rigid+nonuniform+...' -> 'linear_rigid')."""
    return mix.split('+')[0]


def fold_split(rows: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SPLIT_SEED) -> dict[str, int]:
    """body_id -> its test fold: per mix (sorted), a permutation of its sorted body ids, fold = position mod n_folds;
    one generator for all mixes. A mix needs at least 2 bodies (the same-family prior trains on the others)."""
    rng = np.random.default_rng(seed)
    bodies = rows.drop_duplicates('body_id')
    out = {}
    for mix in sorted(bodies['family'].unique()):
        ids = sorted(bodies.loc[bodies['family'] == mix, 'body_id'])
        if len(ids) < 2:
            raise ValueError(f'mix {mix!r} has {len(ids)} body; a split needs at least 2')
        out.update({ids[i]: position % n_folds for position, i in enumerate(rng.permutation(len(ids)))})
    return out


def body_trials(folder: Path, rows: pd.DataFrame, body_id: str) -> dict[str, Trial]:
    """motion -> Trial of every shard of one body."""
    mine = rows[rows['body_id'] == body_id]
    if mine.empty:
        raise ValueError(f'{folder}: no body {body_id!r} in the manifest')
    return {
        row.motion: dataset.trial_from_shard(dataset.read_shard(folder / SHARDS_DIR / row.file))
        for row in mine.itertuples()
    }


def body_targets(trials: dict[str, Trial], config: EstimatorConfig | None = None) -> dict[str, Targets]:
    """motion -> targets on the tracked points, every shard calibrated on the holds shard's reference hold. config: the
    estimator settings, None for the plain Kabsch fit."""
    holds = trials[HOLDS_MOTION]
    return {motion: trial_targets(trial, calibration_trial=holds, config=config) for motion, trial in trials.items()}


def motions_without_holds(targets: dict[str, Targets]) -> dict[str, Targets]:
    """The motions a method is tested on: all but the holds."""
    return {motion: t for motion, t in targets.items() if motion not in (HOLDS_MOTION, HIP_HOLDS_MOTION)}


def training_rows(body_id: str, targets: dict[str, Targets], hip: bool = False) -> BodyRows:
    """Every usable frame of every shard of a body, the holds included. hip: rows (knee, hip) instead of flexions."""
    keep = {motion: ok_rows(t) for motion, t in targets.items()}
    return BodyRows(
        body_id=body_id,
        flexion_deg=np.concatenate([(t.knee_hip_deg if hip else t.flexion_deg)[keep[m]] for m, t in targets.items()]),
        y={seg: np.concatenate([t.y[seg][keep[m]] for m, t in targets.items()]) for seg in SEGMENTS},
    )


@dataclass
class FoldData:
    """A loaded dataset. Per body id: test fold, skin family, trials and targets per motion, training rows, and its
    holds in order (the reference hold first)."""

    folder: Path
    manifest: dataset.Manifest
    rows: pd.DataFrame
    n_folds: int
    family_of: dict[str, str]
    trials: dict[str, dict[str, Trial]]
    targets: dict[str, dict[str, Targets]]
    train_rows: dict[str, BodyRows]
    orders: dict[str, list[HoldObservation]]
    basis: FlexionBasis | KneeHipBasis
    hip: bool = False  # training rows, holds and basis are over knee and hip
    with_hip: FoldData | None = None

    @property
    def bodies(self) -> list[str]:
        return sorted(self.trials)

    @cached_property
    def fold_of(self) -> dict[str, int]:
        """Body id -> test fold. Made when asked for: a dataset too small to split can still be loaded."""
        return fold_split(self.rows, self.n_folds)

    def tuning_bodies(self, bodies: list[str]) -> dict[str, TuningBody]:
        """What the inner cross-validation needs of these training bodies, and of no other body."""
        return {b: TuningBody(b, self.orders[b], motions_without_holds(self.targets[b])) for b in bodies}

    def spline_fit(self, train: list[str], label: str):
        """The spline prior as fitted on these bodies, and the fit summary."""
        return fit_population([self.train_rows[b] for b in train], self.basis, RIDGE, label=label)

    def residual_fit(self, ks_fit):
        """(training bodies, label) -> the residual prior as fitted, one per K of ks_fit."""
        return lambda train, label: fit_residual_prior(
            train, self.train_rows, self.orders, ks_fit, self.basis, RIDGE, label
        )


def add_hip(d: FoldData, folder: str | Path) -> FoldData:
    """d with with_hip, from the dataset with the hip moved on its own. Refused unless its holds shards are those of d."""
    folder = Path(folder)
    manifest = dataset.read_manifest(folder)
    trials, targets = {}, {}
    for b in d.bodies:
        new = body_trials(folder, manifest.shards, b)
        mine, theirs = d.trials[b][HOLDS_MOTION], new.pop(HOLDS_MOTION)
        same_markers = all(
            mine.markers[f].keys() == seen.keys()
            and all(np.array_equal(mine.markers[f][m], x) for m, x in seen.items())
            for f, seen in theirs.markers.items()
        )
        if not same_markers or not np.array_equal(mine.truth.B_F, theirs.truth.B_F):
            raise ValueError(f'{folder}: {b} has other calibration holds than in {d.folder}')
        trials[b] = d.trials[b] | new
        targets[b] = d.targets[b] | {m: trial_targets(t, calibration_trial=mine) for m, t in new.items()}
    orders = {}
    for b in d.bodies:
        varied = hold_observations(trials[b][HIP_HOLDS_MOTION], targets[b][HIP_HOLDS_MOTION], HIP_HOLDS_MOTION)
        orders[b] = hip_hold_order([*d.orders[b], *varied])
    rows = {b: training_rows(b, targets[b], hip=True) for b in d.bodies}
    more = FoldData(
        folder,
        manifest,
        manifest.shards,
        d.n_folds,
        d.family_of,
        trials,
        targets,
        rows,
        orders,
        KneeHipBasis(),
        hip=True,
    )
    return replace(d, with_hip=more)


def load_fold_data(folder: str | Path, n_folds: int = N_FOLDS, bodies: list[str] | None = None) -> FoldData:
    """Read a dataset and make the targets of its bodies (bodies: only these) once."""
    folder = Path(folder)
    manifest = dataset.read_manifest(folder)
    rows = manifest.shards
    mix_of = rows.drop_duplicates('body_id').set_index('body_id')['family']
    ids = sorted(set(mix_of.index) if bodies is None else set(bodies))
    logger.info('%s: targets of %d bodies', manifest.name, len(ids))
    trials = {b: body_trials(folder, rows, b) for b in ids}
    targets = {b: body_targets(trials[b]) for b in ids}
    return FoldData(
        folder=folder,
        manifest=manifest,
        rows=rows,
        n_folds=n_folds,
        family_of={b: skin_family(m) for b, m in mix_of.items()},
        trials=trials,
        targets=targets,
        train_rows={b: training_rows(b, targets[b]) for b in ids},
        orders={b: hold_order(hold_observations(trials[b][HOLDS_MOTION], targets[b][HOLDS_MOTION])) for b in ids},
        basis=FlexionBasis(),
    )
