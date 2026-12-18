"""Prior strength (user, 2026-12-18; MASTER_PLAN 5.5): one scale tau on the population covariance, chosen by
inner cross-validation over a fold's training bodies only, with the residual noise level fitted alongside.

The prior was overconfident: at consistency 0 it made prior + K holds worse than holds only, where a
well-calibrated prior falls back to about holds only. CorrectionModel.scaled(tau, s) multiplies the covariance by
tau and the residual noise by s. The posterior mean depends on them only through tau / s, so:

1. inner split of the training bodies (given by the caller, leave-bodies-out); per inner fold, a population fit
   on the other training bodies;
2. per tau on TAU_GRID, s is the NOISE_GRID value of the largest marginal likelihood of the inner-validation
   bodies' holds (posterior.hold_log_likelihood, every usable hold), each body under its inner fold's prior;
3. objective(tau): the mean over K in TUNE_HOLDS of median |flexion error| + median |varus error| (deg) of prior
   + K holds (the reference hold and K extra holds, preview.hold_order), pooled over every inner-validation body,
   its motion shards and every frame (flagged included);
4. tau is the grid value with the lowest objective (the first on a tie), s its noise scale.

Test bodies never enter. Synthetic data, oracle calibration and simulator holds: TRACKING-ONLY.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.model import CorrectionModel
from calibrated_kabsch.core.correction.posterior import hold_log_likelihood
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.learning.fit_population import RIDGE, BodyRows, fit_population
from calibrated_kabsch.learning.preview import (
    HoldObservation,
    corrected_knee,
    hold_observations,
    hold_order,
    tuned,
)
from calibrated_kabsch.learning.targets import Targets

TAU_GRID = tuple(float(10.0**e) for e in np.arange(-2.0, 3.01, 0.5))  # 11 values, 1 included
NOISE_GRID = tuple(float(10.0**e) for e in np.arange(-3.0, 3.01, 0.25))  # 25 values, 1 included
TUNE_HOLDS = (1, 2, 3)  # extra holds the objective averages over (user, 2026-12-18)
DOFS = ('flexion_deg', 'varus_deg')
MIN_TRAIN = 2  # bodies of a population fit

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TuningBody:
    """One training body as an inner-validation body: its holds in order (reference first) and, per motion
    shard, its targets and true flexion and varus (deg)."""

    body_id: str
    order: list[HoldObservation]
    targets: dict[str, Targets]
    true: dict[str, dict[str, np.ndarray]]


def tuning_body(body_id: str, trials: dict[str, Trial], targets: dict[str, Targets]) -> TuningBody:
    """A TuningBody from body_trials and body_targets (preview.py)."""
    order = hold_order(hold_observations(trials[HOLDS_MOTION], targets[HOLDS_MOTION]))
    motions = {m: t for m, t in targets.items() if m != HOLDS_MOTION}
    true = {}
    for motion, t in motions.items():
        angles = knee_angles.decompose(inv_T(t.B_true['FEMUR']) @ t.B_true['TIBIA'], t.side)
        true[motion] = {dof: np.asarray(angles[dof]) for dof in DOFS}
    return TuningBody(body_id, order, motions, true)


def holds_xy(holds: list[HoldObservation]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """First-pass flexions (K,) deg and twists per segment (K, 6) of these holds."""
    y = {seg: np.array([h.y[seg] for h in holds]).reshape(len(holds), 6) for seg in SEGMENTS}
    return np.array([h.flexion_deg for h in holds]), y


def body_errors(model: CorrectionModel, body: TuningBody, k: int) -> dict[str, np.ndarray]:
    """|error| (deg) of prior + k extra holds over every frame of the body's motion shards, per DOF."""
    posterior = tuned(model, body.order[: k + 1], label=model.label)
    out = {dof: [] for dof in DOFS}
    for motion, t in body.targets.items():
        est = knee_angles.decompose(corrected_knee(posterior, t), t.side)
        for dof in DOFS:
            out[dof].append(np.abs(np.asarray(est[dof]) - body.true[motion][dof]))
    return {dof: np.concatenate(parts) for dof, parts in out.items()}


def objective(pairs: list[tuple[CorrectionModel, TuningBody]], ks: tuple[int, ...] = TUNE_HOLDS) -> float:
    """Mean over k of the pooled median |flexion| + median |varus| error (deg) of prior + k holds; each pair is
    an inner-validation body with its inner fold's (scaled) prior."""
    terms = []
    for k in ks:
        errors = [body_errors(model, body, min(k, len(body.order) - 1)) for model, body in pairs]
        terms.append(sum(float(np.nanmedian(np.concatenate([e[dof] for e in errors]))) for dof in DOFS))
    return float(np.mean(terms))


def noise_scale(
    pairs: list[tuple[CorrectionModel, TuningBody]], tau: float, grid: tuple[float, ...] = NOISE_GRID
) -> tuple[float, float]:
    """The noise scale on the grid with the largest summed log marginal likelihood of the bodies' holds at
    this tau, and that log likelihood."""
    holds = [holds_xy(body.order) for _, body in pairs]
    loglik = [
        sum(hold_log_likelihood(model.scaled(tau, s), x, y) for (model, _), (x, y) in zip(pairs, holds, strict=True))
        for s in grid
    ]
    best = int(np.argmax(loglik))
    return grid[best], float(loglik[best])


def inner_ok(bodies: list[str], inner_fold: dict[str, int]) -> bool:
    """Every inner fold leaves at least MIN_TRAIN training bodies, and there are 2 folds or more."""
    folds = {inner_fold[b] for b in bodies}
    return len(folds) >= 2 and all(sum(inner_fold[b] != f for b in bodies) >= MIN_TRAIN for f in folds)


def tune_prior(
    bodies: list[str],
    inner_fold: dict[str, int],
    rows: dict[str, BodyRows],
    data: dict[str, TuningBody],
    basis: FlexionBasis,
    ridge: float = RIDGE,
    ks: tuple[int, ...] = TUNE_HOLDS,
    tau_grid: tuple[float, ...] = TAU_GRID,
    noise_grid: tuple[float, ...] = NOISE_GRID,
) -> dict:
    """tau and the noise scale for a prior fitted on these training bodies (module docstring), and the record:
    tau, noise_scale, objective, objective_untuned (tau = s = 1), at_grid_edge, the grid with each tau's noise
    scale and objective, the inner folds. With too few bodies for an inner split: tau = s = 1, tuned False."""
    bodies = sorted(bodies)
    if not inner_ok(bodies, inner_fold):
        logger.warning('%d training bodies: too few for an inner split, prior left untuned', len(bodies))
        return {'tuned': False, 'tau': 1.0, 'noise_scale': 1.0, 'n_bodies': len(bodies), 'reason': 'too few bodies'}
    folds = sorted({inner_fold[b] for b in bodies})
    priors = {
        f: fit_population([rows[b] for b in bodies if inner_fold[b] != f], basis, ridge, label=f'inner fold {f}')[0]
        for f in folds
    }
    pairs = [(priors[inner_fold[b]], data[b]) for b in bodies]
    grid = []
    for tau in tau_grid:
        s, loglik = noise_scale(pairs, tau, noise_grid)
        grid.append(
            {
                'tau': tau,
                'noise_scale': s,
                'log_likelihood': loglik,
                'objective': objective([(m.scaled(tau, s), b) for m, b in pairs], ks),
            }
        )
    best = min(range(len(grid)), key=lambda i: grid[i]['objective'])
    chosen = grid[best]
    edge = best in (0, len(grid) - 1) or chosen['noise_scale'] in (noise_grid[0], noise_grid[-1])
    if edge:
        logger.warning('tau %g, noise scale %g: at a grid edge', chosen['tau'], chosen['noise_scale'])
    return {
        'tuned': True,
        'tau': chosen['tau'],
        'noise_scale': chosen['noise_scale'],
        'objective': chosen['objective'],
        'objective_untuned': objective(pairs, ks),
        'at_grid_edge': bool(edge),
        'n_bodies': len(bodies),
        'inner_folds': len(folds),
        'holds_k': list(ks),
        'grid': grid,
    }
