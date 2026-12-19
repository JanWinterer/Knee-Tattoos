"""Prior strength (user, 2026-12-18; MASTER_PLAN 5.5): one scale tau on the population covariance, chosen by
inner cross-validation over a fold's training bodies only, with the residual noise level fitted alongside. The
same procedure tunes the spline prior (CorrectionModel.scaled: covariance x tau) and the residual prior
(core/correction/residual.py: covariance x tau, mean x sqrt(tau)); the caller gives the population fit.

The prior was overconfident: at consistency 0 it made prior + K holds worse than holds only, where a
well-calibrated prior falls back to about holds only. CorrectionModel.scaled(tau, s) multiplies the covariance by
tau and the residual noise by s. The spline posterior mean depends on them only through tau / s, so:

1. inner split of the training bodies (given by the caller, leave-bodies-out); per inner fold, a population fit
   on the other training bodies;
2. per tau on TAU_GRID, s is the NOISE_GRID value of the largest marginal likelihood of the inner-validation
   bodies' holds (posterior.hold_log_likelihood, every usable hold; residual prior: the residuals of every usable
   hold to the line through the first K + 1, for each K of the objective), each body under its inner fold's prior;
3. objective(tau): the mean over K in TUNE_HOLDS of median |flexion error| + median |varus error| (deg) of prior
   + K holds (the reference hold and K extra holds, preview.hold_order), pooled over every inner-validation body,
   its motion shards and every frame (flagged included);
4. tau is the grid value with the lowest objective (the first on a tie), s its noise scale.

Per K (user, 2026-12-18; tune_prior_per_k): the residual rows tune tau and s once for each K, with the K-th
residual prior, the objective at that K alone and the likelihood of the residuals to the line through the first
K + 1 holds; the inner fits are shared by every K.

Per DOF (user, 2026-12-18; tune_prior_per_k(per_dof=True)): the same grid pass also pools the median |error| of
each of the six DOFs (knee_angles.DOF) at each tau; tau_d is the grid value with the lowest median of DOF d (the
first on a tie), s_d its noise scale, and the residual prior gets the six (core/correction/residual.py: DOF d is
twist component d). The assembled prior is evaluated once more (its objective is recorded, not used to choose),
next to the single tau the objective would choose.

Test bodies never enter. Synthetic data, oracle calibration and simulator holds: TRACKING-ONLY.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.correction.model import CorrectionModel
from calibrated_kabsch.core.correction.posterior import hold_log_likelihood
from calibrated_kabsch.core.correction.residual import ResidualPrior
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.learning.preview import (
    HoldObservation,
    corrected_knee,
    hold_observations,
    hold_order,
    prior_plus_holds,
)
from calibrated_kabsch.learning.targets import Targets

TAU_GRID = tuple(float(10.0**e) for e in np.arange(-3.0, 5.01, 0.5))  # 17 values, 1 included (user, 2026-12-18)
NOISE_GRID = tuple(float(10.0**e) for e in np.arange(-3.0, 3.01, 0.25))  # 25 values, 1 included
TUNE_HOLDS = (1, 2, 3)  # extra holds the objective averages over (user, 2026-12-18)
DOFS = ('flexion_deg', 'varus_deg')
ALL_DOFS = knee_angles.DOF  # per-DOF tuning: in the order of the twist components
MIN_TRAIN = 2  # bodies of a population fit
Prior = CorrectionModel | ResidualPrior
PriorFit = Callable[[list[str], str], Prior]  # (training bodies, label) -> prior as fitted (tau = s = 1)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TuningBody:
    """One training body as an inner-validation body: its holds in order (reference first) and, per motion
    shard, its targets and its true clinical values (knee_angles.DOF)."""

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
        true[motion] = {dof: np.asarray(angles[dof]) for dof in ALL_DOFS}
    return TuningBody(body_id, order, motions, true)


def holds_xy(holds: list[HoldObservation]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """First-pass flexions (K,) deg and twists per segment (K, 6) of these holds."""
    y = {seg: np.array([h.y[seg] for h in holds]).reshape(len(holds), 6) for seg in SEGMENTS}
    return np.array([h.flexion_deg for h in holds]), y


def body_errors(model: Prior, body: TuningBody, k: int, dofs: tuple[str, ...] = DOFS) -> dict[str, np.ndarray]:
    """|error| (deg, mm) of prior + k extra holds over every frame of the body's motion shards, per DOF."""
    posterior = prior_plus_holds(model, body.order[: k + 1], label=model.label)
    out = {dof: [] for dof in dofs}
    for motion, t in body.targets.items():
        est = knee_angles.decompose(corrected_knee(posterior, t), t.side)
        for dof in dofs:
            out[dof].append(np.abs(np.asarray(est[dof]) - body.true[motion][dof]))
    return {dof: np.concatenate(parts) for dof, parts in out.items()}


def pooled_medians(pairs: list[tuple[Prior, TuningBody]], k: int, dofs: tuple[str, ...] = DOFS) -> dict[str, float]:
    """DOF -> median |error| of prior + k holds, pooled over the pairs' bodies, motions and frames."""
    errors = [body_errors(model, body, min(k, len(body.order) - 1), dofs) for model, body in pairs]
    return {dof: float(np.nanmedian(np.concatenate([e[dof] for e in errors]))) for dof in dofs}


def objective_and_medians(
    pairs: list[tuple[Prior, TuningBody]], ks: tuple[int, ...] = TUNE_HOLDS, dofs: tuple[str, ...] = DOFS
) -> tuple[float, dict[str, float]]:
    """objective (below) and, per DOF of dofs, the mean over k of its pooled median |error|."""
    medians = {k: pooled_medians(pairs, k, tuple(dict.fromkeys((*DOFS, *dofs)))) for k in ks}
    terms = [sum(medians[k][dof] for dof in DOFS) for k in ks]
    return float(np.mean(terms)), {dof: float(np.mean([medians[k][dof] for k in ks])) for dof in dofs}


def objective(pairs: list[tuple[Prior, TuningBody]], ks: tuple[int, ...] = TUNE_HOLDS) -> float:
    """Mean over k of the pooled median |flexion| + median |varus| error (deg) of prior + k holds; each pair is
    an inner-validation body with its inner fold's (scaled) prior."""
    return objective_and_medians(pairs, ks)[0]


def holds_log_likelihood(model: Prior, x: np.ndarray, y: dict[str, np.ndarray], ks: tuple[int, ...]) -> float:
    """log p(holds | prior): every hold under a spline prior; under a residual prior the residuals of every hold to
    the line through the first K + 1, summed over ks."""
    if isinstance(model, ResidualPrior):
        return model.hold_log_likelihood(x, y, ks)
    return hold_log_likelihood(model, x, y)


def noise_scale(
    pairs: list[tuple[Prior, TuningBody]],
    tau: float,
    grid: tuple[float, ...] = NOISE_GRID,
    ks: tuple[int, ...] = TUNE_HOLDS,
) -> tuple[float, float]:
    """The noise scale on the grid with the largest summed log marginal likelihood of the bodies' holds at
    this tau, and that log likelihood."""
    holds = [holds_xy(body.order) for _, body in pairs]
    loglik = [
        sum(
            holds_log_likelihood(model.scaled(tau, s), x, y, ks)
            for (model, _), (x, y) in zip(pairs, holds, strict=True)
        )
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
    data: dict[str, TuningBody],
    fit: PriorFit,
    ks: tuple[int, ...] = TUNE_HOLDS,
    tau_grid: tuple[float, ...] = TAU_GRID,
    noise_grid: tuple[float, ...] = NOISE_GRID,
) -> dict:
    """tau and the noise scale for a prior fitted (by fit) on these training bodies (module docstring), and the
    record: tau, noise_scale, objective, objective_untuned (tau = s = 1), tau_at_edge, noise_at_edge, at_grid_edge
    (either), the grid with each tau's noise scale and objective, the inner folds. With too few bodies for an inner
    split: tau = s = 1, tuned False. A residual prior's fit must cover every K of ks."""
    bodies = sorted(bodies)
    if not inner_ok(bodies, inner_fold):
        logger.warning('%d training bodies: too few for an inner split, prior left untuned', len(bodies))
        return {'tuned': False, 'tau': 1.0, 'noise_scale': 1.0, 'n_bodies': len(bodies), 'reason': 'too few bodies'}
    pairs = inner_pairs(bodies, inner_fold, data, fit)
    return {**grid_search(pairs, ks, tau_grid, noise_grid), 'inner_folds': len({inner_fold[b] for b in bodies})}


def tune_prior_per_k(
    bodies: list[str],
    inner_fold: dict[str, int],
    data: dict[str, TuningBody],
    fit: PriorFit,
    ks: tuple[int, ...],
    tau_grid: tuple[float, ...] = TAU_GRID,
    noise_grid: tuple[float, ...] = NOISE_GRID,
    per_dof: bool = False,
) -> dict:
    """tune_prior once for each K of ks, with the objective and the likelihood at that K alone; the inner fits
    (one per inner fold, covering every K of ks) are shared. per_dof: a tau and noise scale per DOF at each K
    (grid_search). The record: tuned, per_k (K -> the grid_search record), n_bodies, inner_folds; too few bodies:
    every K untuned (tau = s = 1)."""
    bodies = sorted(bodies)
    if not inner_ok(bodies, inner_fold):
        logger.warning('%d training bodies: too few for an inner split, prior left untuned', len(bodies))
        untuned = {'tuned': False, 'tau': 1.0, 'noise_scale': 1.0, 'n_bodies': len(bodies), 'reason': 'too few bodies'}
        return {'tuned': False, 'n_bodies': len(bodies), 'per_k': {int(k): dict(untuned) for k in ks}}
    pairs = inner_pairs(bodies, inner_fold, data, fit)
    n_inner = len({inner_fold[b] for b in bodies})
    per_k = {int(k): {**grid_search(pairs, (k,), tau_grid, noise_grid, per_dof), 'inner_folds': n_inner} for k in ks}
    return {'tuned': True, 'n_bodies': len(bodies), 'inner_folds': n_inner, 'per_k': per_k}


def inner_pairs(bodies: list[str], inner_fold: dict[str, int], data: dict[str, TuningBody], fit: PriorFit):
    """Each training body with the prior fitted on the bodies outside its inner fold."""
    folds = sorted({inner_fold[b] for b in bodies})
    priors = {f: fit([b for b in bodies if inner_fold[b] != f], f'inner fold {f}') for f in folds}
    return [(priors[inner_fold[b]], data[b]) for b in bodies]


def grid_search(
    pairs: list[tuple[Prior, TuningBody]],
    ks: tuple[int, ...],
    tau_grid: tuple[float, ...] = TAU_GRID,
    noise_grid: tuple[float, ...] = NOISE_GRID,
    per_dof: bool = False,
) -> dict:
    """Steps 2 to 4 of the module docstring on these inner-validation pairs, and the record (tune_prior).
    per_dof (residual priors only): tau and noise_scale are the six per-DOF choices (module docstring), per_dof
    holds each DOF's choice, median and grid edges; tau_uniform, noise_scale_uniform and objective_uniform the
    single choice; objective is the assembled prior's."""
    dofs = ALL_DOFS if per_dof else DOFS
    grid = []
    for tau in tau_grid:
        s, loglik = noise_scale(pairs, tau, noise_grid, ks)
        value, medians = objective_and_medians([(m.scaled(tau, s), b) for m, b in pairs], ks, dofs)
        row = {'tau': tau, 'noise_scale': s, 'log_likelihood': loglik, 'objective': value}
        grid.append({**row, 'dof_medians': medians} if per_dof else row)
    best = min(range(len(grid)), key=lambda i: grid[i]['objective'])
    chosen = grid[best]
    edges = edge_flags(best, chosen['noise_scale'], len(grid), noise_grid)
    if edges['at_grid_edge']:
        logger.warning('K %s: tau %g, noise scale %g at a grid edge', ks, chosen['tau'], chosen['noise_scale'])
    record = {
        'tuned': True,
        'tau': chosen['tau'],
        'noise_scale': chosen['noise_scale'],
        'objective': chosen['objective'],
        'objective_untuned': objective(pairs, ks),
        **edges,
        'n_bodies': len({body.body_id for _, body in pairs}),
        'holds_k': [int(k) for k in ks],
        'grid': grid,
    }
    return per_dof_choice(record, pairs, ks, noise_grid) if per_dof else record


def edge_flags(best: int, noise: float, n_grid: int, noise_grid: tuple[float, ...]) -> dict[str, bool]:
    tau_edge, noise_edge = best in (0, n_grid - 1), noise in (noise_grid[0], noise_grid[-1])
    return {'tau_at_edge': tau_edge, 'noise_at_edge': noise_edge, 'at_grid_edge': tau_edge or noise_edge}


def per_dof_choice(record: dict, pairs: list[tuple[ResidualPrior, TuningBody]], ks, noise_grid) -> dict:
    """The record of a per-DOF grid search: per DOF the grid row with its lowest median, then the assembled prior
    evaluated once (module docstring)."""
    grid, per_dof = record['grid'], {}
    for dof in ALL_DOFS:
        best = min(range(len(grid)), key=lambda i: grid[i]['dof_medians'][dof])
        row = grid[best]
        per_dof[dof] = {
            'tau': row['tau'],
            'noise_scale': row['noise_scale'],
            'median': row['dof_medians'][dof],
            **edge_flags(best, row['noise_scale'], len(grid), noise_grid),
        }
    taus = tuple(per_dof[d]['tau'] for d in ALL_DOFS)
    scales = tuple(per_dof[d]['noise_scale'] for d in ALL_DOFS)
    value, medians = objective_and_medians([(m.scaled(taus, scales), b) for m, b in pairs], ks, ALL_DOFS)
    for dof in ALL_DOFS:
        per_dof[dof]['median_assembled'] = medians[dof]
    return {
        **record,
        'tau': list(taus),
        'noise_scale': list(scales),
        'objective': value,
        'tau_uniform': record['tau'],
        'noise_scale_uniform': record['noise_scale'],
        'objective_uniform': record['objective'],
        'per_dof': per_dof,
        'tau_at_edge': any(v['tau_at_edge'] for v in per_dof.values()),
        'noise_at_edge': any(v['noise_at_edge'] for v in per_dof.values()),
        'at_grid_edge': any(v['at_grid_edge'] for v in per_dof.values()),
    }
