"""Frame-level noise for honest bands (M13b step 5, user 2026-12-19), estimated on training bodies only.

Row A: inner cross-validation over the training bodies (consistency.fold_split, the split of the tau tuning). Each
inner fold fits row A on the inner training bodies and predicts the inner held-out bodies with K holds. Per DOF, K
and knee-angle band of the first-pass flexion: noise variance = mean squared row A error - mean posterior variance,
floored at 0. The inner fits reuse the outer fit's tau and noise scale per K (mine: the tuning already ran over this
inner split; retuning in every inner fold would repeat it four times).

Holds only (no posterior): its mean squared error per DOF, K and band on the training bodies, each body with its own
holds (no population fit, so no inner split is needed).

A band without frames takes the pooled value of its K and DOF. Errors on every motion but the holds, as in the
experiment rows. Synthetic, ASSUMED amplitudes, TRACKING-ONLY.
"""

from __future__ import annotations

import logging

import numpy as np

from calibrated_kabsch.core.correction.calibration import SD_DOFS, dof_sd
from calibrated_kabsch.core.correction.noise import EDGES_DEG, PredictiveNoise, band_index
from calibrated_kabsch.core.correction.residual import ResidualPrior
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.learning.consistency import FoldData, fold_split
from calibrated_kabsch.learning.preview import corrected_knee, holds_only, knee_errors, prior_plus_holds

logger = logging.getLogger(__name__)

ROW_A_LABEL = 'row A inner cross-validation: mean squared error - mean posterior variance, floored at 0'
HOLDS_ONLY_LABEL = 'holds only on the training bodies: mean squared error'


def model_frames(model, targets: dict, with_sd: bool) -> dict[str, np.ndarray]:
    """Every frame of every motion but the holds of one body: 'flexion' (first pass, deg), per DOF of SD_DOFS the
    error (deg) and '<dof>_post_var' (deg^2; 0 without sd)."""
    out = {'flexion': [], **{d: [] for d in SD_DOFS}, **{f'{d}_post_var': [] for d in SD_DOFS}}
    for motion, t in targets.items():
        if motion == HOLDS_MOTION:
            continue
        errors = knee_errors(corrected_knee(model, t), t)
        sd = dof_sd(model, t.side, t.T_FT, t.flexion_deg) if with_sd else None
        out['flexion'].append(np.asarray(t.flexion_deg, dtype=float))
        for dof in SD_DOFS:
            out[dof].append(np.asarray(errors[dof], dtype=float))
            out[f'{dof}_post_var'].append(np.zeros(len(t.frames)) if sd is None else np.square(sd[dof]))
    return {key: np.concatenate(v) for key, v in out.items()}


def band_table(frames: dict[int, list[dict]], label: str, edges=EDGES_DEG) -> PredictiveNoise:
    """PredictiveNoise from K -> pooled model_frames: per K, DOF and band max(mean e^2 - mean posterior var, 0)."""
    var, info = {}, {'n_frames': {}, 'mse_deg2': {}, 'mean_post_var_deg2': {}}
    n_bands = len(edges) - 1
    for k, parts in sorted(frames.items()):
        f = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        idx = band_index(f['flexion'], edges)
        var[k] = {}
        for dof in SD_DOFS:
            e2, pv = np.square(f[dof]), f[f'{dof}_post_var']
            ok = (idx >= 0) & np.isfinite(e2) & np.isfinite(pv)
            pooled = max(float(e2[ok].mean() - pv[ok].mean()), 0.0)
            mse, post, n, v = [], [], [], []
            for b in range(n_bands):
                m = ok & (idx == b)
                n.append(int(m.sum()))
                mse.append(float(e2[m].mean()) if m.any() else np.nan)
                post.append(float(pv[m].mean()) if m.any() else np.nan)
                v.append(max(mse[-1] - post[-1], 0.0) if m.any() else pooled)
            var[k][dof] = np.array(v)
            info['n_frames'].setdefault(str(k), n)
            info['mse_deg2'].setdefault(str(k), {})[dof] = mse
            info['mean_post_var_deg2'].setdefault(str(k), {})[dof] = post
    return PredictiveNoise(tuple(edges), var, label, info)


def row_a_noise(d: FoldData, train: list[str], prior: ResidualPrior, ks, n_folds: int) -> PredictiveNoise:
    """Noise of row A (module docstring). prior: the tuned row A of these train bodies (its per-K strengths are
    reused); ks: the K to estimate (each body up to its own extra holds)."""
    inner = fold_split(d.rows[d.rows['body_id'].isin(train)], n_folds)
    fit = d.residual_fit(sorted(prior.models))
    frames: dict[int, list[dict]] = {k: [] for k in ks}
    for f in sorted(set(inner.values())):
        held = [b for b in train if inner[b] == f]
        raw = fit([b for b in train if inner[b] != f], f'{prior.label}: inner fold {f}')
        inner_prior = raw.scaled_per_k(dict(prior.per_k))
        for b in held:
            order = d.data[b].order
            for k in ks:
                if k <= len(order) - 1:
                    model = prior_plus_holds(inner_prior, order[: k + 1], f'inner fold {f}, {b}, K = {k}')
                    frames[k].append(model_frames(model, d.targets[b], with_sd=True))
    logger.info('row A noise: %d train bodies, %d inner folds', len(train), len(set(inner.values())))
    return band_table({k: v for k, v in frames.items() if v}, ROW_A_LABEL)


def holds_only_noise(d: FoldData, train: list[str], ks) -> PredictiveNoise:
    """Mean squared holds-only error per DOF, K and band on these train bodies."""
    frames: dict[int, list[dict]] = {k: [] for k in ks}
    for b in train:
        order = d.data[b].order
        for k in ks:
            if k <= len(order) - 1:
                model = holds_only(order[: k + 1], f'{b}, holds only, K = {k}')
                frames[k].append(model_frames(model, d.targets[b], with_sd=False))
    return band_table({k: v for k, v in frames.items() if v}, HOLDS_ONLY_LABEL)
