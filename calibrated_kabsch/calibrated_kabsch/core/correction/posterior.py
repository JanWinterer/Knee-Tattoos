"""Fine-tuning from calibration holds: the Gaussian posterior of one body's coefficients.

A hold k gives a twist y_k (6,) at a flexion x_k: the correction that takes the Kabsch bone pose to the
measured bone pose (a simulator hold measures the true pose). With Phi the design of the holds (model.design)
and R = noise + meas_cov per hold:

    S = Phi C Phi^T + R,   G = C Phi^T inv(S),   mean' = mean + G (y - Phi mean),   C' = C - G Phi C.

This covariance form equals the precision form and also works with a singular prior
covariance (coefficients no body moved). No holds: the prior. flat_prior (mean 0, cov FLAT_VARIANCE I) gives
the holds-only fit: least squares with at least p holds, the minimum-norm interpolation with fewer.
The posterior's flexion band (band.py) is the prior's band joined with the range of the holds; a flat prior
has none, so the holds-only fit's band is the holds' range.
"""

from __future__ import annotations

import numpy as np

from calibrated_kabsch.core.correction.hip import band_of
from calibrated_kabsch.core.correction.model import N_COMPONENTS, CorrectionModel, design

FLAT_VARIANCE = 1.0  # per coefficient, rad^2 or m^2: far above any correction, so the holds alone decide


def fine_tune(
    model: CorrectionModel,
    flexion_deg,
    y: dict[str, np.ndarray],
    meas_cov: dict[str, np.ndarray] | None = None,
    label: str | None = None,
) -> CorrectionModel:
    """The posterior after K holds.

    Args:
        model: the prior.
        flexion_deg: (K,) first-pass flexion of each hold, deg; (K, 2) knee and hip for a prior with the hip (hip.py).
        y: segment -> (K, 6) twist of each hold (rad, m).
        meas_cov: segment -> (6, 6) measurement covariance of a hold (0 for simulator holds, the default).
        label: of the result; default: the prior's label plus the number of holds.
    """
    x = np.atleast_1d(np.asarray(flexion_deg, dtype=float))
    label = label if label is not None else f'{model.label}; fine-tuned on {len(x)} holds'
    if len(x) == 0:
        return CorrectionModel(model.basis, dict(model.mean), dict(model.cov), dict(model.noise), label, model.band)
    if not np.isfinite(x).all():
        raise ValueError(f'hold flexions {x.tolist()} must be finite')
    Phi = design(model.basis(x))
    mean, cov = {}, {}
    for seg in model.segments:
        Y = np.asarray(y[seg], dtype=float).reshape(len(x), N_COMPONENTS)
        if not np.isfinite(Y).all():
            raise ValueError(f'{seg}: hold targets must be finite')
        R_hold = model.noise[seg] + (meas_cov[seg] if meas_cov is not None else 0.0)
        C, m = model.cov[seg], model.mean[seg]
        S = Phi @ C @ Phi.T + np.kron(np.eye(len(x)), R_hold)
        G = np.linalg.solve(S, Phi @ C).T  # C Phi^T inv(S); S and C are symmetric
        mean[seg] = m + G @ (Y.ravel() - Phi @ m)
        posterior = C - G @ Phi @ C
        cov[seg] = (posterior + posterior.T) / 2.0
    band = band_of(x).union(model.band)
    return CorrectionModel(model.basis, mean, cov, dict(model.noise), label, band)


def hold_log_likelihood(
    model: CorrectionModel, flexion_deg, y: dict[str, np.ndarray], meas_cov: dict[str, np.ndarray] | None = None
) -> float:
    """log p(holds | model), summed over the segments: per segment the K holds' twists (6K,) are
    N(Phi mean, S) with S as in fine_tune. Used to fit the noise level next to the prior strength."""
    x = np.atleast_1d(np.asarray(flexion_deg, dtype=float))
    Phi = design(model.basis(x))  # as fine_tune: the holds' own flexions
    total = 0.0
    for seg in model.segments:
        r = np.asarray(y[seg], dtype=float).reshape(len(x) * N_COMPONENTS) - Phi @ model.mean[seg]
        R_hold = model.noise[seg] + (meas_cov[seg] if meas_cov is not None else 0.0)
        S = Phi @ model.cov[seg] @ Phi.T + np.kron(np.eye(len(x)), R_hold)
        sign, logdet = np.linalg.slogdet(S)
        if sign <= 0:
            raise ValueError(f'{seg}: the holds covariance is not positive definite')
        total += -0.5 * (r @ np.linalg.solve(S, r) + logdet + len(r) * np.log(2.0 * np.pi))
    return float(total)


def flat_prior(model: CorrectionModel, label: str = 'flat prior (holds only)') -> CorrectionModel:
    """Mean 0 and FLAT_VARIANCE I per segment, same basis and noise, no band: fine_tune on it is the holds-only
    fit."""
    size = N_COMPONENTS * model.basis.size
    mean = {seg: np.zeros(size) for seg in model.segments}
    cov = {seg: FLAT_VARIANCE * np.eye(size) for seg in model.segments}
    return CorrectionModel(model.basis, mean, cov, dict(model.noise), label)
