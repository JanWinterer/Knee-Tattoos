"""Population fit of the correction.

1. Per training body and segment: ridge least squares of the targets y (N, 6) on the basis phi (N, p), W_b (6, p).
2. mean: the average of vec(W_b) over the bodies.
3. cov: the Ledoit-Wolf shrunk covariance of vec(W_b), because bodies are few next to 6p coefficients. It is
   computed on the standardized coefficients, so the shrinkage target is the diagonal of the sample
   covariance and the rad and m coefficients do not mix. A coefficient no body moved keeps variance 0.
4. noise: the covariance of the residuals y - W_b phi, pooled over the bodies' frames, divided by the rows less
   the p coefficients fitted per body (unbiased for small ridge).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.hip import KneeHipBasis, band_of
from calibrated_kabsch.core.correction.model import N_COMPONENTS, CorrectionModel
from calibrated_kabsch.core.segments import SEGMENTS

RIDGE = 1.0  # penalty on each coefficient, next to the basis Gram matrix (basis values lie in [0, 1])


@dataclass(frozen=True)
class BodyRows:
    """One training body: first-pass flexion (N,) deg, for a basis with the hip rows (knee, hip) (N, 2), and the targets per
    segment (N, 6). Finite rows only."""

    body_id: str
    flexion_deg: np.ndarray
    y: dict[str, np.ndarray]


def ridge_fit(phi: np.ndarray, y: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    """W (6, p) minimising |y - phi W^T|^2 + ridge |W|^2; phi (N, p), y (N, 6)."""
    p = phi.shape[1]
    return np.linalg.solve(phi.T @ phi + ridge * np.eye(p), phi.T @ y).T


def ledoit_wolf(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """Shrunk covariance (d, d) of the rows of samples (n, d), and the shrinkage in [0, 1].

    Ledoit and Wolf (2004), as sklearn.covariance.ledoit_wolf, on the standardized columns: target the
    identity there, so the diagonal of the sample covariance here. Constant columns get variance 0.
    """
    X = np.asarray(samples, dtype=float)
    X = X - X.mean(axis=0)
    n, d = X.shape
    std = np.sqrt((X**2).mean(axis=0))
    vary = std > 0
    cov = np.zeros((d, d))
    if not vary.any():
        return cov, 0.0
    Z = X[:, vary] / std[vary]
    k = Z.shape[1]
    S = Z.T @ Z / n
    mu = np.trace(S) / k  # 1, as the columns are standardized
    Z2 = Z**2
    beta = (np.sum(Z2.T @ Z2) / n - np.sum(S**2)) / (k * n)  # sklearn: (beta_ / n - delta_) / (k n)
    delta = (np.sum(S**2) - 2.0 * mu * np.trace(S) + k * mu**2) / k
    shrinkage = 0.0 if delta <= 0 else float(min(max(beta, 0.0), delta) / delta)
    shrunk = (1.0 - shrinkage) * S + shrinkage * mu * np.eye(k)
    cov[np.ix_(vary, vary)] = shrunk * np.outer(std[vary], std[vary])
    return cov, shrinkage


def fit_population(
    bodies: list[BodyRows], basis: FlexionBasis | KneeHipBasis, ridge: float = RIDGE, label: str = 'population prior'
) -> tuple[CorrectionModel, dict]:
    """The population prior from the training bodies, and a summary (bodies, rows, flexion range, shrinkage).

    The prior's band (core/correction/band.py) is the flexion range of the training rows: outside it the
    curves and their spread hold the edge value.
    """
    if len(bodies) < 2:
        raise ValueError(f'the population fit needs at least 2 bodies, got {len(bodies)}')
    phis = [basis(body.flexion_deg) for body in bodies]
    mean, cov, noise, shrinkage = {}, {}, {}, {}
    for seg in SEGMENTS:
        coefficients, residuals = [], []
        for phi, body in zip(phis, bodies, strict=True):
            W = ridge_fit(phi, body.y[seg], ridge)
            coefficients.append(W.ravel())  # component-major, as CorrectionModel
            residuals.append(body.y[seg] - phi @ W.T)
        coefficients = np.stack(coefficients)
        residuals = np.concatenate(residuals)
        mean[seg] = coefficients.mean(axis=0)
        cov[seg], shrinkage[seg] = ledoit_wolf(coefficients)
        noise[seg] = residuals.T @ residuals / (len(residuals) - len(bodies) * basis.size)
    knee = [b.flexion_deg if np.ndim(b.flexion_deg) == 1 else b.flexion_deg[:, 0] for b in bodies]
    info = {
        'n_bodies': len(bodies),
        'n_rows': int(sum(len(body.flexion_deg) for body in bodies)),
        'flexion_range_deg': [
            float(min(x.min() for x in knee)),
            float(max(x.max() for x in knee)),
        ],
        'ridge': ridge,
        'shrinkage': shrinkage,
        'n_coefficients': N_COMPONENTS * basis.size,
    }
    band = band_of(np.concatenate([b.flexion_deg for b in bodies]))
    return CorrectionModel(basis, mean, cov, noise, label, band), info
