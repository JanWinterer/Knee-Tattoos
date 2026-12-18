"""The correction model (MASTER_PLAN 4.2): per body y = W phi(x) + e, vec(W) ~ N(mean, cov), e ~ N(0, noise).

y (6,) per segment is a twist (core/correction/se3.py: rotation vector in rad, translation part in m), phi(x)
the basis (p,) (basis.py). Coefficients are stored component-major: vec(W) = [W[0, :], ..., W[5, :]] (6p,),
with W (6, p). predict gives the curve's mean and how much the curve varies between bodies (cov, without the
residual noise). correct applies it: B_hat = K @ se3_exp(mean). With a band (band.py) the curve holds its edge
value outside the flexion range it was fitted on. M10 adds save and load, M11 the estimator hook.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.se3 import se3_exp

N_COMPONENTS = 6  # rx, ry, rz (rad), tx, ty, tz (m)


def design(phi: np.ndarray) -> np.ndarray:
    """(N, p) basis rows -> (6N, 6p) design matrix of vec(W): row 6n + i holds phi_n in block i."""
    phi = np.asarray(phi, dtype=float)
    n, p = phi.shape
    out = np.zeros((n, N_COMPONENTS, N_COMPONENTS, p))
    for i in range(N_COMPONENTS):
        out[:, i, i, :] = phi
    return out.reshape(n * N_COMPONENTS, N_COMPONENTS * p)


@dataclass(frozen=True)
class CorrectionModel:
    """Population prior or one body's posterior. Per segment: mean (6p,), cov (6p, 6p), noise (6, 6).
    band: the flexion range it was fitted on (band.py); None: no data yet (a flat prior), no clamping."""

    basis: FlexionBasis
    mean: dict[str, np.ndarray]
    cov: dict[str, np.ndarray]
    noise: dict[str, np.ndarray]
    label: str
    band: FlexionBand | None = None

    def __post_init__(self):
        size = N_COMPONENTS * self.basis.size
        for seg in self.mean:
            shapes = (np.shape(self.mean[seg]), np.shape(self.cov[seg]), np.shape(self.noise[seg]))
            if shapes != ((size,), (size, size), (N_COMPONENTS, N_COMPONENTS)):
                raise ValueError(
                    f'{seg}: mean, cov, noise shapes {shapes}, expected ({size},), ({size}, {size}), (6, 6)'
                )

    @property
    def segments(self) -> list[str]:
        return list(self.mean)

    def predict(self, segment: str, flexion_deg) -> tuple[np.ndarray, np.ndarray]:
        """Curve mean (N, 6) and its between-body covariance (N, 6, 6) at the flexions (deg); outside the band,
        those of its nearest edge."""
        phi = self.basis(flexion_deg if self.band is None else self.band.clamp(flexion_deg))
        p = self.basis.size
        mean = phi @ self.mean[segment].reshape(N_COMPONENTS, p).T
        blocks = self.cov[segment].reshape(N_COMPONENTS, p, N_COMPONENTS, p)
        cov = np.einsum('na,iajb,nb->nij', phi, blocks, phi)
        return mean, cov

    def scaled(self, tau: float, noise_scale: float = 1.0, label: str | None = None) -> CorrectionModel:
        """The same model with its covariance times tau (prior strength, MASTER_PLAN 5.5) and its noise times
        noise_scale, every segment; mean and band unchanged."""
        if not (np.isfinite(tau) and tau > 0 and np.isfinite(noise_scale) and noise_scale > 0):
            raise ValueError(f'tau {tau} and noise_scale {noise_scale} must be finite and positive')
        cov = {seg: tau * c for seg, c in self.cov.items()}
        noise = {seg: noise_scale * n for seg, n in self.noise.items()}
        label = label if label is not None else f'{self.label}; tau {tau:g}, noise scale {noise_scale:g}'
        return CorrectionModel(self.basis, dict(self.mean), cov, noise, label, self.band)

    def correct(self, K: dict[str, np.ndarray], flexion_deg) -> dict[str, np.ndarray]:
        """Corrected bone poses K @ se3_exp(predicted mean) per segment; K (P, 4, 4), flexion (P,) deg."""
        return {seg: K[seg] @ se3_exp(self.predict(seg, flexion_deg)[0]) for seg in K}
