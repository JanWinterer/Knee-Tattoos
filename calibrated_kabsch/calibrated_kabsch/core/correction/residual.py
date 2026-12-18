"""Residual on straight lines (user, 2026-12-18; MASTER_PLAN 5.5): prior plus holds = L(flexion) + r(flexion).

L is the piecewise-linear holds-only curve through the body's holds (piecewise.py: the reference hold included,
edge value held outside). r is a learned residual: per K (extra holds besides the reference hold) a Gaussian prior
over spline coefficients (model.py), fitted on training bodies as r = y - L_K with their own holds. At a body's
holds the residual is 0 by construction; the posterior (posterior.fine_tune) conditions on those zeros.

Prior strength: tau scales the residual as a whole, covariance x tau and mean x sqrt(tau) (a residual draw times
sqrt(tau)), and the residual noise is times noise_scale. tau = 1 is the fitted prior; tau = 0 is exactly holds
only (no residual, and the band of the holds). Per K (user, 2026-12-18): per_k gives each K its own tau and noise
scale; with per_k set, a K without one is refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.model import N_COMPONENTS, CorrectionModel
from calibrated_kabsch.core.correction.piecewise import PiecewiseLinearCorrection
from calibrated_kabsch.core.correction.posterior import fine_tune, hold_log_likelihood
from calibrated_kabsch.core.correction.se3 import se3_exp


@dataclass(frozen=True)
class ResidualCorrection:
    """One body's correction: the line through its holds plus the residual posterior (None: holds only)."""

    line: PiecewiseLinearCorrection
    residual: CorrectionModel | None
    label: str

    @property
    def segments(self) -> list[str]:
        return self.line.segments

    @property
    def band(self) -> FlexionBand:
        """The holds' range, joined with the residual's band (its training range) when there is a residual."""
        return self.line.band if self.residual is None else self.line.band.union(self.residual.band)

    def predict(self, segment: str, flexion_deg) -> tuple[np.ndarray, np.ndarray]:
        """Curve L + r (N, 6) at the flexions (deg) and the residual's between-body covariance (N, 6, 6)."""
        mean, cov = self.line.predict(segment, flexion_deg)
        if self.residual is None:
            return mean, cov
        r_mean, r_cov = self.residual.predict(segment, flexion_deg)
        return mean + r_mean, r_cov

    def correct(self, K: dict[str, np.ndarray], flexion_deg) -> dict[str, np.ndarray]:
        """Corrected bone poses K @ se3_exp(L + r) per segment; K (P, 4, 4), flexion (P,) deg."""
        return {seg: K[seg] @ se3_exp(self.predict(seg, flexion_deg)[0]) for seg in K}


def holds_residual(line: PiecewiseLinearCorrection, flexion_deg, y: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """y - L at the given flexions, per segment (N, 6)."""
    return {
        seg: np.asarray(v, dtype=float).reshape(-1, N_COMPONENTS) - line.predict(seg, flexion_deg)[0]
        for seg, v in y.items()
    }


@dataclass(frozen=True)
class ResidualPrior:
    """K -> residual prior as fitted (mean, cov, noise per segment), with the prior strength tau and noise scale:
    one pair for every K, or per_k, K -> (tau, noise scale)."""

    models: dict[int, CorrectionModel]
    label: str
    tau: float = 1.0
    noise_scale: float = 1.0
    info: dict = field(default_factory=dict, compare=False)
    per_k: dict[int, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self):
        if not self.models:
            raise ValueError('a residual prior needs a model for at least one K')
        for tau, s in [(self.tau, self.noise_scale), *self.per_k.values()]:
            if not (np.isfinite(tau) and tau >= 0 and np.isfinite(s) and s > 0):
                raise ValueError(f'tau {tau} must be >= 0 and noise_scale {s} > 0, both finite')

    def scaled(self, tau: float, noise_scale: float = 1.0, label: str | None = None) -> ResidualPrior:
        """The same fitted models with this prior strength and noise scale for every K (not compounded)."""
        label = label if label is not None else f'{self.label}; tau {tau:g}, noise scale {noise_scale:g}'
        return ResidualPrior(dict(self.models), label, float(tau), float(noise_scale), self.info)

    def scaled_per_k(self, strengths: dict[int, tuple[float, float]], label: str | None = None) -> ResidualPrior:
        """The same fitted models with K -> (tau, noise scale); a K not in strengths is refused later."""
        unknown = sorted(set(strengths) - set(self.models))
        if unknown:
            raise KeyError(f'strengths for K = {unknown}, but the prior is fitted for {sorted(self.models)}')
        strengths = {int(k): (float(t), float(s)) for k, (t, s) in strengths.items()}
        text = ', '.join(f'K = {k}: tau {t:g}, s {s:g}' for k, (t, s) in sorted(strengths.items()))
        label = label if label is not None else f'{self.label}; {text}'
        return ResidualPrior(dict(self.models), label, info=self.info, per_k=strengths)

    def strength(self, k: int) -> tuple[float, float]:
        """(tau, noise scale) of the K-th prior."""
        if not self.per_k:
            return self.tau, self.noise_scale
        if k not in self.per_k:
            raise KeyError(f'no prior strength for K = {k}; set for {sorted(self.per_k)}')
        return self.per_k[k]

    def model(self, k: int) -> CorrectionModel:
        """The K-th residual prior with its tau and noise scale applied (tau > 0)."""
        if k not in self.models:
            raise KeyError(f'no residual prior for K = {k}; fitted for {sorted(self.models)}')
        m = self.models[k]
        tau, noise_scale = self.strength(k)
        root = np.sqrt(tau)
        mean = {seg: root * v for seg, v in m.mean.items()}
        cov = {seg: tau * c for seg, c in m.cov.items()}
        noise = {seg: noise_scale * n for seg, n in m.noise.items()}
        return CorrectionModel(m.basis, mean, cov, noise, m.label, m.band)

    def posterior(self, flexion_deg, y: dict[str, np.ndarray], label: str | None = None) -> ResidualCorrection:
        """L through the holds (the reference hold first, then the K extra holds) plus the K-th residual posterior,
        K = len(holds) - 1. tau = 0: holds only."""
        x = np.atleast_1d(np.asarray(flexion_deg, dtype=float))
        label = label if label is not None else f'{self.label}; reference hold and {len(x) - 1} extra holds'
        line = PiecewiseLinearCorrection.from_holds(x, y, label=f'{label}: line')
        if self.strength(len(x) - 1)[0] == 0:
            return ResidualCorrection(line, None, label)
        residual = fine_tune(self.model(len(x) - 1), x, holds_residual(line, x, y), label=f'{label}: residual')
        return ResidualCorrection(line, residual, label)

    def hold_log_likelihood(self, flexion_deg, y: dict[str, np.ndarray], ks=None) -> float:
        """Summed over ks (default: every fitted K; each capped at len(holds) - 1): log p(residuals of every given
        hold to the line through the first K + 1) under the K-th prior. Holds in order: the reference hold first.
        Fits the noise scale."""
        x = np.atleast_1d(np.asarray(flexion_deg, dtype=float))
        total = 0.0
        for k in sorted(self.models) if ks is None else ks:
            k = min(k, len(x) - 1)
            if self.strength(k)[0] == 0:
                raise ValueError(f'tau 0 at K = {k} has no residual likelihood')
            line = PiecewiseLinearCorrection.from_holds(x[: k + 1], {s: v[: k + 1] for s, v in y.items()}, 'line')
            total += hold_log_likelihood(self.model(k), x, holds_residual(line, x, y))
        return total
