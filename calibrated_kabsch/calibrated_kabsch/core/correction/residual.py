"""Residual on straight lines: prior plus holds = L(flexion) + r(flexion).

L is the piecewise-linear holds-only curve through the body's holds (piecewise.py: the reference hold included,
edge value held outside). r is a learned residual: per K (extra holds besides the reference hold) a Gaussian prior
over spline coefficients (model.py), fitted on training bodies as r = y - L_K with their own holds. At a body's
holds the residual is 0 by construction; the posterior (posterior.fine_tune) conditions on those zeros.

Prior strength: tau scales the residual as a whole, covariance x tau and mean x sqrt(tau) (a residual draw times
sqrt(tau)), and the residual noise is times noise_scale. tau = 1 is the fitted prior; tau = 0 is exactly holds
only (no residual, and the band of the holds). Per K: per_k gives each K its own tau and noise
scale; with per_k set, a K without one is refused.

Per DOF: tau and the noise scale may each be 6 values, one per twist component (rx flexion,
ry varus, rz internal rotation, tx, ty, tz; the bone's own anatomical frame): component d of a residual draw times
sqrt(tau_d), so mean_d x sqrt(tau_d), covariance block (i, j) x sqrt(tau_i tau_j), noise (i, j) x sqrt(s_i s_j).
tau_d = 0: component d of prior plus holds is holds only's exactly. One value is the scalar scaling above.

With the hip as a second input (hip.py) L is the surface through the holds, and every flexion_deg here is (N, 2) rows
(knee, hip).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.hip import HoldSurface, KneeHipBand
from calibrated_kabsch.core.correction.model import N_COMPONENTS, CorrectionModel
from calibrated_kabsch.core.correction.piecewise import PiecewiseLinearCorrection
from calibrated_kabsch.core.correction.posterior import fine_tune, hold_log_likelihood
from calibrated_kabsch.core.correction.se3 import se3_exp

Strength = float | tuple[float, ...]  # one value, or one per twist component (N_COMPONENTS)
Line = PiecewiseLinearCorrection | HoldSurface


def as_strength(value) -> Strength:
    """A float, or a tuple of N_COMPONENTS floats; anything else refused."""
    v = np.asarray(value, dtype=float)
    if v.ndim == 0:
        return float(v)
    if v.shape != (N_COMPONENTS,):
        raise ValueError(f'a prior strength is one value or {N_COMPONENTS}, got shape {v.shape}')
    return tuple(float(x) for x in v)


def strength_text(value: Strength) -> str:
    return f'{value:g}' if isinstance(value, float) else '[' + ', '.join(f'{x:g}' for x in value) + ']'


def is_zero(tau: Strength) -> bool:
    """Every component 0: holds only."""
    return bool(np.all(np.asarray(tau) == 0))


@dataclass(frozen=True)
class ResidualCorrection:
    """One body's correction: the line through its holds plus the residual posterior (None: holds only)."""

    line: Line
    residual: CorrectionModel | None
    label: str

    @property
    def segments(self) -> list[str]:
        return self.line.segments

    @property
    def band(self) -> FlexionBand | KneeHipBand:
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


def through_holds(flexion_deg, y: dict[str, np.ndarray], label: str) -> Line:
    """L: straight lines through holds at flexions (H,), the surface through holds at rows (knee, hip) (H, 2)."""
    kind = PiecewiseLinearCorrection if np.ndim(flexion_deg) == 1 else HoldSurface
    return kind.from_holds(flexion_deg, y, label)


def holds_residual(line: Line, flexion_deg, y: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """y - L at the given flexions, per segment (N, 6)."""
    return {
        seg: np.asarray(v, dtype=float).reshape(-1, N_COMPONENTS) - line.predict(seg, flexion_deg)[0]
        for seg, v in y.items()
    }


@dataclass(frozen=True)
class ResidualPrior:
    """K -> residual prior as fitted (mean, cov, noise per segment), with the prior strength tau and noise scale:
    one pair for every K, or per_k, K -> (tau, noise scale). Each value is one float or one per DOF (6)."""

    models: dict[int, CorrectionModel]
    label: str
    tau: Strength = 1.0
    noise_scale: Strength = 1.0
    info: dict = field(default_factory=dict, compare=False)
    per_k: dict[int, tuple[Strength, Strength]] = field(default_factory=dict)

    def __post_init__(self):
        if not self.models:
            raise ValueError('a residual prior needs a model for at least one K')
        for tau, s in [(self.tau, self.noise_scale), *self.per_k.values()]:
            t, n = np.asarray(as_strength(tau)), np.asarray(as_strength(s))
            if not (np.isfinite(t).all() and (t >= 0).all() and np.isfinite(n).all() and (n > 0).all()):
                raise ValueError(f'tau {tau} must be >= 0 and noise_scale {s} > 0, all finite')

    @property
    def hip(self) -> bool:
        """True for a prior over knee and hip."""
        return isinstance(next(iter(self.models.values())).band, KneeHipBand)

    def scaled(self, tau: Strength, noise_scale: Strength = 1.0, label: str | None = None) -> ResidualPrior:
        """The same fitted models with this prior strength and noise scale for every K (not compounded)."""
        tau, noise_scale = as_strength(tau), as_strength(noise_scale)
        text = f'tau {strength_text(tau)}, noise scale {strength_text(noise_scale)}'
        label = label if label is not None else f'{self.label}; {text}'
        return ResidualPrior(dict(self.models), label, tau, noise_scale, self.info)

    def scaled_per_k(self, strengths: dict[int, tuple[Strength, Strength]], label: str | None = None) -> ResidualPrior:
        """The same fitted models with K -> (tau, noise scale); a K not in strengths is refused later."""
        unknown = sorted(set(strengths) - set(self.models))
        if unknown:
            raise KeyError(f'strengths for K = {unknown}, but the prior is fitted for {sorted(self.models)}')
        strengths = {int(k): (as_strength(t), as_strength(s)) for k, (t, s) in strengths.items()}
        text = ', '.join(
            f'K = {k}: tau {strength_text(t)}, s {strength_text(s)}' for k, (t, s) in sorted(strengths.items())
        )
        label = label if label is not None else f'{self.label}; {text}'
        return ResidualPrior(dict(self.models), label, info=self.info, per_k=strengths)

    def strength(self, k: int) -> tuple[Strength, Strength]:
        """(tau, noise scale) of the K-th prior."""
        if not self.per_k:
            return self.tau, self.noise_scale
        if k not in self.per_k:
            raise KeyError(f'no prior strength for K = {k}; set for {sorted(self.per_k)}')
        return self.per_k[k]

    def model(self, k: int) -> CorrectionModel:
        """The K-th residual prior with its tau and noise scale applied (module docstring; tau not all 0)."""
        if k not in self.models:
            raise KeyError(f'no residual prior for K = {k}; fitted for {sorted(self.models)}')
        m = self.models[k]
        tau, noise_scale = self.strength(k)
        if isinstance(tau, float):
            root = np.sqrt(tau)
            mean = {seg: root * v for seg, v in m.mean.items()}
            cov = {seg: tau * c for seg, c in m.cov.items()}
        else:
            root = np.repeat(np.sqrt(tau), m.basis.size)  # component-major, as vec(W)
            mean = {seg: root * v for seg, v in m.mean.items()}
            cov = {seg: c * np.outer(root, root) for seg, c in m.cov.items()}
        if isinstance(noise_scale, float):
            noise = {seg: noise_scale * n for seg, n in m.noise.items()}
        else:
            root_s = np.sqrt(noise_scale)
            noise = {seg: n * np.outer(root_s, root_s) for seg, n in m.noise.items()}
        return CorrectionModel(m.basis, mean, cov, noise, m.label, m.band)

    def posterior(
        self,
        flexion_deg,
        y: dict[str, np.ndarray],
        label: str | None = None,
        meas_cov: dict[str, np.ndarray] | None = None,
    ) -> ResidualCorrection:
        """L through the holds (the reference hold first, then the K extra holds) plus the K-th residual posterior,
        K = len(holds) - 1. tau = 0 (every DOF): holds only; tau_d = 0: component d is holds only's.
        meas_cov: segment -> (6, 6) measurement covariance of a hold for the residual (None: exact holds)."""
        x = np.atleast_1d(np.asarray(flexion_deg, dtype=float))
        label = label if label is not None else f'{self.label}; reference hold and {len(x) - 1} extra holds'
        line = through_holds(x, y, f'{label}: line')
        if is_zero(self.strength(len(x) - 1)[0]):
            return ResidualCorrection(line, None, label)
        residual = fine_tune(
            self.model(len(x) - 1), x, holds_residual(line, x, y), meas_cov=meas_cov, label=f'{label}: residual'
        )
        return ResidualCorrection(line, residual, label)

    def hold_log_likelihood(self, flexion_deg, y: dict[str, np.ndarray], ks=None) -> float:
        """Summed over ks (default: every fitted K; each capped at len(holds) - 1): log p(residuals of every given
        hold to the line through the first K + 1) under the K-th prior. Holds in order: the reference hold first.
        Fits the noise scale."""
        x = np.atleast_1d(np.asarray(flexion_deg, dtype=float))
        total = 0.0
        for k in sorted(self.models) if ks is None else ks:
            k = min(k, len(x) - 1)
            if is_zero(self.strength(k)[0]):
                raise ValueError(f'tau 0 at K = {k} has no residual likelihood')
            line = through_holds(x[: k + 1], {s: v[: k + 1] for s, v in y.items()}, 'line')
            total += hold_log_likelihood(self.model(k), x, holds_residual(line, x, y))
        return total
