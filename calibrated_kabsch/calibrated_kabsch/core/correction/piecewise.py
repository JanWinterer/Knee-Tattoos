"""Holds only (user, 2026-12-18; MASTER_PLAN 5.5): one body's correction piecewise linear between its holds in
se(3) log coordinates, per component, holding the edge value outside them. No population and no prior.

It predicts and corrects like CorrectionModel: predict gives the curve (N, 6) and a zero covariance (one body,
no spread between bodies); correct applies B_hat = K @ se3_exp(curve). Its band (band.py) is the range of the
holds' flexions. Holds closer than SAME_FLEXION_DEG are averaged first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.se3 import se3_exp

N_COMPONENTS = 6  # rx, ry, rz (rad), tx, ty, tz (m), as model.N_COMPONENTS
SAME_FLEXION_DEG = 1e-6


@dataclass(frozen=True)
class PiecewiseLinearCorrection:
    """flexion_deg (H,) strictly increasing; y per segment (H, 6) twists at those flexions."""

    flexion_deg: np.ndarray
    y: dict[str, np.ndarray]
    label: str
    band: FlexionBand

    @classmethod
    def from_holds(cls, flexion_deg, y: dict[str, np.ndarray], label: str) -> PiecewiseLinearCorrection:
        """From H holds: their flexions (H,) deg and twists per segment (H, 6), in any order."""
        x = np.asarray(flexion_deg, dtype=float).reshape(-1)
        if not len(x) or not np.isfinite(x).all():
            raise ValueError(f'holds only needs at least one hold with a finite flexion, got {x.tolist()}')
        ys = {seg: np.asarray(v, dtype=float).reshape(len(x), N_COMPONENTS) for seg, v in y.items()}
        order = np.argsort(x, kind='stable')
        groups = [[order[0]]]
        for i in order[1:]:
            if x[i] - x[groups[-1][0]] <= SAME_FLEXION_DEG:
                groups[-1].append(i)
            else:
                groups.append([i])
        flexion = np.array([x[g].mean() for g in groups])
        curve = {seg: np.stack([v[g].mean(axis=0) for g in groups]) for seg, v in ys.items()}
        return cls(flexion, curve, label, FlexionBand.of(flexion))

    @property
    def segments(self) -> list[str]:
        return list(self.y)

    def predict(self, segment: str, flexion_deg) -> tuple[np.ndarray, np.ndarray]:
        """Curve (N, 6) at the flexions (deg), the edge value outside the holds (NaN stays NaN), and a zero
        covariance (N, 6, 6)."""
        x = np.asarray(flexion_deg, dtype=float).reshape(-1)
        y = self.y[segment]
        mean = np.column_stack([np.interp(x, self.flexion_deg, y[:, i]) for i in range(N_COMPONENTS)])
        return mean, np.zeros((len(x), N_COMPONENTS, N_COMPONENTS))

    def correct(self, K: dict[str, np.ndarray], flexion_deg) -> dict[str, np.ndarray]:
        """Corrected bone poses K @ se3_exp(curve) per segment; K (P, 4, 4), flexion (P,) deg."""
        return {seg: K[seg] @ se3_exp(self.predict(seg, flexion_deg)[0]) for seg in K}
