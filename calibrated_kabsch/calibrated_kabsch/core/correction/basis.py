"""Basis of the correction curve: a cubic B-spline in knee flexion (MASTER_PLAN 4.2).

The knots are clamped (the end knots repeat degree + 1 times), so the basis functions sum to 1 everywhere
between the first and the last knot. A flexion outside that range is clamped to it: the curve stays flat
beyond the knots. With knots 0, 30, 60, 90, 120 deg there are 7 functions. M9 adds the hip terms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline

DEFAULT_KNOTS_DEG = (0.0, 30.0, 60.0, 90.0, 120.0)


@dataclass(frozen=True)
class FlexionBasis:
    """Cubic B-spline in flexion. knots_deg: increasing, at least 2."""

    knots_deg: tuple[float, ...] = DEFAULT_KNOTS_DEG
    degree: int = 3

    def __post_init__(self):
        knots = np.asarray(self.knots_deg, dtype=float)
        if len(knots) < 2 or np.any(np.diff(knots) <= 0):
            raise ValueError(f'knots_deg {self.knots_deg} must increase, at least 2 of them')
        if self.degree < 1:
            raise ValueError(f'degree {self.degree}, expected at least 1')

    @property
    def size(self) -> int:
        """Number of basis functions p."""
        return len(self.knots_deg) + self.degree - 1

    @property
    def knot_vector(self) -> np.ndarray:
        knots = np.asarray(self.knots_deg, dtype=float)
        return np.r_[[knots[0]] * self.degree, knots, [knots[-1]] * self.degree]

    def __call__(self, flexion_deg) -> np.ndarray:
        """(N,) flexion in deg -> (N, p) basis values; a NaN flexion gives a NaN row."""
        x = np.atleast_1d(np.asarray(flexion_deg, dtype=float))
        out = np.full((len(x), self.size), np.nan)
        ok = np.isfinite(x)
        if ok.any():
            clamped = np.clip(x[ok], self.knots_deg[0], self.knots_deg[-1])
            out[ok] = BSpline.design_matrix(clamped, self.knot_vector, self.degree).toarray()
        return out

    def to_dict(self) -> dict:
        return {'kind': 'flexion_bspline', 'knots_deg': list(self.knots_deg), 'degree': self.degree}
