"""Coverage of posterior bands (M13, E4): the share of frames whose true error lies inside the central band of a
Gaussian with the posterior sd. Honest bands give coverage near the nominal level on held-out bodies."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

LEVELS = (0.68, 0.95)


def z_of(level: float) -> float:
    """Half-width of the central band holding `level` of a standard normal (0.68 -> 0.994, 0.95 -> 1.960)."""
    if not 0 < level < 1:
        raise ValueError(f'level {level} not in (0, 1)')
    return float(norm.ppf(0.5 + level / 2))


def coverage(errors, sd, level: float) -> tuple[float, int]:
    """(share of frames with |error| <= z * sd, frames counted). Frames with a non-finite error or sd are left out;
    NaN share if none is left. sd 0 counts as a band of width 0."""
    e, s = np.asarray(errors, dtype=float), np.asarray(sd, dtype=float)
    if e.shape != s.shape:
        raise ValueError(f'errors {e.shape} and sd {s.shape} differ in shape')
    ok = np.isfinite(e) & np.isfinite(s)
    if not ok.any():
        return np.nan, 0
    return float(np.mean(np.abs(e[ok]) <= z_of(level) * s[ok])), int(ok.sum())
