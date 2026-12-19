"""Change errors at matched flexion (M13, council policy: IE change only, varus-valgus qualified).

For two frames i < j of one trial whose first-pass flexions differ by at most tol_deg, the change error of a DOF
is (est_j - est_i) - (true_j - true_i) = e_j - e_i: what a clinician comparing two frames at the same knee angle
(a stress test, a rotation test) would get wrong. A constant offset per body cancels; flexion-dependent bias
mostly cancels; what is left is error that changes between visits of the same angle (hysteresis, slide, noise).
Matching uses the first-pass flexion, the one the estimator sees, not the true flexion.
"""

from __future__ import annotations

import numpy as np

MATCH_TOL_DEG = 2.0


def matched_pairs(flexion_deg, tol_deg: float = MATCH_TOL_DEG) -> tuple[np.ndarray, np.ndarray]:
    """Index arrays (i, j), i < j, of the frames whose flexions (deg, finite) differ by at most tol_deg."""
    x = np.asarray(flexion_deg, dtype=float)
    if tol_deg < 0:
        raise ValueError(f'tol_deg {tol_deg} < 0')
    order = np.flatnonzero(np.isfinite(x))
    order = order[np.argsort(x[order], kind='stable')]
    xs = x[order]
    ends = np.searchsorted(xs, xs + tol_deg, side='right')  # partners of sorted k: k+1 .. ends[k]-1
    counts = ends - np.arange(len(xs)) - 1
    a = np.repeat(np.arange(len(xs)), counts)
    b = a + 1 + (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts))
    i, j = order[a], order[b]
    return np.minimum(i, j), np.maximum(i, j)


def change_errors(errors, flexion_deg, tol_deg: float = MATCH_TOL_DEG) -> np.ndarray:
    """e_j - e_i over the matched pairs of one trial (module docstring); pairs with a non-finite error left out."""
    e = np.asarray(errors, dtype=float)
    i, j = matched_pairs(flexion_deg, tol_deg)
    d = e[j] - e[i]
    return d[np.isfinite(d)]
