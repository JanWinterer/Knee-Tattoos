"""Knee-angle bands for errors per flexion range (M13, user 2026-12-19): where along the arc the error sits."""

from __future__ import annotations

import numpy as np

EDGES_DEG = (-5.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 105.0)
OUTSIDE = 'outside'


def band_names(edges=EDGES_DEG) -> list[str]:
    """'-5..15', '15..30', ... in order."""
    return [f'{lo:g}..{hi:g}' for lo, hi in zip(edges[:-1], edges[1:], strict=True)]


def band_of(flexion_deg, edges=EDGES_DEG) -> np.ndarray:
    """Band name per frame (deg): [lo, hi), the last band closed; OUTSIDE below the first edge, above the last
    or not finite."""
    x = np.asarray(flexion_deg, dtype=float)
    names = np.array([*band_names(edges), OUTSIDE], dtype=object)
    k = np.searchsorted(np.asarray(edges), x, side='right') - 1
    k[x == edges[-1]] = len(edges) - 2
    k[(k < 0) | (k >= len(edges) - 1) | ~np.isfinite(x)] = len(edges) - 1
    return names[k]
