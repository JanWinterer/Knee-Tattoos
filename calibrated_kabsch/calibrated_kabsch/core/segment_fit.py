"""Fits one segment: the rigid motion that carries its calibration positions onto its current positions.

No fit is made, and the result is NaN, when fewer than min_markers tattoos are seen (TOO_FEW) or when they
lie almost on a line (COLLINEAR), because rotation about that line cannot be measured.
Other fitters can be added to FITTERS and chosen by name in EstimatorConfig.
"""
from __future__ import annotations

import numpy as np

from calibrated_kabsch.core.rigid_transforms import apply_T, kabsch

MIN_MARKERS = 3
MIN_SPREAD_M = 1e-3
NAN_T = np.full((4, 4), np.nan)

FITTERS = {'kabsch': kabsch}


def fit_segment(P0_seg: dict[int, np.ndarray], Pt_seg: dict[int, np.ndarray], fitter: str = 'kabsch',
                min_markers: int = MIN_MARKERS, min_spread_m: float = MIN_SPREAD_M):
    """Returns (M, tattoos used, rms residual in mm, status).

    M maps the calibration positions onto the current ones. It is NaN unless the status is 'OK'.
    """
    # tattoos known from the calibration and seen in this frame
    ids = sorted(i for i in P0_seg.keys() & Pt_seg.keys() if np.all(np.isfinite(Pt_seg[i])))
    n = len(ids)
    if n < min_markers:
        return NAN_T.copy(), n, np.nan, 'TOO_FEW'
    P = np.array([P0_seg[i] for i in ids])  # P: their calibration positions (n,3)
    Q = np.array([Pt_seg[i] for i in ids])  # Q: the same tattoos now (n,3); row i of P and Q is the same tattoo
    # rms spread of the points along their 3 principal directions (m). spread[1] is the second largest: near zero means
    # the points lie almost on a line
    spread = np.linalg.svd(P - P.mean(axis=0), compute_uv=False) / np.sqrt(n)
    if spread[1] < min_spread_m:
        return NAN_T.copy(), n, np.nan, 'COLLINEAR'
    M = FITTERS[fitter](P, Q)  # M: the segment's motion since calibration, Q ~= M applied to P
    # how far each tattoo is from where the rigid motion puts it (skin deformation + noise)
    res = np.linalg.norm(apply_T(M, P) - Q, axis=1)
    return M, n, float(np.sqrt(np.mean(res ** 2)) * 1000.0), 'OK'
