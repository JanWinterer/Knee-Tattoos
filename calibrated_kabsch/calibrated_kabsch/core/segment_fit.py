"""Fits one segment: the rigid motion that carries its calibration positions onto its current positions.

No fit is made, and the result is NaN, when fewer than min_markers tattoos are seen (TOO_FEW) or when they
lie almost on a line (COLLINEAR), because rotation about that line cannot be measured.
Other fitters can be added to FITTERS and chosen by name in EstimatorConfig.

With a RobustConfig that has at least one part on, the fit goes through core/robust/robust_fit (outlier
gates and soft weights) after these two checks. If the robust fit keeps too few tattoos, or only collinear
ones, the status is TOO_FEW_AFTER_GATE or COLLINEAR_AFTER_GATE and the result is NaN. With robust=None or
every part off, the code path is the plain fit, unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.rigid_transforms import apply_T, kabsch
from calibrated_kabsch.core.robust import RobustConfig, RobustFitInfo, robust_fit

MIN_MARKERS = 3
MIN_SPREAD_M = 1e-3
NAN_T = np.full((4, 4), np.nan)

FITTERS = {'kabsch': kabsch}


@dataclass
class SegmentFit:
    """Result of fit_segment_with_info.

    M: (4,4) the segment's motion since calibration, NaN unless status is 'OK'.
    n_used: tattoos known from the calibration and seen in this frame (before any robust rejection).
    rms_mm: rms residual of those n_used tattoos under M, mm (NaN on failure).
    status: OK | TOO_FEW | COLLINEAR | TOO_FEW_AFTER_GATE | COLLINEAR_AFTER_GATE.
    robust_info: what the robust fit did; None when it did not run (plain fit, or a check failed before it).
    """
    M: np.ndarray
    n_used: int
    rms_mm: float
    status: str
    robust_info: RobustFitInfo | None = None


def fit_segment_with_info(P0_seg: dict[int, np.ndarray], Pt_seg: dict[int, np.ndarray], fitter: str = 'kabsch',
                          min_markers: int = MIN_MARKERS, min_spread_m: float = MIN_SPREAD_M,
                          robust: RobustConfig | None = None) -> SegmentFit:
    """Fit one segment and return the details (SegmentFit), including what the robust fit did.

    P0_seg: marker id -> (3,) calibration position, metres. Pt_seg: marker id -> (3,) position now, metres.
    robust: None or a RobustConfig with every part off gives the plain fit with the chosen fitter.
    """
    # tattoos known from the calibration and seen in this frame
    ids = sorted(i for i in P0_seg.keys() & Pt_seg.keys() if np.all(np.isfinite(Pt_seg[i])))
    n = len(ids)
    if n < min_markers:
        return SegmentFit(NAN_T.copy(), n, np.nan, 'TOO_FEW')
    P = np.array([P0_seg[i] for i in ids])  # P: their calibration positions (n,3)
    Q = np.array([Pt_seg[i] for i in ids])  # Q: the same tattoos now (n,3); row i of P and Q is the same tattoo
    # rms spread of the points along their 3 principal directions (m). spread[1] is the second largest: near zero means
    # the points lie almost on a line
    spread = np.linalg.svd(P - P.mean(axis=0), compute_uv=False) / np.sqrt(n)
    if spread[1] < min_spread_m:
        return SegmentFit(NAN_T.copy(), n, np.nan, 'COLLINEAR')
    info = None
    if robust is None or robust.is_plain_kabsch:
        M = FITTERS[fitter](P, Q)  # M: the segment's motion since calibration, Q ~= M applied to P
    else:
        if fitter != 'kabsch':
            raise ValueError(f"The robust fit is built on Kabsch, but fitter is {fitter!r}. Use fitter='kabsch' "
                             'or switch every robust part off.')
        M, info = robust_fit(P, Q, ids, robust, min_markers, min_spread_m)
        if info.status != 'OK':  # too few or collinear tattoos left after the gates: no pose
            return SegmentFit(NAN_T.copy(), n, np.nan, info.status, info)
    # how far each tattoo is from where the rigid motion puts it (skin deformation + noise)
    res = np.linalg.norm(apply_T(M, P) - Q, axis=1)
    return SegmentFit(M, n, float(np.sqrt(np.mean(res ** 2)) * 1000.0), 'OK', info)


def fit_segment(P0_seg: dict[int, np.ndarray], Pt_seg: dict[int, np.ndarray], fitter: str = 'kabsch',
                min_markers: int = MIN_MARKERS, min_spread_m: float = MIN_SPREAD_M,
                robust: RobustConfig | None = None):
    """Returns (M, tattoos used, rms residual in mm, status).

    M maps the calibration positions onto the current ones. It is NaN unless the status is 'OK'.
    For the robust fit's details use fit_segment_with_info.
    """
    fit = fit_segment_with_info(P0_seg, Pt_seg, fitter, min_markers, min_spread_m, robust)
    return fit.M, fit.n_used, fit.rms_mm, fit.status
