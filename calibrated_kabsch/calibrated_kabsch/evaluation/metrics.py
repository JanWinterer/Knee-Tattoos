"""Pose errors against ground truth, always estimate minus truth.

split_errors divides the error by cause:
    estimation  estimate from the true tattoo positions, minus truth (what the rigid model misses)
    tracking    estimate from the tracked positions, minus the estimate from the true positions (the camera)
    total       estimate from the tracked positions, minus truth
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import rot_error_deg

SOURCE_NAMES = {'estimation': 'Estimation (skin drift)', 'tracking': 'Tracking (camera)', 'total': 'Total'}


def pose_errors(T_est: np.ndarray, T_true: np.ndarray, side: str) -> pd.DataFrame:
    """Per-frame errors, estimate minus truth. Frames where the estimate failed are NaN."""
    T_est = np.asarray(T_est, dtype=float)
    T_true = np.asarray(T_true, dtype=float)
    est = knee_angles.decompose(T_est, side)
    true = knee_angles.decompose(T_true, side)
    ok = np.isfinite(T_est).all(axis=(1, 2))
    geo = np.full(len(T_est), np.nan)
    trans = np.full(len(T_est), np.nan)
    for i in np.flatnonzero(ok):
        # geodesic: the single rotation angle between estimate and truth
        geo[i] = rot_error_deg(T_est[i, :3, :3], T_true[i, :3, :3])
        # distance between estimated and true tibia origin, femur coordinates, mm
        trans[i] = np.linalg.norm(T_est[i, :3, 3] - T_true[i, :3, 3]) * 1000.0
    df = pd.DataFrame({'frame': np.arange(len(T_est)), 'geodesic_deg': geo, 'trans_mm': trans})
    for k in knee_angles.DOF:
        df[k] = est[k] - true[k]  # signed error per clinical value
    return df


def summary(errors: pd.DataFrame) -> pd.DataFrame:
    """median, p95 and max of |error| per column, plus the number of valid frames."""
    cols = [c for c in errors.columns if c != 'frame']
    a = errors[cols].abs()
    return pd.DataFrame({'median': a.median(), 'p95': a.quantile(0.95), 'max': a.max(), 'n_frames': a.count()})


def split_errors(T_clean: np.ndarray, T_tracked: np.ndarray, T_true: np.ndarray, side: str) -> dict:
    """Pose error split by cause (see module docstring). Angles and shifts per DOF are signed."""
    errs = {'estimation': pose_errors(T_clean, T_true, side), 'total': pose_errors(T_tracked, T_true, side)}
    trk = errs['total'].copy()
    for k in knee_angles.DOF:
        trk[k] = errs['total'][k] - errs['estimation'][k]  # (tracked - truth) - (clean - truth) = tracked - clean
    # frames where both estimates exist
    ok = np.isfinite(T_tracked).all(axis=(1, 2)) & np.isfinite(T_clean).all(axis=(1, 2))
    trk['geodesic_deg'] = [
        rot_error_deg(a[:3, :3], b[:3, :3]) if o else np.nan for a, b, o in zip(T_tracked, T_clean, ok, strict=True)
    ]
    trk['trans_mm'] = np.where(ok, np.linalg.norm(T_tracked[:, :3, 3] - T_clean[:, :3, 3], axis=1) * 1000, np.nan)
    errs['tracking'] = trk
    return {k: errs[k] for k in SOURCE_NAMES}


def marker_errors(tracked: dict, true_points: dict, frames: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: median and max 3D distance between tracked and true tattoo positions (mm)."""
    med, mx = [], []
    for f in frames:
        d = [
            np.linalg.norm(x - true_points[f][mid]) * 1000
            for mid, x in tracked.get(f, {}).items()
            if mid in true_points.get(f, {})
        ]
        med.append(np.median(d) if d else np.nan)
        mx.append(np.max(d) if d else np.nan)
    return np.array(med), np.array(mx)
