"""Estimates the tibia pose relative to the femur, one frame at a time.

For each segment the current tattoo positions are fitted to their calibration positions, giving the
segment's motion M, and the bone is assumed to have moved the same way: B = M @ B0. The knee pose is then
T_FT = inv(B_femur) @ B_tibia. Frames are independent of each other. If a segment cannot be fitted, the
frame gets that segment's status and NaN values.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration import Calibration
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.segment_fit import MIN_MARKERS, MIN_SPREAD_M, NAN_T, fit_segment
from calibrated_kabsch.core.segments import SEGMENTS, SegmentMap, usable_points


@dataclass(frozen=True)
class EstimatorConfig:
    fitter: str = 'kabsch'                 # a key of segment_fit.FITTERS
    min_markers: int = MIN_MARKERS
    min_spread_m: float = MIN_SPREAD_M


@dataclass
class PoseResult:
    T_FT: np.ndarray                                         # (4,4), NaN on failure
    B: dict[str, np.ndarray] = field(default_factory=dict)   # bone frames now, same coordinates as the markers
    n_used: dict[str, int] = field(default_factory=dict)
    rms_mm: dict[str, float] = field(default_factory=dict)
    status: str = 'FAIL'                                     # OK | TOO_FEW | COLLINEAR | FAIL


def estimate_frame(markers_t: dict[int, np.ndarray], segment_map: SegmentMap, calib: Calibration,
                   config: EstimatorConfig = EstimatorConfig()) -> PoseResult:
    """Tibia-in-femur pose for one frame. markers_t: marker id -> (3,) in the calibration's coordinates."""
    result = PoseResult(T_FT=NAN_T.copy())
    status = 'OK'
    for seg in SEGMENTS:
        P0, B0 = calib.reference(seg)  # P0: tattoo positions at calibration, B0: bone frame at calibration
        # M: how this segment's tattoos moved since calibration
        M, n, rms, st = fit_segment(P0, usable_points(markers_t, segment_map, seg), config.fitter,
                                    config.min_markers, config.min_spread_m)
        result.n_used[seg] = n
        result.rms_mm[seg] = rms
        result.B[seg] = M @ B0  # the bone is assumed to move like its tattoos: bone frame now
        if st != 'OK' and status == 'OK':  # the frame takes the first failing segment's status
            status = st
    result.status = status
    if status == 'OK':
        # tibia frame in femur coordinates (camera coordinates cancel out)
        result.T_FT = inv_T(result.B['FEMUR']) @ result.B['TIBIA']
    return result


def results_table(frames: list[int], results: list[PoseResult], side: str) -> pd.DataFrame:
    """One row per frame: the six DOF, tattoos used and rms residual per segment, status, and T_FT
    as columns T_00 .. T_33."""
    T = np.stack([r.T_FT for r in results]) if results else np.zeros((0, 4, 4))
    # six clinical values for all frames at once; NaN poses give NaN
    dof = knee_angles.decompose(T, side) if results else {k: [] for k in knee_angles.DOF}
    df = pd.DataFrame({'frame': frames, **dof})
    df['n_markers_femur'] = [r.n_used['FEMUR'] for r in results]
    df['n_markers_tibia'] = [r.n_used['TIBIA'] for r in results]
    df['rms_femur_mm'] = [r.rms_mm['FEMUR'] for r in results]
    df['rms_tibia_mm'] = [r.rms_mm['TIBIA'] for r in results]
    df['status'] = [r.status for r in results]
    for i in range(4):
        for j in range(4):
            df[f'T_{i}{j}'] = T[:, i, j]
    return df


def estimate_sequence(markers: dict[int, dict[int, np.ndarray]], segment_map: SegmentMap, calib: Calibration,
                      config: EstimatorConfig = EstimatorConfig()) -> pd.DataFrame:
    """Run estimate_frame on every frame (sorted) and collect one row per frame."""
    frames = sorted(markers)
    return results_table(frames, [estimate_frame(markers[f], segment_map, calib, config) for f in frames], calib.side)


def T_from_df(df: pd.DataFrame) -> np.ndarray:
    """(P,4,4) T_FT stack from the T_00 .. T_33 columns of an estimate_sequence frame."""
    cols = [f'T_{i}{j}' for i in range(4) for j in range(4)]
    return df[cols].to_numpy().reshape(-1, 4, 4)
