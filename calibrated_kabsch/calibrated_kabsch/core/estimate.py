"""Estimates the tibia pose relative to the femur, one frame at a time.

For each segment the current tattoo positions are fitted to their calibration positions, giving the
segment's motion M, and the bone is assumed to have moved the same way: B = M @ B0. The knee pose is then
T_FT = inv(B_femur) @ B_tibia. Frames are independent of each other. If a segment cannot be fitted, the
frame gets that segment's status and NaN values.

EstimatorConfig.robust switches the robust per-segment fit (core/robust/) on; by default every part is off
and the plain fit runs unchanged.

A calibration whose bone frame depends on the knee pose (calib.depends_on_pose, core/calibration/multi_pose/)
gets a second pass: the first pass uses its average B0 and gives a knee pose; with that knee pose the
calibration answers which B0 to use, and the bone frames and knee pose are computed again. The tattoo fits M
are not repeated (P0 is the same in both passes). Single-pose calibrations run one pass, unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration import Calibration
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.robust import RobustConfig, RobustFitInfo
from calibrated_kabsch.core.segment_fit import MIN_MARKERS, MIN_SPREAD_M, NAN_T, fit_segment_with_info
from calibrated_kabsch.core.segments import SEGMENTS, SegmentMap, usable_points


@dataclass(frozen=True)
class EstimatorConfig:
    fitter: str = 'kabsch'  # a key of segment_fit.FITTERS
    min_markers: int = MIN_MARKERS
    min_spread_m: float = MIN_SPREAD_M
    robust: RobustConfig = field(default_factory=RobustConfig)  # every part off: plain fit


@dataclass
class PoseResult:
    T_FT: np.ndarray  # (4,4), NaN on failure
    B: dict[str, np.ndarray] = field(default_factory=dict)  # bone frames now, same coordinates as the markers
    n_used: dict[str, int] = field(default_factory=dict)
    rms_mm: dict[str, float] = field(default_factory=dict)
    status: str = 'FAIL'  # OK | TOO_FEW | COLLINEAR | TOO_FEW_AFTER_GATE | COLLINEAR_AFTER_GATE | FAIL
    n_rejected: dict[str, int] = field(default_factory=dict)  # tattoos with robust weight 0
    rejected_ids: dict[str, tuple[int, ...]] = field(default_factory=dict)  # their ids
    rms_kept_mm: dict[str, float] = field(default_factory=dict)  # rms of the tattoos that counted
    robust_info: dict[str, RobustFitInfo | None] = field(default_factory=dict)  # per segment; None if not run
    M: dict[str, np.ndarray] = field(default_factory=dict)  # tattoo motion since calibration
    T_FT_first_pass: np.ndarray | None = None  # pose-dependent calibrations: the first-pass knee pose
    calibration_info: dict = field(default_factory=dict)  # pose-dependent calibrations: calib.describe_frame()


def estimate_frame(
    markers_t: dict[int, np.ndarray],
    segment_map: SegmentMap,
    calib: Calibration,
    config: EstimatorConfig = EstimatorConfig(),
) -> PoseResult:
    """Tibia-in-femur pose for one frame. markers_t: marker id -> (3,) in the calibration's coordinates."""
    result = PoseResult(T_FT=NAN_T.copy())
    status = 'OK'
    for seg in SEGMENTS:
        P0, B0 = calib.reference(seg)  # P0: tattoo positions at calibration, B0: bone frame at calibration
        fit = fit_segment_with_info(
            P0,
            usable_points(markers_t, segment_map, seg),
            config.fitter,
            config.min_markers,
            config.min_spread_m,
            config.robust,
        )
        M = fit.M  # M: how this segment's tattoos moved since calibration
        result.M[seg] = M
        result.n_used[seg] = fit.n_used
        result.rms_mm[seg] = fit.rms_mm
        info = fit.robust_info  # None when the robust fit did not run
        result.robust_info[seg] = info
        result.rejected_ids[seg] = info.rejected_ids if info is not None else ()
        result.n_rejected[seg] = len(result.rejected_ids[seg])
        # without the robust fit every tattoo used counts, so the rms of the kept ones is the plain rms
        result.rms_kept_mm[seg] = info.rms_kept_mm if info is not None else fit.rms_mm
        result.B[seg] = M @ B0  # the bone is assumed to move like its tattoos: bone frame now
        if fit.status != 'OK' and status == 'OK':  # the frame takes the first failing segment's status
            status = fit.status
    result.status = status
    if status == 'OK':
        # tibia frame in femur coordinates (camera coordinates cancel out)
        result.T_FT = inv_T(result.B['FEMUR']) @ result.B['TIBIA']
        if calib.depends_on_pose:
            second_pass(result, calib)
    return result


def second_pass(result: PoseResult, calib: Calibration) -> None:
    """Bone frames and knee pose again, with the B0 the calibration gives for the first-pass knee pose."""
    result.T_FT_first_pass = result.T_FT
    for seg in SEGMENTS:
        _, B0 = calib.reference(seg, knee_pose=result.T_FT_first_pass)
        result.B[seg] = result.M[seg] @ B0
    result.T_FT = inv_T(result.B['FEMUR']) @ result.B['TIBIA']
    result.calibration_info = calib.describe_frame(result)


def results_table(frames: list[int], results: list[PoseResult], side: str) -> pd.DataFrame:
    """One row per frame: the six DOF, tattoos used and rms residual per segment, tattoos rejected by the
    robust fit and rms of the kept ones per segment, status, and T_FT as columns T_00 .. T_33."""
    T = np.stack([r.T_FT for r in results]) if results else np.zeros((0, 4, 4))
    # six clinical values for all frames at once; NaN poses give NaN
    dof = knee_angles.decompose(T, side) if results else {k: [] for k in knee_angles.DOF}
    df = pd.DataFrame({'frame': frames, **dof})
    df['n_markers_femur'] = [r.n_used['FEMUR'] for r in results]
    df['n_markers_tibia'] = [r.n_used['TIBIA'] for r in results]
    df['rms_femur_mm'] = [r.rms_mm['FEMUR'] for r in results]
    df['rms_tibia_mm'] = [r.rms_mm['TIBIA'] for r in results]
    df['n_rejected_femur'] = [r.n_rejected['FEMUR'] for r in results]
    df['n_rejected_tibia'] = [r.n_rejected['TIBIA'] for r in results]
    df['rms_kept_femur_mm'] = [r.rms_kept_mm['FEMUR'] for r in results]
    df['rms_kept_tibia_mm'] = [r.rms_kept_mm['TIBIA'] for r in results]
    df['status'] = [r.status for r in results]
    if any(r.T_FT_first_pass is not None for r in results):  # pose-dependent calibration: where each frame was
        first = np.stack([r.T_FT_first_pass if r.T_FT_first_pass is not None else NAN_T for r in results])
        df['flexion_first_pass_deg'] = knee_angles.decompose(first, side)['flexion_deg']
        # every frame through the second pass carries the same keys (multi-pose: its three, unchanged); with no
        # such frame this block does not run, as before M11
        keys = list(dict.fromkeys(key for r in results for key in r.calibration_info))  # first-seen order
        for key in keys:
            df[key] = [r.calibration_info.get(key, np.nan) for r in results]
    for i in range(4):
        for j in range(4):
            df[f'T_{i}{j}'] = T[:, i, j]
    return df


def estimate_sequence(
    markers: dict[int, dict[int, np.ndarray]],
    segment_map: SegmentMap,
    calib: Calibration,
    config: EstimatorConfig = EstimatorConfig(),
) -> pd.DataFrame:
    """Run estimate_frame on every frame (sorted) and collect one row per frame."""
    frames = sorted(markers)
    return results_table(frames, [estimate_frame(markers[f], segment_map, calib, config) for f in frames], calib.side)


def T_from_df(df: pd.DataFrame) -> np.ndarray:
    """(P,4,4) T_FT stack from the T_00 .. T_33 columns of an estimate_sequence frame."""
    cols = [f'T_{i}{j}' for i in range(4) for j in range(4)]
    return df[cols].to_numpy().reshape(-1, 4, 4)
