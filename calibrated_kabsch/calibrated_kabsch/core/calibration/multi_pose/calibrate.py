"""calibrate_multi_pose: build a MultiPoseCalibration from snapshots and bone frames at K calibration poses.

    P0     = the reference pose's snapshot (config.reference_pose), per segment
    M_k    = the segment fit from P0 to pose k's snapshot (the same fit the estimator uses, including the
             robust fit if one is given)
    B0_k   = inv(M_k) @ B_k

The bone frames B_k are passed in as arrays, so core never sees where they came from: ground truth in
simulation (frame_source 'oracle', results TRACKING-ONLY) or landmark touches later.
"""
from __future__ import annotations

import numpy as np

from calibrated_kabsch.core.calibration.multi_pose.calibration import MultiPoseCalibration, choose_mode
from calibrated_kabsch.core.calibration.multi_pose.config import BuildContext, MultiPoseConfig
from calibrated_kabsch.core.calibration.multi_pose.poses import build_poses
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.core.robust import RobustConfig
from calibrated_kabsch.core.segment_fit import MIN_MARKERS, MIN_SPREAD_M, fit_segment_with_info
from calibrated_kabsch.core.segments import SEGMENTS, SegmentMap, usable_points


def calibrate_multi_pose(snapshots: list[dict[int, np.ndarray]], bone_frames: list[dict[str, np.ndarray]],
                         segment_map: SegmentMap, side: str, config: MultiPoseConfig = MultiPoseConfig(),
                         pose_frames: list[list[int]] | None = None, labels: list[str] | None = None,
                         frame_source: str = 'oracle', robust: RobustConfig | None = None,
                         min_markers: int = MIN_MARKERS, min_spread_m: float = MIN_SPREAD_M) -> MultiPoseCalibration:
    """Multi-pose calibration.

    Args:
        snapshots: per pose, marker id -> (3,) position (metres), e.g. a median over still frames.
        bone_frames: per pose, segment -> (4, 4) bone frame in the same coordinates.
        segment_map: marker id -> (segment, admissible).
        side: 'right' or 'left'.
        config: modes, distance, kernel, selector (config.py).
        pose_frames: per pose, the frames it was taken from (for reports); default: none recorded.
        labels: per pose, a name; default 'pose 0', 'pose 1', ...
        frame_source: 'oracle' or 'landmarks'.
        robust: robust fit settings for the M_k fits (default: plain Kabsch).
        min_markers, min_spread_m: as in the estimator.

    Returns:
        MultiPoseCalibration with B0 = average B0 and the active mode from config.

    Raises:
        ValueError when the inputs do not match or a segment cannot be fitted at a pose.
    """
    n_poses = len(snapshots)
    if n_poses < 1 or len(bone_frames) != n_poses:
        raise ValueError(f'calibrate_multi_pose needs one bone-frame set per snapshot and at least one pose; '
                         f'got {n_poses} snapshots and {len(bone_frames)} bone-frame sets.')
    if config.reference_pose >= n_poses:
        raise ValueError(f'reference_pose {config.reference_pose} but only {n_poses} calibration poses.')
    labels = list(labels) if labels is not None else [f'pose {k}' for k in range(n_poses)]
    reference = snapshots[config.reference_pose]
    P0 = {seg: {mid: np.asarray(p, dtype=float) for mid, p in usable_points(reference, segment_map, seg).items()}
          for seg in SEGMENTS}
    motions = {seg: [] for seg in SEGMENTS}
    for k, snapshot in enumerate(snapshots):
        for seg in SEGMENTS:
            fit = fit_segment_with_info(P0[seg], usable_points(snapshot, segment_map, seg), 'kabsch',
                                        min_markers, min_spread_m, robust)
            if fit.status != 'OK':
                raise ValueError(f'calibration pose {labels[k]!r}: the {seg} fit failed ({fit.status}, '
                                 f'{fit.n_used} tattoos seen).')
            motions[seg].append(fit.M)
    poses = build_poses({seg: np.stack(motions[seg]) for seg in SEGMENTS},
                        {seg: np.stack([np.asarray(frames[seg], float) for frames in bone_frames]) for seg in SEGMENTS},
                        side, tuple(labels))
    # shank tattoos at calibration, in the tibia frame (average B0): the points of point_displacement
    tibia_ids = sorted(P0['TIBIA'])
    tibia_points_world = np.array([P0['TIBIA'][mid] for mid in tibia_ids]).reshape(-1, 3)
    context = BuildContext(side=side, tibia_points_m=apply_T(inv_T(poses.average_reference_frame('TIBIA')),
                                                             tibia_points_world))
    modes, mode_name, scores = choose_mode(config, context, poses)
    return MultiPoseCalibration(
        P0=P0, B0={seg: poses.average_reference_frame(seg) for seg in SEGMENTS}, frame_source=frame_source,
        side=side, calib_frame=int(pose_frames[config.reference_pose][0]) if pose_frames else 0, method='multi_pose',
        poses=poses, config=config, context=context, modes=modes, mode_name=mode_name, loo_scores=scores,
        pose_frames=tuple(tuple(int(f) for f in frames) for frames in pose_frames) if pose_frames else ())
