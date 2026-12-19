"""Per-tattoo diagnostics of one run: where the fit put each tattoo, what it could not explain, how the robust
fit weighted it, and where the calibration expected the tattoos given the true bone. pipeline.write saves
compute() as diagnostics.npz in the run folder; the viewers (knee_viz) read that file and draw it.

Per segment and frame, with P0 the tattoo positions at calibration, Q the tattoos now, M the fitted tattoo
motion (Q ~ M P0), B the true bone frame, B_ref the true bone frame where P0 was recorded, and B0_used the
bone frame the estimate used (B_est = M @ B0_used):

    G = B @ inv(B_ref)          true bone motion since P0 was recorded
    X = B @ inv(B0_used)        where the calibration expects the cluster, given the true bone
    Q - G P0                    skin motion against the bone                        skin_motion_mm
    Q - X P0  =  (M P0 - X P0)  +  (Q - M P0)
                 absorbed into     residual: what the fit cannot explain,
                 the pose = error  the only thing a robust gate sees              absorbed_rms_mm, residual_mm

A single-pose calibration has B0_used = B_ref = B0, so X = G. A multi-pose calibration answers B0_used per
frame (its active mode, for the first-pass knee pose); B_ref is then the reference pose's frame.

Keys of compute() (P frames, K tattoos in id order; <seg> is femur or tibia; metres unless the name ends in
_mm or _deg):

    frame (P,), ids (K,), segment (K,)         rows, columns, and the segment of each tattoo
    P0 (K, 3), Q (P, K, 3)                     NaN where not calibrated or not seen
    M_<seg>, B0_used_<seg> (P, 4, 4)           fitted motion and the bone frame the estimate used
    residual_mm (P, K)                         |Q - M P0|
    residual_rms_mm_<seg> (P,)                 rms of Q - M P0 over the tattoos the fit kept (weight > 0)
    *_rms_mm_<seg>                             NaN where no tattoo gives a finite value (failed fit, no truth)
    weight (P, K), reason (P, K) uint8         robust weight and REASONS code of each tattoo; weight NaN when
                                               the fit did not consider it (not seen, not calibrated, or its
                                               segment fit failed)
    scale_mm_<seg> (P,)                        robust scale of the last reweighting (NaN when it did not run)
    pregate_change_mm (P, K)                   median distance change to the other tattoos of the segment
  multi-pose calibrations only:
    pose_weights (P, n_poses)                  how much each calibration pose counts (NaN without a first pass)
    pose_spread_rotation_deg_<seg> (n_poses,), pose_spread_translation_mm_<seg> (n_poses,)
                                               each pose's B0 against the average B0
  trials with truth only:
    GP0 (P, K, 3), skin_motion_mm (P, K), skin_motion_rms_mm_<seg> (P,)
    X_<seg> (P, 4, 4), absorbed_rms_mm_<seg> (P,)
    rot_err_deg (P,), trans_err_mm (P,)        knee pose error: rotation, and translation at the tibia origin
"""

from __future__ import annotations

import numpy as np

from calibrated_kabsch.core.calibration import Calibration
from calibrated_kabsch.core.calibration.multi_pose import MultiPoseCalibration
from calibrated_kabsch.core.estimate import PoseResult
from calibrated_kabsch.core.rigid_transforms import inv_T, rot_error_deg
from calibrated_kabsch.core.robust.steps.distance_pregate import pairwise_distances_m
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.trial import Trial

# reason codes per tattoo and frame
KEPT, DOWN_WEIGHTED, PREGATE, RESIDUAL_GATE, WEIGHT_ZERO, NOT_SEEN, NOT_CALIBRATED, FIT_FAILED = range(8)
# Display threshold, not a method setting: Tukey gives a weight below 1 to every non-zero residual, so only
# weights below this count as 'down-weighted' (the exact weight is stored as well).
DOWN_WEIGHTED_BELOW = 0.9
REASONS = [
    'kept (weight 0.9 or more)',
    'down-weighted (weight below 0.9)',
    'dropped by the distance pre-gate',
    'dropped by the residual gate',
    'weight 0 (Tukey)',
    'not seen',
    'seen, not calibrated (no P0)',
    'its segment fit failed',
]
NAN_T = np.full((4, 4), np.nan)
NAN_T.flags.writeable = False


def key(name: str, seg: str) -> str:
    """Per-segment key, e.g. key('M', 'FEMUR') -> 'M_femur'."""
    return f'{name}_{seg.lower()}'


def marker_array(markers: dict, frames: list[int], ids: list[int]) -> np.ndarray:
    """(P, K, 3) positions, NaN where a tattoo is not seen."""
    out = np.full((len(frames), len(ids), 3), np.nan)
    for p, frame in enumerate(frames):
        for k, marker_id in enumerate(ids):
            if marker_id in markers.get(frame, {}):
                out[p, k] = markers[frame][marker_id]
    return out


def calibration_points(calib: Calibration, ids: list[int], segments: list[str]) -> np.ndarray:
    """(K, 3) P0 of each tattoo, NaN if it is not in the calibration."""
    return np.array(
        [calib.P0[seg].get(marker_id, np.full(3, np.nan)) for marker_id, seg in zip(ids, segments, strict=True)]
    )


def carried(transforms: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(P, K, 3): points (K, 3) carried by each transform of a (P, 4, 4) stack (NaN transforms give NaN)."""
    return np.einsum('pij,kj->pki', transforms[:, :3, :3], points) + transforms[:, None, :3, 3]


def per_tattoo(transforms: dict, P0: np.ndarray, segments: list[str]) -> np.ndarray:
    """(P, K, 3): each tattoo's P0 carried by its segment's (P, 4, 4) transforms."""
    is_femur = (np.array(segments) == 'FEMUR')[None, :, None]
    return np.where(is_femur, carried(transforms['FEMUR'], P0), carried(transforms['TIBIA'], P0))


def rms_over_tattoos(vectors_m: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(P,) rms length in mm of the (P, K, 3) vectors over the tattoos in mask (P, K) whose vector is finite;
    NaN if none."""
    squared_mm = np.sum(vectors_m**2, axis=2) * 1e6
    mask = mask & np.isfinite(squared_mm)
    squared_mm = np.where(mask, squared_mm, np.nan)
    with np.errstate(invalid='ignore'):
        counts = mask.sum(axis=1)
        return np.where(counts > 0, np.sqrt(np.nansum(squared_mm, axis=1) / np.maximum(counts, 1)), np.nan)


def weights_and_reasons(
    results: list[PoseResult],
    ids: list[int],
    segments: list[str],
    seen: np.ndarray,
    calibrated: np.ndarray,
    fitted: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Per frame and tattoo: final weight and reason code (see REASONS). seen (P, K), calibrated (K,) and
    fitted (P,) per segment: bool. Weight NaN where the fit did not consider the tattoo."""
    weights = np.full((len(results), len(ids)), np.nan)
    reasons = np.full((len(results), len(ids)), NOT_SEEN, dtype=np.uint8)
    for p, result in enumerate(results):
        for k, (marker_id, seg) in enumerate(zip(ids, segments, strict=True)):
            if not seen[p, k]:
                continue
            if not calibrated[k]:  # no P0: the estimator cannot use it
                reasons[p, k] = NOT_CALIBRATED
                continue
            if not fitted[seg][p]:  # too few tattoos or a degenerate fit: no pose, so no weight
                reasons[p, k] = FIT_FAILED
                continue
            info = result.robust_info.get(seg)
            if info is None or marker_id not in info.weights:  # plain fit: every seen tattoo counts fully
                weights[p, k] = 1.0
                reasons[p, k] = KEPT
                continue
            weights[p, k] = info.weights[marker_id]
            if marker_id in info.pregate_rejected_ids:
                reasons[p, k] = PREGATE
            elif marker_id in info.residual_gate_rejected_ids:
                reasons[p, k] = RESIDUAL_GATE
            elif weights[p, k] == 0.0:
                reasons[p, k] = WEIGHT_ZERO
            elif weights[p, k] < DOWN_WEIGHTED_BELOW:
                reasons[p, k] = DOWN_WEIGHTED
            else:
                reasons[p, k] = KEPT
    return weights, reasons


def knee_pose_errors(T_true: np.ndarray, T_est: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: rotation error (deg) and translation error at the tibia origin (mm) of the knee pose."""
    rotation_deg = np.full(len(T_true), np.nan)
    translation_mm = np.full(len(T_true), np.nan)
    for p in range(len(T_true)):
        if np.all(np.isfinite(T_est[p])):
            rotation_deg[p] = rot_error_deg(T_est[p, :3, :3], T_true[p, :3, :3])
            translation_mm[p] = np.linalg.norm(T_est[p, :3, 3] - T_true[p, :3, 3]) * 1000.0
    return rotation_deg, translation_mm


def pregate_changes_mm(P0: np.ndarray, Q: np.ndarray, segments: list[str], seen: np.ndarray) -> np.ndarray:
    """(P, K) median distance change of each seen tattoo to the other seen tattoos of its segment (the distance
    pre-gate's measure, core median_distance_changes_mm, for all frames with the same seen tattoos at once);
    NaN where unseen or fewer than two of the segment are seen."""
    out = np.full(seen.shape, np.nan)
    segment_of_tattoo = np.array(segments)
    for seg in SEGMENTS:
        columns = np.flatnonzero(segment_of_tattoo == seg)
        patterns, group = np.unique(seen[:, columns], axis=0, return_inverse=True)
        for g, pattern in enumerate(patterns):
            seen_columns, frames = columns[pattern], np.flatnonzero(group.ravel() == g)
            n = len(seen_columns)
            if n < 2:
                continue
            current = Q[np.ix_(frames, seen_columns)]  # (F, n, 3)
            distances_m = np.linalg.norm(current[:, :, None, :] - current[:, None, :, :], axis=3)  # (F, n, n)
            changes_mm = np.abs(distances_m - pairwise_distances_m(P0[seen_columns])) * 1000.0
            others = changes_mm[:, ~np.eye(n, dtype=bool)].reshape(len(frames), n, n - 1)  # leave out i to i
            out[np.ix_(frames, seen_columns)] = np.median(others, axis=2)
    return out


def detection_counts(corrupted: set, frames: list[int], ids: list[int], weights: np.ndarray) -> dict | None:
    """How the corrupted (frame, id) pairs the fit considered ended up: weight 0, weight below
    DOWN_WEIGHTED_BELOW, or more; and how many uncorrupted tattoo-frames got weight 0. None when nothing was
    corrupted."""
    if not corrupted:
        return None
    is_corrupted = np.array([[(frame, marker_id) in corrupted for marker_id in ids] for frame in frames])
    seen = np.isfinite(weights)  # the fit considered it
    dropped = seen & (weights == 0.0)
    lowered = seen & (weights > 0.0) & (weights < DOWN_WEIGHTED_BELOW)
    return {
        'corrupted': int((is_corrupted & seen).sum()),
        'dropped': int((is_corrupted & dropped).sum()),
        'down_weighted': int((is_corrupted & lowered).sum()),
        'full_weight': int((is_corrupted & seen & ~dropped & ~lowered).sum()),
        'false_drops': int((~is_corrupted & dropped).sum()),
        'clean_seen': int((~is_corrupted & seen).sum()),
    }


def used_reference_frames(results: list[PoseResult]) -> dict[str, np.ndarray]:
    """(P, 4, 4) per segment: the B0 each frame's estimate used, inv(M) @ B_est (NaN where a fit failed)."""
    return {seg: np.stack([inv_T(r.M[seg]) @ r.B[seg] if seg in r.M else NAN_T for r in results]) for seg in SEGMENTS}


def reference_frames(calib: Calibration) -> dict[str, np.ndarray]:
    """B_ref per segment: the (4, 4) bone frame where P0 was recorded (multi-pose: the reference pose's)."""
    if isinstance(calib, MultiPoseCalibration):
        position = int(np.flatnonzero(calib.poses.pose_index == calib.config.reference_pose)[0])
        return {seg: calib.poses.reference_frames[seg][position] for seg in SEGMENTS}
    return {seg: calib.B0[seg] for seg in SEGMENTS}


def pose_weights_per_frame(calib: MultiPoseCalibration, results: list[PoseResult]) -> np.ndarray:
    """(P, n_poses) how much each calibration pose counts at each frame for the active mode (NaN without a
    first pass or when the mode has no pose_weights)."""
    mode, poses = calib.active_mode, calib.poses
    weights = np.full((len(results), len(poses)), np.nan)
    if not hasattr(mode, 'pose_weights'):
        return weights
    for p, result in enumerate(results):
        first = result.T_FT_first_pass
        if first is not None and np.all(np.isfinite(first)):
            weights[p] = mode.pose_weights(first, poses)
    return weights


def pose_spread(calib: MultiPoseCalibration) -> dict[str, np.ndarray]:
    """Each calibration pose's B0 against the average B0: rotation (deg) and translation (mm) per segment."""
    out = {}
    for seg in SEGMENTS:
        relative = inv_T(calib.poses.average_reference_frame(seg)) @ calib.poses.reference_frames[seg]
        out[key('pose_spread_rotation_deg', seg)] = np.array([rot_error_deg(np.eye(3), r[:3, :3]) for r in relative])
        out[key('pose_spread_translation_mm', seg)] = np.array([np.linalg.norm(r[:3, 3]) * 1000.0 for r in relative])
    return out


def compute(trial: Trial, calib: Calibration, results: list[PoseResult]) -> dict[str, np.ndarray]:
    """The diagnostics of one run (keys in the module docstring). results: one per frame of trial.frames."""
    frames = trial.frames
    ids = sorted(m for m, (seg, _) in trial.segment_map.items() if seg in SEGMENTS)
    segments = [trial.segment_map[m][0] for m in ids]
    in_segment = {seg: (np.array(segments) == seg)[None, :] for seg in SEGMENTS}
    P0 = calibration_points(calib, ids, segments)
    Q = marker_array(trial.markers, frames, ids)
    seen = np.all(np.isfinite(Q), axis=2)
    M = {seg: np.stack([r.M.get(seg, NAN_T) for r in results]) for seg in SEGMENTS}
    B0_used = used_reference_frames(results)
    fitted = per_tattoo(M, P0, segments)  # M P0: where the fit puts each tattoo
    fitted_ok = {seg: np.all(np.isfinite(M[seg]), axis=(1, 2)) for seg in SEGMENTS}
    weights, reasons = weights_and_reasons(results, ids, segments, seen, np.all(np.isfinite(P0), axis=1), fitted_ok)
    out = {
        'frame': np.asarray(frames),
        'ids': np.asarray(ids),
        'segment': np.asarray(segments),
        'P0': P0,
        'Q': Q,
        'residual_mm': np.linalg.norm(Q - fitted, axis=2) * 1000.0,
        'weight': weights,
        'reason': reasons,
        'pregate_change_mm': pregate_changes_mm(P0, Q, segments, seen),
    }
    for seg in SEGMENTS:
        out[key('M', seg)] = M[seg]
        out[key('B0_used', seg)] = B0_used[seg]
        out[key('residual_rms_mm', seg)] = rms_over_tattoos(Q - fitted, in_segment[seg] & seen & (weights > 0.0))
        out[key('scale_mm', seg)] = np.array(
            [r.robust_info[seg].scale_mm if r.robust_info.get(seg) is not None else np.nan for r in results]
        )
    if isinstance(calib, MultiPoseCalibration):
        out['pose_weights'] = pose_weights_per_frame(calib, results)
        out.update(pose_spread(calib))
    if trial.truth is None:
        return out
    true_frames = {'FEMUR': trial.truth.B_F[frames], 'TIBIA': trial.truth.B_T[frames]}
    B_ref = reference_frames(calib)
    GP0 = per_tattoo({seg: true_frames[seg] @ inv_T(B_ref[seg]) for seg in SEGMENTS}, P0, segments)
    X = {seg: true_frames[seg] @ inv_T(B0_used[seg]) for seg in SEGMENTS}
    expected = per_tattoo(X, P0, segments)  # X P0: where the calibration expects each tattoo
    out['GP0'] = GP0
    out['skin_motion_mm'] = np.linalg.norm(Q - GP0, axis=2) * 1000.0
    for seg in SEGMENTS:
        out[key('skin_motion_rms_mm', seg)] = rms_over_tattoos(Q - GP0, in_segment[seg] & seen)
        out[key('X', seg)] = X[seg]
        out[key('absorbed_rms_mm', seg)] = rms_over_tattoos(fitted - expected, in_segment[seg] & seen)
    T_est = np.stack([r.T_FT for r in results])
    out['rot_err_deg'], out['trans_err_mm'] = knee_pose_errors(trial.truth.T_FT[frames], T_est)
    return out
