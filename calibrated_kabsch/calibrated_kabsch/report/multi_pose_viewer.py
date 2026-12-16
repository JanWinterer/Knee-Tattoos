"""Interactive page comparing multi-pose calibration variants on SKEL 6-DOF trials
(page: templates/multi_pose_viewer.html).

For several evaluation trials and every variant, the page shows: the SKEL leg in 3D with the true bones and
the estimated tibia; which calibration poses each variant uses at each frame; the error of each DOF over the
trial (against time or against flexion); how much rigid skin slide each variant's bone frame leaves in the
pose; the calibration poses with their spread and leave-one-pose-out scores; and summary numbers.

All coordinates are SKEL world (metres, y up). The trials and runs are made by
scripts/make_multi_pose_viewer.py; this module only turns them into the page's data.

Per segment and frame t, with P0 the calibration positions, Q the tattoos now, B the true bone frame, M the
fitted cluster motion and B0_used the bone frame the variant used (B_est = M @ B0_used):

    X = B @ inv(B0_used)     where the calibration says the cluster sits, given the true bone
    Q - X P0                 skin motion the variant's B0 does not explain (single pose: all skin motion vs bone)
    M P0 - X P0              its rigid part, which goes into the pose as error (rms per segment is plotted)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration.multi_pose import MultiPoseCalibration
from calibrated_kabsch.core.rigid_transforms import inv_T, rot_error_deg
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.skel import bone_indices
from calibrated_kabsch.report.robust_viewer import (
    b64,
    calibration_points,
    carried,
    knee_pose_errors,
    marker_array,
    mat12_list,
    rms_over_tattoos,
    rounded,
)
from calibrated_kabsch.report.skel_viewer import bone_world_frames, bones_payload

TEMPLATE = Path(__file__).parent / 'templates' / 'multi_pose_viewer.html'


@dataclass
class EvaluationTrial:
    """One evaluation trial: its key and texts, the 6-DOF npz it came from, the Trial, one RunResult per
    variant (all calibrated on the same calibration trial), and its phases for shading."""

    key: str
    name: str
    note: str
    npz: dict
    trial: object  # data.trial.Trial in SKEL world
    results: dict  # variant name -> pipeline.RunResult
    phases: list  # [{'name', 'start', 'end', 'shade'}], end exclusive


def per_tattoo(transforms: dict, P0: np.ndarray, segments: list[str]) -> np.ndarray:
    """(P, K, 3): each tattoo's P0 carried by its segment's (P, 4, 4) transforms."""
    is_femur = (np.array(segments) == 'FEMUR')[None, :, None]
    return np.where(is_femur, carried(transforms['FEMUR'], P0), carried(transforms['TIBIA'], P0))


def used_reference_frames(results: list) -> dict:
    """(P, 4, 4) per segment: the B0 each frame's second pass used, inv(M) @ B_est (NaN where a fit failed)."""
    return {
        seg: np.stack([inv_T(r.M[seg]) @ r.B[seg] if seg in r.M else np.full((4, 4), np.nan) for r in results])
        for seg in SEGMENTS
    }


def pose_weights_per_frame(calib: MultiPoseCalibration, results: list) -> np.ndarray:
    """(P, K) how much each calibration pose counts at each frame for the active mode (NaN without a first pass
    or when the mode has no pose_weights)."""
    mode, poses = calib.active_mode, calib.poses
    weights = np.full((len(results), len(poses)), np.nan)
    if not hasattr(mode, 'pose_weights'):
        return weights
    for p, result in enumerate(results):
        first = result.T_FT_first_pass
        if first is not None and np.all(np.isfinite(first)):
            weights[p] = mode.pose_weights(first, poses)
    return weights


def run_payload(result, ids, segments, P0, Q, truth_frames, T_true, seen) -> dict:
    """Everything the page needs about one variant on one trial."""
    results, estimates, side = result.results, result.estimates, result.trial.side
    B0_used = used_reference_frames(results)
    X = {seg: truth_frames[seg] @ inv_T(B0_used[seg]) for seg in SEGMENTS}  # cluster place the calibration expects
    M = {seg: np.stack([r.M.get(seg, np.full((4, 4), np.nan)) for r in results]) for seg in SEGMENTS}
    expected, fitted = per_tattoo(X, P0, segments), per_tattoo(M, P0, segments)
    segment_of_tattoo = np.array(segments)
    slide_left = {
        seg: rounded(rms_over_tattoos(fitted - expected, (segment_of_tattoo == seg)[None, :] & seen), 2)
        for seg in SEGMENTS
    }
    T_est = np.stack([r.T_FT for r in results])
    rotation_error_deg, translation_error_mm = knee_pose_errors(T_true, T_est)
    first = np.stack([r.T_FT_first_pass if r.T_FT_first_pass is not None else np.full((4, 4), np.nan) for r in results])
    errors = result.errors['total']
    summary = {
        dof: {
            'median': float(errors[dof].abs().median()),
            'p95': float(errors[dof].abs().quantile(0.95)),
            'max': float(errors[dof].abs().max()),
        }
        for dof in knee_angles.DOF
    }
    return {
        'mode_used': result.calib.mode_name,
        'err': {dof: rounded(errors[dof], 3) for dof in knee_angles.DOF},
        'status': list(estimates['status']),
        'T_FT': b64(T_est[:, :3, :].reshape(len(results), 12), np.float32),
        'X_F': b64(X['FEMUR'][:, :3, :].reshape(len(results), 12), np.float32),
        'X_T': b64(X['TIBIA'][:, :3, :].reshape(len(results), 12), np.float32),
        'weights': b64(pose_weights_per_frame(result.calib, results), np.float32),
        'first_flexion_deg': rounded(knee_angles.decompose(first, side)['flexion_deg'], 2),
        'rot_err_deg': rounded(rotation_error_deg, 3),
        'trans_err_mm': rounded(translation_error_mm, 2),
        'slide_left_mm': slide_left,
        'summary': summary,
        'frames_ok': int((estimates['status'] == 'OK').sum()),
    }


def trial_payload(evaluation: EvaluationTrial, ids: list[int], segments: list[str], reference_frames: dict) -> dict:
    """Skin, true bones, tattoos, skin motion against the bone since the reference pose, and every run.

    reference_frames: segment -> (4, 4) B0 of the reference calibration pose (the single-pose calibration)."""
    trial, npz = evaluation.trial, evaluation.npz
    frames = list(range(len(trial.truth.T_FT)))
    truth = trial.truth
    truth_frames = {'FEMUR': truth.B_F, 'TIBIA': truth.B_T}
    first = next(iter(evaluation.results.values()))
    P0 = calibration_points(first.calib, ids, segments)
    Q = marker_array(trial.markers, frames, ids)
    seen = np.all(np.isfinite(Q), axis=2)
    G = {seg: truth_frames[seg] @ inv_T(reference_frames[seg]) for seg in SEGMENTS}  # true bone motion since pose 0
    GP0 = per_tattoo(G, P0, segments)
    segment_of_tattoo = np.array(segments)
    world = bone_world_frames(npz, {'B_F': truth.B_F, 'B_T': truth.B_T}, trial.side)
    runs = {
        name: run_payload(result, ids, segments, P0, Q, truth_frames, truth.T_FT, seen)
        for name, result in evaluation.results.items()
    }
    return {
        'key': evaluation.key,
        'name': evaluation.name,
        'note': evaluation.note,
        'n': len(frames),
        'phases': evaluation.phases,
        'truth': {
            'dof': {k: rounded(v, 3) for k, v in knee_angles.decompose(truth.T_FT, trial.side).items()},
            'B_F': mat12_list(truth.B_F),
            'B_T': mat12_list(truth.B_T),
            'T_FT': mat12_list(truth.T_FT),
        },
        'bone_frames': {str(label): mat12_list(transforms) for label, transforms in world.items()},
        'skin': b64(npz['skin_verts'], np.float32),
        'Q': b64(Q, np.float32),
        'GP0': b64(GP0, np.float32),
        'P0': rounded(P0, 6),
        'skin_motion_rms': {
            seg: rounded(rms_over_tattoos(Q - GP0, (segment_of_tattoo == seg)[None, :] & seen), 2) for seg in SEGMENTS
        },
        'runs': runs,
    }


def poses_payload(calib: MultiPoseCalibration) -> dict:
    """The calibration poses, the spread of their B0_k around the average and the leave-one-pose-out scores."""
    poses = calib.poses
    spread = {}
    for seg in SEGMENTS:
        relative = inv_T(poses.average_reference_frame(seg)) @ poses.reference_frames[seg]
        spread[seg] = [
            {
                'rotation_deg': round(rot_error_deg(np.eye(3), rel[:3, :3]), 3),
                'translation_mm': round(float(np.linalg.norm(rel[:3, 3]) * 1000.0), 2),
            }
            for rel in relative
        ]
    return {
        'labels': list(poses.labels),
        'flexion_deg': rounded(poses.flexion_deg, 2),
        'spread': spread,
        'frames': [[int(f[0]), int(f[-1])] for f in calib.pose_frames],
        'loo': {name: score.to_dict() for name, score in calib.loo_scores.items()},
        'held_out': calib.config.loo_held_out,
    }


def build_payload(
    trials: list[EvaluationTrial], variants: dict, main_variants: list[str], label: str, notes: list[str]
) -> dict:
    """The page's data.

    Args:
        trials: evaluation trials with their runs (same variants, same calibration, same tattoos).
        variants: variant name -> MultiPoseConfig, in display order.
        main_variants: names shown as chips with fixed colours; the first is the single-pose baseline.
        label: line under the title. notes: provenance lines for the footer.
    """
    first = trials[0]
    npz, side = first.npz, first.trial.side
    ids = sorted(first.trial.segment_map)
    segments = [first.trial.segment_map[marker_id][0] for marker_id in ids]
    calib = next(iter(first.results.values())).calib
    reference_position = int(np.flatnonzero(calib.poses.pose_index == calib.config.reference_pose)[0])
    reference_frames = {seg: calib.poses.reference_frames[seg][reference_position] for seg in SEGMENTS}
    _, tibia_index = bone_indices(side)
    knee0 = np.asarray(npz['joints'], dtype=float)[0, tibia_index]
    P0 = calibration_points(calib, ids, segments)
    world = bone_world_frames(npz, {'B_F': first.trial.truth.B_F, 'B_T': first.trial.truth.B_T}, side)
    bones = [{key: value for key, value in bone.items() if key != 'frames'} for bone in bones_payload(npz, world, side)]
    return {
        'label': label,
        'notes': notes,
        'side': side,
        'knee0': rounded(knee0, 4),
        'dof': list(knee_angles.DOF),
        'variants': [
            {'key': name, 'mode': config.mode, 'settings': config.to_dict()} for name, config in variants.items()
        ],
        'main': main_variants,
        'poses': poses_payload(calib),
        'tattoos': {'ids': ids, 'seg': segments, 'height_mm': rounded((P0 - knee0)[:, 1] * 1000.0, 0)},
        'skin': {'nv': int(np.asarray(npz['skin_verts']).shape[1]), 'faces': b64(npz['skin_faces'], np.uint32)},
        'bones': bones,
        'trials': [trial_payload(t, ids, segments, reference_frames) for t in trials],
    }


def write_viewer(payload: dict, out: Path) -> Path:
    """Write the page with the data inlined (one self-contained file, needs internet for three.js and d3)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, separators=(',', ':'))
    out.write_text(TEMPLATE.read_text().replace('/*__INLINE_DATA__*/', f'window.MP_DATA={data};'))
    return out
