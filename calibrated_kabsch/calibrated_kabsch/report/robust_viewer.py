"""Interactive page comparing robust fit settings on a SKEL 6-DOF trial (page: templates/robust_viewer.html).

The page shows, for several data scenarios and every robust preset: the SKEL leg in 3D with the true bones,
the estimated tibia (placed with the estimated knee pose on the true femur), the tattoos coloured by their
robust weight and lines to where the bone and the fit would put them; the error of each DOF over time;
how much of the skin motion a rigid fit absorbs into the pose and how much is left as residual; a tattoo x
frame map of weights, residuals and distance changes; and summary numbers.

All coordinates are SKEL world (metres, y up). The scenarios and runs are made by
scripts/make_robust_viewer.py; this module only turns them into the page's data.

Decomposition used on the page, per tattoo i of a segment at frame t (P0_i its calibration position, Q_i
its position now, G the true bone motion since calibration, M the fitted motion):

    Q_i - G P0_i  =  (M P0_i - G P0_i)  +  (Q_i - M P0_i)
    skin motion       absorbed into          residual: what the fit cannot
    vs the bone       the pose = error       explain, the only thing a gate sees
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration import Calibration
from calibrated_kabsch.core.rigid_transforms import inv_T, rot_error_deg
from calibrated_kabsch.core.robust import RobustConfig
from calibrated_kabsch.core.robust.steps.distance_pregate import median_distance_changes_mm
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.skel import bone_indices
from calibrated_kabsch.report.skel_viewer import bone_world_frames, bones_payload

TEMPLATE = Path(__file__).parent / 'templates' / 'robust_viewer.html'

# reason codes per tattoo and frame, shared with the page
KEPT, DOWN_WEIGHTED, PREGATE, RESIDUAL_GATE, WEIGHT_ZERO, NOT_SEEN = 0, 1, 2, 3, 4, 5
# Display threshold, not a method setting: Tukey gives a weight below 1 to every non-zero residual, so only
# weights below this count as 'down-weighted' on the page (the exact weight is shown as well).
DOWN_WEIGHTED_BELOW = 0.9
REASONS = [
    'kept (weight 0.9 or more)',
    'down-weighted (weight below 0.9)',
    'dropped by the distance pre-gate',
    'dropped by the residual gate',
    'weight 0 (Tukey)',
    'not seen',
]


@dataclass
class Scenario:
    """One data scenario: the markers, the calibration made from them, one RunResult per preset, and the
    (frame, id) pairs that were deliberately corrupted (empty if none)."""

    key: str
    name: str
    note: str
    skin: str  # 'sta' or 'no_sta': which skin mesh to draw
    markers: dict  # {frame: {id: (3,)}} in SKEL world
    calib: Calibration
    results: dict  # preset name -> pipeline.RunResult
    corrupted: set = field(default_factory=set)


def b64(array: np.ndarray, dtype) -> str:
    """Raw bytes of the array as base64, for the page to read as a typed array."""
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode()


def rounded(values, digits: int):
    """Nested lists rounded to digits, NaN as None (JSON null)."""
    values = np.round(np.asarray(values, dtype=float), digits)
    if values.ndim == 0:
        return None if not np.isfinite(values) else float(values)
    return [rounded(v, digits) for v in values]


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


def segment_motions(results: list, B0: np.ndarray, seg: str) -> np.ndarray:
    """(P, 4, 4) fitted motion M = B_est @ inv(B0) of one segment per frame (NaN where the fit failed)."""
    return np.stack([result.B[seg] @ inv_T(B0) for result in results])


def rms_over_tattoos(vectors_m: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(P,) rms length in mm of the (P, K, 3) vectors over the tattoos in mask (P, K); NaN if none."""
    squared_mm = np.sum(vectors_m**2, axis=2) * 1e6
    squared_mm = np.where(mask, squared_mm, np.nan)
    with np.errstate(invalid='ignore'):
        counts = mask.sum(axis=1)
        return np.where(counts > 0, np.sqrt(np.nansum(squared_mm, axis=1) / np.maximum(counts, 1)), np.nan)


def weights_and_reasons(results: list, ids: list[int], segments: list[str], seen: np.ndarray):
    """Per frame and tattoo: final weight and reason code (see REASONS)."""
    n_frames = len(results)
    weights = np.zeros((n_frames, len(ids)))
    reasons = np.full((n_frames, len(ids)), NOT_SEEN, dtype=np.uint8)
    for p, result in enumerate(results):
        for k, (marker_id, seg) in enumerate(zip(ids, segments, strict=True)):
            if not seen[p, k]:
                continue
            info = result.robust_info.get(seg)
            if info is None or marker_id not in info.weights:  # plain fit: every seen tattoo counts fully
                weights[p, k] = 1.0 if result.n_used[seg] > 0 else 0.0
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


def detection_counts(
    corrupted: set, frames: list[int], ids: list[int], weights: np.ndarray, reasons: np.ndarray
) -> dict | None:
    """How the corrupted (frame, id) pairs ended up: weight 0, weight below DOWN_WEIGHTED_BELOW, or more; and
    how many uncorrupted tattoo-frames got weight 0. None when nothing was corrupted."""
    if not corrupted:
        return None
    is_corrupted = np.array([[(frame, marker_id) in corrupted for marker_id in ids] for frame in frames])
    seen = reasons != NOT_SEEN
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


def run_payload(result, frames, ids, segments, P0, Q, G, B0, T_true, seen, corrupted) -> dict:
    """Everything the page needs about one preset on one scenario."""
    results = result.results
    estimates = result.estimates
    M = {seg: segment_motions(results, B0[seg], seg) for seg in SEGMENTS}
    segment_of_tattoo = np.array(segments)
    M_per_tattoo = np.where(
        (segment_of_tattoo == 'FEMUR')[None, :, None], carried(M['FEMUR'], P0), carried(M['TIBIA'], P0)
    )  # (P, K, 3) M P0
    residual_mm = np.linalg.norm(Q - M_per_tattoo, axis=2) * 1000.0
    absorbed = M_per_tattoo - G  # (P, K, 3) pose error at the tattoo
    weights, reasons = weights_and_reasons(results, ids, segments, seen)
    T_est = np.stack([r.T_FT for r in results])
    rotation_error_deg, translation_error_mm = knee_pose_errors(T_true, T_est)
    errors = result.errors['total']
    decomposition = {}
    for seg in SEGMENTS:
        in_segment = (segment_of_tattoo == seg)[None, :] & seen
        kept = in_segment & (weights > 0.0)
        decomposition[seg] = {
            'absorbed': rounded(rms_over_tattoos(absorbed, in_segment), 2),
            'residual': rounded(rms_over_tattoos(Q - M_per_tattoo, kept), 2),
        }
    # robust scale of the residuals in the last reweighting iteration (NaN when the loop did not run)
    scale_mm = {
        seg: rounded(
            [r.robust_info[seg].scale_mm if r.robust_info.get(seg) is not None else np.nan for r in results], 2
        )
        for seg in SEGMENTS
    }
    summary = {}
    for dof in knee_angles.DOF:
        absolute = errors[dof].abs()
        summary[dof] = {
            'median': float(absolute.median()),
            'p95': float(absolute.quantile(0.95)),
            'max': float(absolute.max()),
        }
    return {
        'err': {dof: rounded(errors[dof], 3) for dof in knee_angles.DOF},
        'est': {dof: rounded(estimates[dof], 3) for dof in knee_angles.DOF},
        'status': list(estimates['status']),
        'T_FT': b64(T_est[:, :3, :].reshape(len(frames), 12), np.float32),
        'M_F': b64(M['FEMUR'][:, :3, :].reshape(len(frames), 12), np.float32),
        'M_T': b64(M['TIBIA'][:, :3, :].reshape(len(frames), 12), np.float32),
        'weight': b64(weights, np.float32),
        'reason': b64(reasons, np.uint8),
        'residual_mm': b64(residual_mm, np.float32),
        'rot_err_deg': rounded(rotation_error_deg, 3),
        'trans_err_mm': rounded(translation_error_mm, 2),
        'decomposition': decomposition,
        'scale_mm': scale_mm,
        'summary': summary,
        'counts': {
            'frames_ok': int((estimates['status'] == 'OK').sum()),
            'rejected_femur': int(estimates['n_rejected_femur'].sum()),
            'rejected_tibia': int(estimates['n_rejected_tibia'].sum()),
            'failures': {
                status: int(count) for status, count in estimates['status'].value_counts().items() if status != 'OK'
            },
        },
        'detection': detection_counts(corrupted, frames, ids, weights, reasons),
    }


def scenario_payload(scenario: Scenario, frames, ids, segments, truth_frames, T_true) -> dict:
    """Markers, scenario-level measures (skin motion vs bone, pre-gate distance changes) and every run."""
    Q = marker_array(scenario.markers, frames, ids)
    seen = np.all(np.isfinite(Q), axis=2)
    P0 = calibration_points(scenario.calib, ids, segments)
    B0 = {seg: scenario.calib.B0[seg] for seg in SEGMENTS}
    segment_of_tattoo = np.array(segments)
    # G P0: where each tattoo would be if it moved exactly with its true bone since calibration
    G_motion = {seg: truth_frames[seg] @ inv_T(B0[seg]) for seg in SEGMENTS}
    G = np.where(
        (segment_of_tattoo == 'FEMUR')[None, :, None], carried(G_motion['FEMUR'], P0), carried(G_motion['TIBIA'], P0)
    )
    skin_motion = Q - G
    pregate_change_mm = np.full((len(frames), len(ids)), np.nan)
    for seg in SEGMENTS:
        columns = np.flatnonzero(segment_of_tattoo == seg)
        for p in range(len(frames)):
            seen_columns = columns[seen[p, columns]]
            if len(seen_columns) >= 2:
                pregate_change_mm[p, seen_columns] = median_distance_changes_mm(P0[seen_columns], Q[p, seen_columns])
    corrupted = np.array([[(frame, marker_id) in scenario.corrupted for marker_id in ids] for frame in frames])
    runs = {
        name: run_payload(result, frames, ids, segments, P0, Q, G, B0, T_true, seen, scenario.corrupted)
        for name, result in scenario.results.items()
    }
    return {
        'key': scenario.key,
        'name': scenario.name,
        'note': scenario.note,
        'skin': scenario.skin,
        'Q': b64(Q, np.float32),
        'GP0': b64(G, np.float32),
        'P0': rounded(P0, 6),
        'corrupted': b64(corrupted, np.uint8),
        'skin_motion_mm': b64(np.linalg.norm(skin_motion, axis=2) * 1000.0, np.float32),
        'skin_motion_rms': {
            seg: rounded(rms_over_tattoos(skin_motion, (segment_of_tattoo == seg)[None, :] & seen), 2)
            for seg in SEGMENTS
        },
        'pregate_change_mm': b64(pregate_change_mm, np.float32),
        'runs': runs,
    }


def mat12_list(transforms: np.ndarray) -> list:
    """(P, 4, 4) -> list of 12 numbers per frame (top three rows), rounded."""
    return [rounded(T[:3, :].ravel(), 6) for T in transforms]


def build_payload(
    npz: dict,
    side: str,
    ids: list[int],
    segments: list[str],
    truth,
    scenarios: list[Scenario],
    presets: dict[str, RobustConfig],
    phases: list[dict],
    label: str,
    notes: list[str],
) -> dict:
    """The page's data.

    Args:
        npz: the SKEL (or stand-in) 6-DOF npz.
        side: 'right' or 'left'.
        ids, segments: tattoo ids and their segment, in page order.
        truth: data.trial.Truth with B_F, B_T (SKEL world) and T_FT.
        scenarios: the data scenarios with their runs.
        presets: preset name -> RobustConfig, in display order.
        phases: [{'name', 'start', 'end'}] frame ranges of the motion's phases (end exclusive).
        label: line shown under the title on the page.
        notes: extra provenance lines for the footer.
    """
    frames = list(range(len(truth.T_FT)))
    _, tibia_index = bone_indices(side)
    knee0 = np.asarray(npz['joints'], dtype=float)[0, tibia_index]
    truth_frames = {'FEMUR': truth.B_F, 'TIBIA': truth.B_T}
    world_frames = bone_world_frames(npz, {'B_F': truth.B_F, 'B_T': truth.B_T}, side)
    first = scenarios[0]
    P0_first = calibration_points(first.calib, ids, segments)
    height_mm = (P0_first - knee0)[:, 1] * 1000.0  # SKEL world y is up; leg straight at the calibration pose
    skin = {
        'nv': int(np.asarray(npz['skin_verts']).shape[1]),
        'faces': b64(npz['skin_faces'], np.uint32),
        'sta': b64(npz['skin_verts'], np.float32),
        'no_sta': b64(npz.get('skin_verts_no_sta', npz['skin_verts']), np.float32),
    }
    return {
        'label': label,
        'notes': notes,
        'side': side,
        'n': len(frames),
        'knee0': rounded(knee0, 4),
        'phases': phases,
        'reasons': REASONS,
        'down_weighted_below': DOWN_WEIGHTED_BELOW,
        'dof': list(knee_angles.DOF),
        'truth': {
            'dof': {k: rounded(v, 3) for k, v in knee_angles.decompose(truth.T_FT, side).items()},
            'B_F': mat12_list(truth.B_F),
            'B_T': mat12_list(truth.B_T),
            'T_FT': mat12_list(truth.T_FT),
        },
        'presets': [
            {'key': name, 'parts': list(config.parts_on), 'settings': config.to_dict()}
            for name, config in presets.items()
        ],
        'tattoos': {'ids': ids, 'seg': segments, 'height_mm': rounded(height_mm, 0)},
        'skin': skin,
        'bones': bones_payload(npz, world_frames, side),
        'scenarios': [scenario_payload(s, frames, ids, segments, truth_frames, truth.T_FT) for s in scenarios],
    }


def write_viewer(payload: dict, out: Path) -> Path:
    """Write the page with the data inlined (one self-contained file, needs internet for three.js and d3)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, separators=(',', ':'))
    out.write_text(TEMPLATE.read_text().replace('/*__INLINE_DATA__*/', f'window.RV_DATA={data};'))
    return out
