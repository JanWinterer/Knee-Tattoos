"""3D viewer for a rendered trial: <run>/viewer.html and <run>/web/ (page: templates/skel_viewer.html).

The page gets the SKEL skin and bone meshes per pose, the true and estimated bone frames, the tattoos and
tracked points, the camera, the rendered frames and the numbers. Coordinates are SKEL world (metres, y up),
which three.js also uses. Needs OpenCV for the JPEG frames.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data import io
from calibrated_kabsch.data.rendered import RENDER_DIR, SCENE_FILE, SPEC_FILE
from calibrated_kabsch.data.skel import bone_indices, gender_of
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.evaluation.metrics import SOURCE_NAMES

TEMPLATE = Path(__file__).parent / 'templates' / 'skel_viewer.html'

BONE_NAMES = {
    1: 'femur',
    2: 'tibia + fibula',
    3: 'talus',
    4: 'calcaneus',
    5: 'toes',
    6: 'femur',
    7: 'tibia + fibula',
    8: 'talus',
    9: 'calcaneus',
    10: 'toes',
}
DRIFT_STEP_MM = 0.25  # skin drift sent as uint8 in 0.25 mm steps (saturates at 63.75 mm)
IMAGE_MAX_H = 560


def b64(a: np.ndarray, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def mat12(T: np.ndarray):
    return None if not np.all(np.isfinite(T)) else [round(float(v), 6) for v in T[:3, :].ravel()]


def r(a, nd: int):
    """Round to nested lists, NaN -> None."""
    a = np.round(np.asarray(a, dtype=float), nd)
    return [None if not np.isfinite(v) else float(v) for v in a] if a.ndim == 1 else [r(x, nd) for x in a]


def local_points(W: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Points P (N,3) in world -> the frame W (4,4)."""
    return apply_T(inv_T(W), P)


def drift_against(W: np.ndarray, P: np.ndarray) -> np.ndarray:
    """(P,N,3) world points carried by frames W (P,4,4) -> distance from their pose-0 position in that frame (mm)."""
    loc = np.stack([local_points(W[p], P[p]) for p in range(len(W))])  # positions in the bone's own frame, per pose
    return np.linalg.norm(loc - loc[0], axis=-1) * 1000  # how far each point moved relative to its bone since pose 0


def bone_world_frames(npz: dict, tr, side: str) -> dict:
    """label -> (P,4,4) world transform for every bone used by the bone or skin mesh.

    Femur and tibia: the true anatomical frames (truth.npz). Other bones: SKEL's bone_transforms.
    """
    fi, ti = bone_indices(side)
    BT = np.asarray(npz['bone_transforms'], dtype=float)
    labels = set(np.unique(npz['bone_label']).tolist()) | set(np.unique(npz['skin_label']).tolist())
    return {int(b): tr['B_F'] if b == fi else tr['B_T'] if b == ti else BT[:, b] for b in labels}


def bones_payload(npz: dict, W: dict, side: str) -> list:
    fi, ti = bone_indices(side)
    V = np.asarray(npz['bone_verts'], dtype=float)
    F = np.asarray(npz['bone_faces'])
    L = np.asarray(npz['bone_label'])
    out = []
    for b in sorted(int(x) for x in np.unique(L)):
        idx = np.flatnonzero(b == L)
        remap = np.full(len(L), -1)
        remap[idx] = np.arange(len(idx))  # renumber this bone's vertices from 0
        f = remap[F[np.all(L[F] == b, axis=1)]]  # faces whose three vertices all belong to this bone
        out.append(
            {
                'label': b,
                'name': BONE_NAMES.get(b, str(b)),
                'seg': 'FEMUR' if b == fi else 'TIBIA' if b == ti else None,
                'pos': b64(local_points(W[b][0], V[0, idx]), np.float32),
                'faces': b64(f, np.uint32),
                'frames': [mat12(T) for T in W[b]],
            }
        )
    return out


def skin_payload(npz: dict, W: dict) -> dict:
    V = np.asarray(npz['skin_verts'], dtype=float)
    lab = np.asarray(npz['skin_label'])
    drift = np.zeros(V.shape[:2])
    for b in np.unique(lab):
        m = lab == b
        drift[:, m] = drift_against(W[int(b)], V[:, m])
    return {
        'nv': int(V.shape[1]),
        'pos': b64(V, np.float32),
        'faces': b64(npz['skin_faces'], np.uint32),
        'drift': b64(np.clip(np.round(drift / DRIFT_STEP_MM), 0, 255), np.uint8),
        'drift_step_mm': DRIFT_STEP_MM,
    }


def image_payload(folder: Path, det: pd.DataFrame, cam: dict, axes: dict, n: int) -> dict:
    """Cropped colour renders as JPEG data URIs, plus tattoo marks and bone axes in crop pixels."""
    import cv2

    u0, u1 = int(det['u_px'].min() - 70), int(det['u_px'].max() + 70)
    v0, v1 = int(det['v_px'].min() - 70), int(det['v_px'].max() + 70)
    u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, cam['width']), min(v1, cam['height'])
    s = min(1.0, IMAGE_MAX_H / (v1 - v0))
    w, h = int(round((u1 - u0) * s)), int(round((v1 - v0) * s))
    imgs, marks = [], []
    for p in range(n):
        img = cv2.imread(str(folder / RENDER_DIR / 'color' / f'{p:06d}.png'))[v0:v1, u0:u1]
        ok, jpg = cv2.imencode(
            '.jpg', cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82]
        )
        imgs.append('data:image/jpeg;base64,' + base64.b64encode(jpg.tobytes()).decode())
        g = det[det['frame'] == p]
        marks.append(
            [
                [round((u - u0) * s, 1), round((v - v0) * s, 1), int(k)]
                for u, v, k in zip(g['u_px'], g['v_px'], g['valid'], strict=True)
            ]
        )

    def to_crop(uv: list | None) -> list | None:
        """Pixel pairs into the cropped, scaled frame; None stays None."""
        return None if uv is None else [[round((a - u0) * s, 1), round((b - v0) * s, 1)] for a, b in uv]

    return {
        'w': w,
        'h': h,
        'frames': imgs,
        'marks': marks,
        'axes': [{k: to_crop(v[p]) for k, v in axes.items()} for p in range(n)],
    }


def projected_axes(truth: dict, B_est: dict, cam: dict, n: int, axis_m: float = 0.15) -> dict:
    """Bone long axes (origin to +/- axis_m along Z) projected to pixels; camera-frame inputs."""

    def proj(B, sign):
        if not np.all(np.isfinite(B)):
            return None
        # bone origin and a point axis_m along its long axis; then pinhole projection
        P = np.array([B[:3, 3], B[:3, 3] + sign * axis_m * B[:3, 2]])
        return list(
            zip(cam['fx'] * P[:, 0] / P[:, 2] + cam['cx'], cam['fy'] * P[:, 1] / P[:, 2] + cam['cy'], strict=True)
        )

    return {
        'F': [proj(truth['B_F'][p], 1) for p in range(n)],
        'T': [proj(truth['B_T'][p], -1) for p in range(n)],
        'Fe': [proj(B_est['FEMUR'][p], 1) for p in range(n)],
        'Te': [proj(B_est['TIBIA'][p], -1) for p in range(n)],
    }


def write_viewer(folder: Path, trial: Trial, result, det: pd.DataFrame, out: Path) -> Path:
    """Build the page data for a rendered trial folder and a RunResult on it; write out/viewer.html and
    out/web/{index.html,data.json}. det: evaluation.tracker.detection_table(folder)."""
    folder, out = Path(folder), Path(out)
    (out / 'web').mkdir(parents=True, exist_ok=True)
    tr = np.load(folder / SCENE_FILE)
    npz = io.load_npz(trial.extras['npz'])
    side = trial.side
    spec = json.loads((folder / SPEC_FILE).read_text())
    cam = json.loads((folder / RENDER_DIR / 'camera.json').read_text())
    truth = {'B_F': trial.truth.B_F, 'B_T': trial.truth.B_T, 'T_FT': trial.truth.T_FT, 'knee_deg': trial.truth.knee_deg}
    n = len(truth['knee_deg'])
    est_trk, errs, label = result.estimates, result.errors, result.label
    marker_med = result.marker_err_mm[0]
    B_est = {
        seg: np.array([r.B[seg] if r.status == 'OK' else np.full((4, 4), np.nan) for r in result.results])
        for seg in SEGMENTS
    }
    gender = gender_of(trial.extras['npz'])
    source = 'stand-in mesh (not SKEL)' if gender == 'standin' else f'SKEL {gender}'
    T_W_C = np.asarray(tr['T_world_cam'], dtype=float)
    fi, ti = bone_indices(side)
    W = bone_world_frames(npz, tr, side)

    ids = [int(i) for i in tr['ids']]
    seg = [spec['tattoos'][k]['segment'] for k in range(len(ids))]
    centres = np.asarray(tr['centres'], dtype=float)  # (P,K,3) world
    tat_drift = np.stack(
        [drift_against(tr['B_F'] if s == 'FEMUR' else tr['B_T'], centres[:, [k]])[:, 0] for k, s in enumerate(seg)]
    )  # (K,P) mm
    knee0 = np.asarray(npz['joints'], dtype=float)[0, ti]
    height_mm = (centres[0] - knee0)[:, 1] * 1000

    tracked = trial.markers
    trk_world = [
        [None if mid not in tracked.get(p, {}) else r(apply_T(T_W_C, tracked[p][mid]), 4) for mid in ids]
        for p in range(n)
    ]
    est_world = {s: [mat12(T_W_C @ B) for B in B_est[s]] for s in B_est}

    truth_dof = knee_angles.decompose(truth['T_FT'], side)
    summ = {
        src: {
            k: {'median': float(errs[src][k].abs().median()), 'p95': float(errs[src][k].abs().quantile(0.95))}
            for k in knee_angles.DOF
        }
        for src in SOURCE_NAMES
    }
    fem_move = float(np.max(np.linalg.norm(tr['B_F'][:, :3, 3] - tr['B_F'][0, :3, 3], axis=1)) * 1000)
    cam_dist = float(np.linalg.norm(T_W_C[:3, 3] - knee0))
    fem_h = height_mm[[k for k, s in enumerate(seg) if s == 'FEMUR']]
    tib_h = -height_mm[[k for k, s in enumerate(seg) if s == 'TIBIA']]
    ok = det['valid'] == 1
    stats = {
        'femur_moves_mm': fem_move,
        'thigh_drift_end_mm': float(np.median(tat_drift[[s == 'FEMUR' for s in seg], -1])),
        'shank_drift_end_mm': float(np.median(tat_drift[[s == 'TIBIA' for s in seg], -1])),
        'marker_err_mm': float(np.nanmedian(det['err_mm'])),
        'detected': int(ok.sum()),
        'slots': int(len(det)),
        'frames_ok': int((est_trk['status'] == 'OK').sum()),
        'frames': n,
        'max_deg': float(truth['knee_deg'][-1]),
    }
    is_skel = gender != 'standin'
    footer = [
        f'Scene: {source} {side} leg, knee bent 0→{stats["max_deg"]:.0f}° in {n} poses while the femur stays put '
        f'(it moves {fem_move:.1f} mm). {len(ids)} ArUco tattoos of {spec["size_m"] * 1000:.0f} mm glued to the skin mesh: '
        f'{len(fem_h)} on the thigh {fem_h.min() / 10:.0f}–{fem_h.max() / 10:.0f} cm above the knee centre, '
        f'{len(tib_h)} on the shank {tib_h.min() / 10:.0f}–{tib_h.max() / 10:.0f} cm below. '
        f'Depth camera ({cam["width"]}×{cam["height"]}, {np.degrees(2 * np.arctan(cam["width"] / 2 / cam["fx"])):.0f}° wide) '
        f'{cam_dist:.2f} m from the knee, lateral and anterior.',
        'Chain: SKEL npz → Blender (EEVEE colour, Cycles depth) → marker_tracking (ArUco detection, depth lift) → '
        'calibrated_kabsch (per-segment rigid fit, Grood-Suntay). Calibration is the oracle: true bone frames at pose 0.',
        'The estimation error is SKEL skin deforming over its bones (linear blend skinning), not measured soft-tissue '
        'artefact. SKEL\'s knee is a pure hinge, so the true varus, rotation and translations are 0. '
        'Generated by calibrated_kabsch/scripts/make_rendered_trial.py (report/skel_viewer.py).',
    ]
    lede = (
        f'Tattoos on a {source} leg, rendered in Blender as colour and depth, tracked by marker_tracking, and '
        'turned into the pose of the tibia relative to the femur, pose by pose.'
    )
    if not is_skel:
        lede += ' The leg is a stand-in mesh, not SKEL.'

    data = {
        'label': label,
        'lede': lede,
        'footer': footer,
        'side': side,
        'n': n,
        'fps': spec['fps'],
        'knee_deg': r(truth['knee_deg'], 2),
        'knee0': r(knee0, 4),
        'cam': mat12(T_W_C),
        'fov': {
            'h': float(2 * np.degrees(np.arctan(cam['width'] / 2 / cam['fx']))),
            'v': float(2 * np.degrees(np.arctan(cam['height'] / 2 / cam['fy']))),
        },
        'skin': skin_payload(npz, W),
        'bones': bones_payload(npz, W, side),
        'est': est_world,
        'tattoos': {
            'ids': ids,
            'seg': seg,
            'tile': spec['tile_m'],
            'height_mm': r(height_mm, 0),
            'img': [
                'data:image/png;base64,' + base64.b64encode((folder / 'aruco' / f'{k}.png').read_bytes()).decode()
                for k in ids
            ],
            'poses': [[spec['tattoos'][k]['poses_world'][p] for k in range(len(ids))] for p in range(n)],
            'drift': r(tat_drift, 2),
        },
        'tracked': trk_world,
        'truth': {k: r(truth_dof[k], 3) for k in knee_angles.DOF},
        'estdof': {k: r(est_trk[k], 3) for k in knee_angles.DOF},
        'err': {src: {k: r(errs[src][k], 3) for k in knee_angles.DOF} for src in SOURCE_NAMES},
        'n_used': {
            'FEMUR': [int(v) for v in est_trk['n_markers_femur']],
            'TIBIA': [int(v) for v in est_trk['n_markers_tibia']],
        },
        'status': list(est_trk['status']),
        'marker_err_mm': r(marker_med, 2),
        'summary': summ,
        'stats': stats,
        'images': image_payload(folder, det, cam, projected_axes(truth, B_est, cam, n), n),
    }
    template = TEMPLATE.read_text()
    payload = json.dumps(data, separators=(',', ':'))
    (out / 'viewer.html').write_text(template.replace('/*__INLINE_DATA__*/', f'window.KT_DATA={payload};'))
    (out / 'web' / 'index.html').write_text(template)
    (out / 'web' / 'data.json').write_text(payload)
    return out / 'viewer.html'
