"""3D viewer of a rendered or layout trial's run: <run>/viewer.html and <run>/web/ (page: templates/skel.html).

Reads the run folder (tables, bone_frames.npz, diagnostics.npz) and the trial folder named in its run.json:
the SKEL skin and bone meshes per pose, the true and estimated bone frames, the tattoos and tracked points,
the camera, the rendered frames and the numbers. Coordinates are SKEL world (metres, y up), which three.js
also uses. Needs OpenCV for the JPEG frames.

A layout trial (scripts/make_skel6dof_trials.py: the tattoo sites and camera of sim/tattoo_layout.py, true
tattoo centres as markers) has no render: its page has no camera images, and its tracking error is 0.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import apply_T
from calibrated_kabsch.data import io, run_folder
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.rendered import RENDER_DIR, SCENE_FILE, SPEC_FILE, is_rendered
from calibrated_kabsch.data.skel import bone_indices, gender_of, is_skel6dof
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.evaluation.metrics import SOURCE_NAMES
from calibrated_kabsch.evaluation.tracker import detection_table
from knee_viz.viewers import page
from knee_viz.viewers.payload import b64, bone_world_frames, bones_payload, dof_summary, local_points, mat12, rounded

TEMPLATE = 'skel.html'
DRIFT_STEP_MM = 0.25  # skin drift sent as uint8 in 0.25 mm steps (saturates at 63.75 mm)
IMAGE_MAX_H = 560


def drift_against(W: np.ndarray, P: np.ndarray) -> np.ndarray:
    """(P,N,3) world points carried by frames W (P,4,4) -> distance from their pose-0 position in that frame (mm)."""
    loc = np.stack([local_points(W[p], P[p]) for p in range(len(W))])  # positions in the bone's own frame, per pose
    return np.linalg.norm(loc - loc[0], axis=-1) * 1000  # how far each point moved relative to its bone since pose 0


def skin_payload(npz: dict, W: dict) -> dict:
    """Skin vertices per pose, faces, and each vertex's drift against its bone since pose 0."""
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


def tracked_world(diag: dict, ids: list[int], T_W_C: np.ndarray, n: int) -> list:
    """Per pose and tattoo: the tracked point (diagnostics Q, camera frame) in world, None where not seen."""
    row_of = {int(f): i for i, f in enumerate(diag['frame'])}
    column_of = {int(m): k for k, m in enumerate(diag['ids'])}
    Q = diag['Q']

    def point(p: int, marker_id: int):
        row, column = row_of.get(p), column_of.get(marker_id)
        if row is None or column is None or not np.all(np.isfinite(Q[row, column])):
            return None
        return rounded(apply_T(T_W_C, Q[row, column]), 4)

    return [[point(p, marker_id) for marker_id in ids] for p in range(n)]


def detection_stats(det: pd.DataFrame) -> dict:
    """Tracking numbers of a rendered trial: median 3D error of a tracked tattoo (mm), tracked and possible sightings."""
    ok = det['valid'] == 1
    return {'marker_err_mm': float(np.nanmedian(det['err_mm'])), 'detected': int(ok.sum()), 'slots': int(len(det))}


def layout_stats(trial: Trial, marker_err_mm: np.ndarray, n_tattoos: int) -> dict:
    """detection_stats for a layout trial: every marker is a true centre, so the error is that of the run (0)."""
    return {
        'marker_err_mm': float(np.nanmedian(marker_err_mm)),
        'detected': int(sum(len(points) for points in trial.markers.values())),
        'slots': len(trial.truth.knee_deg) * n_tattoos,
    }


def scene_stats(scene, seg: list, tat_drift: np.ndarray, tracking: dict, est: pd.DataFrame, knee_deg: np.ndarray):
    """The numbers in the page's text. Tattoo drift is taken at the first pose of largest flexion (the last pose
    of a knee bend)."""
    peak = int(np.argmax(knee_deg))
    return {
        'femur_moves_mm': float(np.max(np.linalg.norm(scene['B_F'][:, :3, 3] - scene['B_F'][0, :3, 3], axis=1)) * 1000),
        'thigh_drift_end_mm': float(np.median(tat_drift[[s == 'FEMUR' for s in seg], peak])),
        'shank_drift_end_mm': float(np.median(tat_drift[[s == 'TIBIA' for s in seg], peak])),
        **tracking,
        'frames_ok': int((est['status'] == 'OK').sum()),
        'frames': len(knee_deg),
        'max_deg': float(knee_deg[peak]),
    }


def chain_line(rendered: bool) -> str:
    """Footer line on the processing chain: Blender and the tracker for a rendered trial, none for a layout."""
    if rendered:
        return (
            'Chain: SKEL npz → Blender (EEVEE colour, Cycles depth) → marker_tracking (ArUco detection, depth lift) → '
            'calibrated_kabsch (per-segment rigid fit, Grood-Suntay). Calibration is the oracle: true bone frames at '
            'pose 0.'
        )
    return (
        'Chain: SKEL npz → tattoo sites and camera of a rendered trial (sim/tattoo_layout.py) → true tattoo centres '
        'as markers → calibrated_kabsch (per-segment rigid fit, Grood-Suntay). No Blender render and no tracker, so '
        'the tracking error is 0. Calibration is the oracle: true bone frames at pose 0.'
    )


def skin_line(rendered: bool, six_dof: bool) -> str:
    """Footer line on what the estimation error is, and which script made the trial."""
    script = 'make_rendered_trial.py' if rendered else 'make_skel6dof_trials.py'
    if six_dof:
        cause = (
            "The estimation error is the skin moving over its bones: the model's linear blend skinning plus the "
            'skin artefact field of the 6-DOF generator, not measured soft-tissue artefact. The generator moves the '
            'tibia in all six DOF; its motion and artefact amplitudes are ASSUMED test settings. '
        )
    else:
        cause = (
            'The estimation error is SKEL skin deforming over its bones (linear blend skinning), not measured '
            "soft-tissue artefact. SKEL's knee is a pure hinge, so the true varus, rotation and translations are 0. "
        )
    return (
        cause + f'Generated by calibrated_kabsch/scripts/{script} and knee_viz report (viz/knee_viz/viewers/skel.py).'
    )


def footer_lines(
    source, side, stats, ids, spec, height_mm, seg, cam, cam_dist, rendered=True, motion=None
) -> list[str]:
    """Provenance lines under the page. motion: the motion name of a 6-DOF generator file, None for a knee bend."""
    fem_h = height_mm[[k for k, s in enumerate(seg) if s == 'FEMUR']]
    tib_h = -height_mm[[k for k, s in enumerate(seg) if s == 'TIBIA']]
    n = stats['frames']
    if motion is None:
        movement = f'knee bent 0→{stats["max_deg"]:.0f}° in {n} poses'
    else:
        movement = f'motion "{motion}" in {n} poses, flexion up to {stats["max_deg"]:.0f}°,'
    return [
        f'Scene: {source} {side} leg, {movement} while the femur stays put '
        f'(it moves {stats["femur_moves_mm"]:.1f} mm). {len(ids)} ArUco tattoos of {spec["size_m"] * 1000:.0f} mm '
        f'glued to the skin mesh: '
        f'{len(fem_h)} on the thigh {fem_h.min() / 10:.0f}–{fem_h.max() / 10:.0f} cm above the knee centre, '
        f'{len(tib_h)} on the shank {tib_h.min() / 10:.0f}–{tib_h.max() / 10:.0f} cm below. '
        f'Depth camera ({cam["width"]}×{cam["height"]}, {np.degrees(2 * np.arctan(cam["width"] / 2 / cam["fx"])):.0f}° wide) '
        f'{cam_dist:.2f} m from the knee, lateral and anterior.',
        chain_line(rendered),
        skin_line(rendered, motion is not None),
    ]


def build_payload(run_dir: str | Path) -> dict:
    """The page's data for a run folder of a rendered or layout trial. A layout trial gets images None."""
    run = run_folder.read(run_dir)
    folder = Path(run.meta['trial_folder'])
    trial = trial_io.load(folder)
    rendered = is_rendered(folder)
    det = detection_table(folder) if rendered else None
    diag = run_folder.read_diagnostics(run_dir)
    bones = run_folder.read_bone_frames(run_dir)
    with np.load(folder / SCENE_FILE) as z:
        scene = {key: z[key] for key in z.files}
    npz = io.load_npz(trial.extras['npz'])
    side = trial.side
    spec = json.loads((folder / SPEC_FILE).read_text())
    # a layout trial has no render/camera.json; its spec.json (tattoo_layout.prepare) holds the same intrinsics
    cam = json.loads((folder / RENDER_DIR / 'camera.json').read_text()) if rendered else spec
    truth = {'B_F': trial.truth.B_F, 'B_T': trial.truth.B_T}
    knee_deg = trial.truth.knee_deg
    n = len(knee_deg)
    est = run.estimates
    B_est = {'FEMUR': bones['B_F'], 'TIBIA': bones['B_T']}
    gender = gender_of(trial.extras['npz'])
    motion = str(npz['motion_name']) if is_skel6dof(trial.extras['npz']) else None
    source = 'stand-in mesh (not SKEL)' if gender == 'standin' else f'SKEL {gender}'
    if 'body_id' in npz:  # a named body of a population (M5); the average body has none
        source += f' body {npz["body_id"]}'
    T_W_C = np.asarray(scene['T_world_cam'], dtype=float)
    _, ti = bone_indices(side)
    W = bone_world_frames(npz, scene, side)

    ids = [int(i) for i in scene['ids']]
    seg = [spec['tattoos'][k]['segment'] for k in range(len(ids))]
    centres = np.asarray(scene['centres'], dtype=float)  # (P,K,3) world
    tat_drift = np.stack(
        [
            drift_against(scene['B_F'] if s == 'FEMUR' else scene['B_T'], centres[:, [k]])[:, 0]
            for k, s in enumerate(seg)
        ]
    )  # (K,P) mm
    knee0 = np.asarray(npz['joints'], dtype=float)[0, ti]
    height_mm = (centres[0] - knee0)[:, 1] * 1000
    tracking = detection_stats(det) if rendered else layout_stats(trial, run.marker_errors['median_mm'], len(ids))
    stats = scene_stats(scene, seg, tat_drift, tracking, est, knee_deg)
    cam_dist = float(np.linalg.norm(T_W_C[:3, 3] - knee0))
    if rendered:
        lede = (
            f'Tattoos on a {source} leg, rendered in Blender as colour and depth, tracked by marker_tracking, and '
            'turned into the pose of the tibia relative to the femur, pose by pose.'
        )
    else:
        lede = (
            f'Tattoos on a {source} leg, at the sites a rendered trial would use, with their true centres as the '
            'markers, turned into the pose of the tibia relative to the femur, pose by pose. No Blender render and '
            'no tracker: there are no camera images, and the tracking error is 0.'
        )
    if gender == 'standin':
        lede += ' The leg is a stand-in mesh, not SKEL.'
    errors = run.errors
    truth_dof = knee_angles.decompose(trial.truth.T_FT, side)
    return {
        'label': run.meta['label'],
        'lede': lede,
        'footer': footer_lines(source, side, stats, ids, spec, height_mm, seg, cam, cam_dist, rendered, motion),
        'side': side,
        'n': n,
        'fps': spec['fps'] if rendered else trial.fps,  # a layout trial plays at the motion's rate
        'knee_deg': rounded(knee_deg, 2),
        'knee0': rounded(knee0, 4),
        'cam': mat12(T_W_C),
        'fov': {
            'h': float(2 * np.degrees(np.arctan(cam['width'] / 2 / cam['fx']))),
            'v': float(2 * np.degrees(np.arctan(cam['height'] / 2 / cam['fy']))),
        },
        'skin': skin_payload(npz, W),
        'bones': bones_payload(npz, W, side),
        'est': {s: [mat12(T_W_C @ B) for B in B_est[s]] for s in B_est},
        'tattoos': {
            'ids': ids,
            'seg': seg,
            'tile': spec['tile_m'],
            'height_mm': rounded(height_mm, 0),
            'img': [
                'data:image/png;base64,' + base64.b64encode((folder / 'aruco' / f'{k}.png').read_bytes()).decode()
                for k in ids
            ],
            'poses': [[spec['tattoos'][k]['poses_world'][p] for k in range(len(ids))] for p in range(n)],
            'drift': rounded(tat_drift, 2),
        },
        'tracked': tracked_world(diag, ids, T_W_C, n),
        'truth': {k: rounded(truth_dof[k], 3) for k in knee_angles.DOF},
        'estdof': {k: rounded(est[k], 3) for k in knee_angles.DOF},
        'err': {src: {k: rounded(errors[src][k], 3) for k in knee_angles.DOF} for src in SOURCE_NAMES},
        'n_used': {
            'FEMUR': [int(v) for v in est['n_markers_femur']],
            'TIBIA': [int(v) for v in est['n_markers_tibia']],
        },
        'status': list(est['status']),
        'marker_err_mm': rounded(run.marker_errors['median_mm'], 2),
        'summary': {src: dof_summary(errors[src], ('median', 'p95')) for src in SOURCE_NAMES},
        'stats': stats,
        'images': image_payload(folder, det, cam, projected_axes(truth, B_est, cam, n), n) if rendered else None,
    }


def write_viewer(run_dir: str | Path) -> Path:
    """Write <run>/viewer.html (one file, works offline) and <run>/web/{index.html, data.json, vendor/}."""
    run_dir = Path(run_dir)
    payload = build_payload(run_dir)
    page.write_web(run_dir / 'web', TEMPLATE, payload)
    return page.write_page(run_dir / 'viewer.html', TEMPLATE, 'KT_DATA', payload)
