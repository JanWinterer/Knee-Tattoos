"""Places tattoos and the camera for a rendered trial, and writes what Blender needs to render it.

Tattoo sites are skin vertices outside the knee band that face the camera and stay in the image in every
pose, spread out by farthest-point sampling. Each tattoo is a flat ArUco square 0.6 mm above its vertex,
aligned with the skin normal, so it moves with SKEL's skin. The camera uses OpenCV axes and an 87 degree
field of view (like the D456) and sits about 0.65 m lateral and slightly anterior of the knee.

prepare() writes spec.json, aruco/<id>.png, segment_map.csv and scene.npz (true tattoo and bone poses)
into the trial folder. It needs OpenCV. layout_trial() makes a Trial from them without rendering: the true
tattoo centres are the markers (scripts/make_trial.py skel6dof, scripts/run_demo.py --layout).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T, make_T
from calibrated_kabsch.data import io
from calibrated_kabsch.data.skel import bone_indices, farthest_points, skin_note, source_name, true_bone_frames
from calibrated_kabsch.data.trial import Trial, Truth

TRACKER = 'aruco_4x4_50'
MARKER_PX, QUIET_PX = 120, 20  # marker image: 6 cells x 20 px, plus one white cell around it
SURFACE_OFFSET_M = 0.0006
LAYOUT_NOTE = 'tattoo layout of a rendered trial, true tattoo centres (no rendering, no tracker)'
LAYOUT_FPS = 10.0  # frame rate of a layout trial: that of the exam and calibration_holds presets
# Tattoo patch region (prepare's defaults; sim/anthropometrics.py measures tissue thickness there): pose-0
# height above the knee of the thigh band and below it of the shank band, the largest distance from the knee,
# and the largest angle between the skin normal and the view ray.
BAND_ABOVE_MM, BAND_BELOW_MM, MAX_DIST_MM, MAX_VIEW_DEG = 100.0, 50.0, 320.0, 60.0
SKEL_UP = np.array([0.0, 1.0, 0.0])  # SKEL world: y up, x subject left, z forward

logger = logging.getLogger(__name__)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals for (P,N,3) vertices."""
    V = np.asarray(V, dtype=float)
    # face normals per pose; their length is twice the face area, which gives the weighting
    fn = np.cross(V[:, F[:, 1]] - V[:, F[:, 0]], V[:, F[:, 2]] - V[:, F[:, 0]])  # (P,F,3)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, (slice(None), F[:, k]), fn)  # add each face normal to its three vertices
    return N / np.linalg.norm(N, axis=-1, keepdims=True)


def outward_vertex_normals(skin_verts: np.ndarray, skin_faces: np.ndarray) -> np.ndarray:
    """Unit vertex normals pointing out of the leg, per frame.

    Args:
        skin_verts: (P, V, 3).
        skin_faces: (F, 3).

    Returns:
        (P, V, 3) unit normals.
    """
    normals = vertex_normals(skin_verts, np.asarray(skin_faces))
    centre = skin_verts[0].mean(axis=0)
    # if most normals point towards the centre at pose 0, the mesh is wound inward: flip them all
    if np.mean(np.sum(normals[0] * (skin_verts[0] - centre), axis=1)) < 0:
        normals = -normals
    return normals


def band_masks(
    verts0: np.ndarray,
    label: np.ndarray,
    knee0: np.ndarray,
    side: str,
    band_above_mm: float = BAND_ABOVE_MM,
    band_below_mm: float = BAND_BELOW_MM,
    max_dist_mm: float = MAX_DIST_MM,
) -> dict[str, np.ndarray]:
    """The tattoo bands at pose 0, {'FEMUR': (V,) bool, 'TIBIA': (V,) bool}: thigh skin more than band_above_mm
    above the knee, shank skin more than band_below_mm below it, both within max_dist_mm of the knee height.

    Args:
        verts0: (V, 3) skin vertices at pose 0, SKEL world. label: (V,) bone index per vertex.
        knee0: (3,) knee centre at pose 0.
    """
    femur, tibia = bone_indices(side)
    height = (verts0 - knee0) @ SKEL_UP  # height of every skin vertex above the knee
    near = np.abs(height) < max_dist_mm / 1000
    return {
        'FEMUR': (label == femur) & (height > band_above_mm / 1000) & near,
        'TIBIA': (label == tibia) & (height < -band_below_mm / 1000) & near,
    }


def camera_points(T_world_cam: np.ndarray, points_world: np.ndarray, ids: list[int]) -> dict:
    """(P, K, 3) world points as {frame: {ids[k]: (3,) camera frame}}."""
    in_camera = apply_T(inv_T(T_world_cam), points_world)
    return {frame: {i: in_camera[frame, k] for k, i in enumerate(ids)} for frame in range(len(in_camera))}


def camera_truth(
    T_world_cam: np.ndarray, B_world_F: np.ndarray, B_world_T: np.ndarray, points: dict, knee_deg
) -> Truth:
    """Truth in the camera frame: the true bone frames (P, 4, 4) moved from the world into the camera, the
    true points (already in the camera frame), and the flexion per frame (deg)."""
    T_cam_world = inv_T(T_world_cam)
    B_F, B_T = T_cam_world @ B_world_F, T_cam_world @ B_world_T
    return Truth(T_FT=inv_T(B_F) @ B_T, B_F=B_F, B_T=B_T, points=points, knee_deg=np.asarray(knee_deg, dtype=float))


def look_at_cv(position: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """T_world_cam for an OpenCV camera (x right, y down, z forward) at position looking at target."""
    z = (target - position) / np.linalg.norm(target - position)
    x = np.cross(z, up)  # image x: perpendicular to the view and to up
    x /= np.linalg.norm(x)
    return make_T(np.column_stack([x, np.cross(z, x), z]), position)  # y = z x x points down in the image


def project(T_W_C, P_W, fx, cx, cy):
    Pc = apply_T(inv_T(T_W_C), P_W)
    # pinhole projection: u = fx * x / z + cx, v = fx * y / z + cy; also returns the depth
    return np.stack([fx * Pc[..., 0] / Pc[..., 2] + cx, fx * Pc[..., 1] / Pc[..., 2] + cy], -1), Pc[..., 2]


def layout_camera(knee0: np.ndarray, side: str) -> np.ndarray:
    """T_world_cam of the layout camera (OpenCV axes), placed relative to the pose-0 knee centre in SKEL world:
    0.60 m lateral, 0.22 m anterior and 0.06 m below the knee, looking just below and behind it."""
    lateral = np.array([-1.0, 0, 0]) if side == 'right' else np.array([1.0, 0, 0])  # x = subject's left
    up, anterior = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    cam_pos = knee0 + 0.60 * lateral + 0.22 * anterior - 0.06 * up
    return look_at_cv(cam_pos, knee0 - 0.06 * up - 0.06 * anterior, up)


def neighbour(F: np.ndarray, v: int) -> int:
    """A vertex sharing a face with v (fixed choice, gives the tattoo's in-plane axis)."""
    f = F[np.any(v == F, axis=1)][0]
    return int(f[f != v][0])


def aruco_image(marker_id: int) -> np.ndarray:
    import cv2

    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    img = cv2.aruco.generateImageMarker(d, marker_id, MARKER_PX)
    return cv2.copyMakeBorder(img, QUIET_PX, QUIET_PX, QUIET_PX, QUIET_PX, cv2.BORDER_CONSTANT, value=255)


def prepare(
    npz_path: str | Path,
    folder: str | Path,
    n_per_segment: int = 8,
    size_mm: float = 30.0,
    fps: float = 15.0,
    width: int = 1280,
    height: int = 720,
    hfov_deg: float = 87.0,
    max_view_deg: float = MAX_VIEW_DEG,
    band_above_mm: float = BAND_ABOVE_MM,
    band_below_mm: float = BAND_BELOW_MM,
    max_dist_mm: float = MAX_DIST_MM,
) -> dict:
    """Choose tattoo sites and the camera, write spec.json, aruco/, segment_map.csv, scene.npz. Returns the spec."""
    import cv2

    out = Path(folder)
    (out / 'aruco').mkdir(parents=True, exist_ok=True)
    npz = io.load_npz(npz_path)
    side = str(npz['side'])
    _, ti = bone_indices(side)
    V = np.asarray(npz['skin_verts'], dtype=float)  # (P,N,3) SKEL world
    F = np.asarray(npz['skin_faces'])
    label = np.asarray(npz['skin_label'])
    N = outward_vertex_normals(V, F)
    knee0 = np.asarray(npz['joints'], dtype=float)[0, ti]

    fx = width / 2 / np.tan(np.radians(hfov_deg) / 2)  # focal length in pixels from the horizontal field of view
    cx, cy = width / 2 - 0.5, height / 2 - 0.5  # pixel-centre convention of marker_tracking
    T_W_C = layout_camera(knee0, side)
    cam_pos = T_W_C[:3, 3]

    # candidate tattoo sites
    view = (T_W_C[:3, 3] - V) / np.linalg.norm(T_W_C[:3, 3] - V, axis=-1, keepdims=True)
    # faces the camera within max_view_deg in every pose
    facing = (np.sum(N * view, axis=-1) > np.cos(np.radians(max_view_deg))).all(axis=0)
    uv, z = project(T_W_C, V, fx, cx, cy)
    margin = 40
    inside = (
        (uv[..., 0] > margin)
        & (uv[..., 0] < width - margin)
        & (uv[..., 1] > margin)
        & (uv[..., 1] < height - margin)
        & (z > 0.2)
    ).all(axis=0)
    seg_masks = band_masks(V[0], label, knee0, side, band_above_mm, band_below_mm, max_dist_mm)
    chosen, segment_map = [], {}
    for seg, base in seg_masks.items():
        cand = np.flatnonzero(base & facing & inside)
        if len(cand) < 3:
            raise ValueError(f'only {len(cand)} visible {seg} candidates; move the camera or relax max_view_deg')
        for v in cand[farthest_points(V[0, cand], n_per_segment, int(np.argmin(V[0, cand][:, 1])))]:
            segment_map[len(chosen)] = (seg, True)
            chosen.append(int(v))
        logger.info('%s: %d visible candidate vertices, %d tattoos', seg, len(cand), n_per_segment)

    # tattoo poses per frame (SKEL world): origin above the skin, z = normal, y toward a neighbour vertex
    size = size_mm / 1000
    poses = np.zeros((len(V), len(chosen), 4, 4))
    for k, v in enumerate(chosen):
        nb = neighbour(F, v)
        for p in range(len(V)):
            n = N[p, v]
            t = V[p, nb] - V[p, v]
            y = t - (t @ n) * n  # direction to the neighbour, projected into the skin plane
            y /= np.linalg.norm(y)
            # tattoo axes x = y cross n, y, z = skin normal; centre just above the skin
            poses[p, k] = make_T(np.column_stack([np.cross(y, n), y, n]), V[p, v] + SURFACE_OFFSET_M * n)
        cv2.imwrite(str(out / 'aruco' / f'{k}.png'), aruco_image(k))

    io.write_segment_map(out / 'segment_map.csv', segment_map)
    B_F, B_T = true_bone_frames(npz, side)
    np.savez_compressed(
        out / 'scene.npz',
        centres=poses[:, :, :3, 3],
        normals=poses[:, :, :3, 2],
        vertex=np.array(chosen),
        T_world_cam=T_W_C,
        B_F=B_F,
        B_T=B_T,
        knee_deg=npz['knee_deg'],
        ids=np.arange(len(chosen)),
        side=np.array(side),
        npz=np.array(str(Path(npz_path).resolve())),
    )
    spec = {
        'source_npz': str(Path(npz_path).resolve()),
        'side': side,
        'n_frames': len(V),
        'fps': fps,
        'width': width,
        'height': height,
        'fx': fx,
        'fy': fx,
        'cx': cx,
        'cy': cy,
        'depth_scale_m': 0.0001,
        'world': 'SKEL world (y up, x subject left, z forward), metres',
        'T_world_cam': T_W_C.tolist(),
        'tracker': TRACKER,
        'size_m': size,
        'tile_m': size * (MARKER_PX + 2 * QUIET_PX) / MARKER_PX,
        'tattoos': [
            {
                'id': k,
                'segment': segment_map[k][0],
                'image': str((out / 'aruco' / f'{k}.png').resolve()),
                'poses_world': [[round(float(x), 6) for x in poses[p, k].ravel()] for p in range(len(V))],
            }
            for k in range(len(chosen))
        ],
    }
    (out / 'spec.json').write_text(json.dumps(spec))
    dist = np.linalg.norm(V[:, chosen] - cam_pos, axis=-1)
    logger.info(
        'Camera %.2f m from the knee; tattoos at %.2f-%.2f m, about %.0f-%.0f px wide',
        np.linalg.norm(cam_pos - knee0),
        dist.min(),
        dist.max(),
        fx * size / dist.max(),
        fx * size / dist.min(),
    )
    return spec


def layout_trial(npz_path: str | Path, folder: str | Path, n_per_segment: int) -> Trial:
    """Tattoo sites and camera from prepare(); the true tattoo centres are the markers (no rendering).

    Args:
        npz_path: the 6-DOF npz.
        folder: trial folder; tattoo_layout writes spec.json, aruco/, segment_map.csv and scene.npz into it.
        n_per_segment: tattoos per segment.

    Returns:
        A Trial in the camera frame, like a rendered trial, with truth (bone frames and tattoo centres).
    """
    prepare(npz_path, folder, n_per_segment=n_per_segment, fps=LAYOUT_FPS)  # spec.json: the motion's rate
    scene = np.load(Path(folder) / 'scene.npz')
    markers = camera_points(scene['T_world_cam'], scene['centres'], [int(i) for i in scene['ids']])  # true centres
    truth = camera_truth(scene['T_world_cam'], scene['B_F'], scene['B_T'], markers, scene['knee_deg'])
    side = str(scene['side'])
    return Trial(
        name=Path(folder).name,
        markers=markers,
        segment_map=io.read_segment_map(Path(folder) / 'segment_map.csv'),
        side=side,
        fps=LAYOUT_FPS,
        source=source_name(npz_path, side) + ', tattoo layout',
        notes=[LAYOUT_NOTE, skin_note(npz_path)],
        truth=truth,
        extras={'kind': 'skel6dof_layout', 'npz': str(npz_path)},
    )
