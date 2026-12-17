"""Figure data of the artefact families on a few stand-in bodies, saved for viz/knee_viz to draw.

`python -m calibrated_kabsch artefacts <config>` writes curves.csv (long format, CURVE_COLUMNS) and
artefacts.json (bodies, family settings, labels); `python -m knee_viz artefacts <config>` draws one PNG
per family from them. Synthetic: stand-in bodies (not SKEL), right leg, ASSUMED artefact amplitudes.

What each kind shows, per body and segment:
- skin: the mean displacement of the tattoo patch region (anthropometrics.patch_masks) against flexion
  while the hip is still, against the hip flexion while the knee is straight (families driven by the hip),
  and against time (the hand press, and hysteresis, which follows the flexion speed).
- markers: N_TATTOOS patch tattoos per segment in the layout camera's frame (tattoo_layout.layout_camera):
  the share missing against time (dropout); the RMS error along the ray against flexion and against depth.
- holds: the rotation and translation error of the measured bone frame at the holds of calibration_holds.
Skin coefficients come from each body's seed; recording noise from shard seed = body index.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.data.dataset import Body
from calibrated_kabsch.data.skel import bone_indices, farthest_points, true_bone_frames
from calibrated_kabsch.sim.anthropometrics import patch_masks
from calibrated_kabsch.sim.artefacts.base import MarkerContext, SkinMotion, family_rng
from calibrated_kabsch.sim.artefacts.registry import (
    artefact_label,
    config_paths,
    get_family,
    load_family_config,
    skin_displacement,
)
from calibrated_kabsch.sim.motion_presets import (
    CALIBRATION_HOLD_FLEXIONS_DEG,
    calibration_hold_frames,
    calibration_holds,
    cosine_ease,
    empty_table,
)
from calibrated_kabsch.sim.motion_table import validate_motion_table
from calibrated_kabsch.sim.population import sample_bodies
from calibrated_kabsch.sim.skel6dof import augment_to_6dof
from calibrated_kabsch.sim.sta_field import SEGMENTS
from calibrated_kabsch.sim.standin import StandinShape, standin_arrays
from calibrated_kabsch.sim.tattoo_layout import LAYOUT_FPS, layout_camera

FIGURE_LABEL = 'synthetic: stand-in bodies (not SKEL), right leg; ASSUMED artefact amplitudes, not measured'
CURVE_COLUMNS = ['family', 'body_id', 'segment', 'panel', 'style', 'x_name', 'x', 'y_name', 'y']
CURVES_CSV, ARTEFACTS_JSON = 'curves.csv', 'artefacts.json'
SIDE = 'right'
PATCH = {'FEMUR': 'thigh', 'TIBIA': 'shank'}
N_TATTOOS = 8  # per segment, for the marker families
KNEE_MOVE_S, PAUSE_S, HIP_MOVE_S = 3.0, 1.0, 2.0  # figure motion: each way, then the pause, then each way
KNEE_MAX_DEG, HIP_MAX_DEG = 90.0, 45.0


def figure_motion(fps: float = LAYOUT_FPS) -> tuple[pd.DataFrame, np.ndarray]:
    """The figure motion and the phase of every frame ('knee', 'pause', 'hip').

    Knee 0 -> 90 -> 0 deg with the hip still, a pause with the hand pressing (hand_press = 1), then hip
    flexion 0 -> 45 -> 0 deg with the knee straight. Each move is a cosine ease. ASSUMED test motion.
    """

    def move(start: float, end: float, seconds: float) -> np.ndarray:
        n = int(round(seconds * fps))
        return cosine_ease(start, end, np.arange(1, n + 1) / n)

    knee = np.concatenate([[0.0], move(0.0, KNEE_MAX_DEG, KNEE_MOVE_S), move(KNEE_MAX_DEG, 0.0, KNEE_MOVE_S)])
    n_pause = int(round(PAUSE_S * fps))
    hip = np.concatenate([move(0.0, HIP_MAX_DEG, HIP_MOVE_S), move(HIP_MAX_DEG, 0.0, HIP_MOVE_S)])
    phases = np.array(['knee'] * len(knee) + ['pause'] * n_pause + ['hip'] * len(hip))
    table = empty_table(len(phases))
    table['flexion_deg'] = np.concatenate([knee, np.zeros(n_pause + len(hip))])
    table['hip_flex_deg'] = np.concatenate([np.zeros(len(knee) + n_pause), hip])
    table['hand_press'] = (phases == 'pause').astype(int)
    return validate_motion_table(table), phases


def body_npz(body: Body, table: pd.DataFrame) -> dict:
    """The 6-DOF npz of a stand-in body moved by the table (right leg, no skin artefact)."""
    arrays = standin_arrays(SIDE, motion=table, dtype=np.float64, shape=StandinShape(**body.shape))
    return augment_to_6dof(arrays, table, SIDE)


def rows(family: str, body_id: str, segment: str, panel: str, style: str, x_name: str, x, y_name: str, y) -> list:
    return [
        [family, body_id, segment, panel, style, x_name, float(xi), y_name, float(yi)]
        for xi, yi in zip(np.atleast_1d(x), np.atleast_1d(y), strict=True)
    ]


def skin_rows(name: str, params, body: Body, npz: dict, table: pd.DataFrame, phases: np.ndarray) -> list:
    """Mean patch displacement (mm) per segment against flexion, hip flexion or time."""
    family = get_family(name)
    motion = SkinMotion(npz, table, SIDE)
    size_mm = np.linalg.norm(skin_displacement(name, params, motion, body.seed, body.anthropometrics), axis=-1) * 1e3
    masks = patch_masks(npz)
    panels = [('flexion', 'flexion_deg', phases == 'knee')]
    if 'hip' in family.drivers:
        panels.append(('hip', 'hip_flex_deg', phases == 'hip'))
    if {'hand_press', 'flexion_speed'} & set(family.drivers):
        panels.append(('time', 'time_s', np.ones(len(phases), dtype=bool)))
    out = []
    for segment in SEGMENTS:
        mean_mm = size_mm[:, masks[PATCH[segment]]].mean(axis=1)
        for panel, x_name, keep in panels:
            x = table['frame'].to_numpy() / LAYOUT_FPS if x_name == 'time_s' else table[x_name].to_numpy()
            out += rows(
                name, body.body_id, segment, panel, 'line', x_name, x[keep], 'patch_displacement_mm', mean_mm[keep]
            )
    return out


def tattoo_markers(npz: dict) -> tuple[dict, dict[str, list[int]]]:
    """N_TATTOOS patch vertices per segment as markers in the layout camera frame, and the ids per segment."""
    masks = patch_masks(npz)
    _, tibia = bone_indices(SIDE)
    T_cam_world = inv_T(layout_camera(np.asarray(npz['joints'], dtype=float)[0, tibia], SIDE))
    skin = np.asarray(npz['skin_verts_no_sta'], dtype=float)
    vertices, ids = [], {}
    for segment in SEGMENTS:
        candidates = np.flatnonzero(masks[PATCH[segment]])
        chosen = candidates[farthest_points(skin[0, candidates], N_TATTOOS, 0)]
        ids[segment] = list(range(len(vertices), len(vertices) + len(chosen)))
        vertices += chosen.tolist()
    in_camera = apply_T(T_cam_world, skin[:, vertices])  # (P, K, 3)
    return {f: {k: in_camera[f, k] for k in range(len(vertices))} for f in range(len(skin))}, ids


def marker_rows(name: str, params, body: Body, shard_seed: int, npz: dict, table: pd.DataFrame, phases) -> list:
    """dropout: share missing against time; depth noise: RMS ray error (mm) against flexion and depth."""
    markers, ids = tattoo_markers(npz)
    rng = family_rng(name, 'markers', shard_seed)
    noisy = get_family(name).apply(markers, params, rng, MarkerContext(keep_frames=(0,)))
    frames = sorted(markers)
    time_s = np.asarray(frames) / LAYOUT_FPS
    out = []
    for segment in SEGMENTS:
        if name == 'dropout':
            missing = [np.mean([m not in noisy[f] for m in ids[segment]]) for f in frames]
            out += rows(name, body.body_id, segment, 'time', 'line', 'time_s', time_s, 'missing_share', missing)
            continue
        true = np.array([[markers[f][m] for m in ids[segment]] for f in frames])  # (P, K, 3) camera frame
        error = np.array([[noisy[f][m] for m in ids[segment]] for f in frames]) - true
        rms_mm = np.sqrt(np.mean(np.sum(error**2, axis=-1), axis=1)) * 1e3
        knee = phases == 'knee'
        flexion = table['flexion_deg'].to_numpy()
        out += rows(
            name,
            body.body_id,
            segment,
            'flexion',
            'line',
            'flexion_deg',
            flexion[knee],
            'ray_error_rms_mm',
            rms_mm[knee],
        )
        out += rows(
            name,
            body.body_id,
            segment,
            'depth',
            'points',
            'depth_m',
            true[..., 2].mean(axis=1),
            'ray_error_rms_mm',
            rms_mm,
        )
    return out


def hold_rows(name: str, params, body: Body, shard_seed: int) -> list:
    """Rotation (deg) and translation (mm) error of the measured bone frame at each calibration hold."""
    table = calibration_holds()
    hold_frames = [list(frames)[len(frames) // 2] for frames in calibration_hold_frames()]  # middle of each hold
    T_world_femur, T_world_tibia = true_bone_frames(body_npz(body, table), SIDE)
    true = {'FEMUR': T_world_femur[hold_frames], 'TIBIA': T_world_tibia[hold_frames]}
    measured = get_family(name).apply(true, params, family_rng(name, 'holds', shard_seed))
    out = []
    for segment in SEGMENTS:
        error = inv_T(true[segment]) @ measured[segment]
        rotation_deg = np.degrees(Rotation.from_matrix(error[:, :3, :3]).magnitude())
        translation_mm = np.linalg.norm(error[:, :3, 3], axis=1) * 1e3
        x = CALIBRATION_HOLD_FLEXIONS_DEG
        out += rows(
            name,
            body.body_id,
            segment,
            'hold_rotation',
            'points',
            'hold_flexion_deg',
            x,
            'rotation_error_deg',
            rotation_deg,
        )
        out += rows(
            name,
            body.body_id,
            segment,
            'hold_translation',
            'points',
            'hold_flexion_deg',
            x,
            'translation_error_mm',
            translation_mm,
        )
    return out


def family_curves(configs: list[tuple[str, object]], bodies: list[Body]) -> pd.DataFrame:
    """CURVE_COLUMNS rows of every family on every body."""
    table, phases = figure_motion()
    out = []
    for index, body in enumerate(bodies):
        npz = body_npz(body, table)
        for name, params in configs:
            kind = get_family(name).kind
            if kind == 'skin':
                out += skin_rows(name, params, body, npz, table, phases)
            elif kind == 'markers':
                out += marker_rows(name, params, body, index, npz, table, phases)
            else:
                out += hold_rows(name, params, body, index)
    return pd.DataFrame(out, columns=CURVE_COLUMNS)


def write_curves(config: str | Path | list, out_dir: str | Path, n_bodies: int = 3, seed: int = 0) -> list[Path]:
    """Write curves.csv and artefacts.json for the family config(s) (a file, a folder, or a list of them).

    Returns:
        [curves.csv, artefacts.json].
    """
    paths = [p for c in (config if isinstance(config, list) else [config]) for p in config_paths(c)]
    configs = [load_family_config(path) for path in paths]
    bodies = sample_bodies(n_bodies, 'standin', seed)
    curves = family_curves(configs, bodies)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curves.to_csv(out_dir / CURVES_CSV, index=False)
    meta = {
        'label': FIGURE_LABEL,
        'population_seed': seed,
        'motion': 'knee 0-90-0 deg (hip still), 1 s hand press, hip flexion 0-45-0 deg (knee straight); '
        'holds: calibration_holds',
        'bodies': [asdict(body) for body in bodies],
        'families': {
            name: {
                'kind': get_family(name).kind,
                'config': str(path),
                'params': asdict(params),
                'label': artefact_label(params),
            }
            for path, (name, params) in zip(paths, configs, strict=True)
        },
    }
    (out_dir / ARTEFACTS_JSON).write_text(json.dumps(meta, indent=2) + '\n')
    return [out_dir / CURVES_CSV, out_dir / ARTEFACTS_JSON]
