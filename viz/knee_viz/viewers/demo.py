"""3D viewer for the surgical demo: <run>/viewer.html and <run>/web/ (page: templates/demo.html).

The run's numbers come from its run folder (tables, bone_frames.npz, diagnostics.npz). The simulated scene
(world frame W: true bone frames, tattoo positions and normals, the camera, the motion's phases) is not a run
output; scripts/run_demo.py passes it as a DemoScene of plain arrays.

scene_from_layout builds the scene from a layout trial folder instead (SKEL or stand-in, scene.npz of
sim/tattoo_layout.py), turned into W. The page still draws bones and skin as simple shapes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T, make_T
from calibrated_kabsch.data import io, run_folder
from calibrated_kabsch.data.rendered import SCENE_FILE
from calibrated_kabsch.data.skel import bone_indices
from calibrated_kabsch.evaluation.metrics import SOURCE_NAMES
from knee_viz.viewers import page
from knee_viz.viewers.payload import dof_summary, local_points, rounded

TEMPLATE = 'demo.html'
SIM_RADIUS = {'FEMUR': 0.07, 'TIBIA': 0.055}  # m, skin cylinders of the simulated scene


@dataclass
class DemoScene:
    """The simulated scene in the world frame W, metres. n frames, K tattoos (ids order)."""

    t: np.ndarray  # (n,) s
    phase: np.ndarray  # (n,) phase index per frame
    spans: list  # (name, start s, end s) per phase
    dof: dict  # knee_angles.DOF -> (n,) true clinical values
    T_W_C: np.ndarray  # (4, 4) camera in W
    ids: list[int]
    positions: np.ndarray  # (n, K, 3) true tattoo positions
    normals: np.ndarray  # (n, K, 3) tattoo normals
    B_F: np.ndarray  # (n, 4, 4) true femur frame
    B_T: np.ndarray  # (n, 4, 4) true tibia frame
    femur_len: float
    tibia_len: float
    fps: int = 30  # frames per second of t
    radius: dict = field(default_factory=lambda: dict(SIM_RADIUS))  # skin cylinder radius per segment, m
    page: dict | None = None  # overrides for a scene that is not the simulated one: lede, footer, room


def scene_from_simulation(sim, spans: list, femur_len: float, tibia_len: float) -> DemoScene:
    """DemoScene from a sim/scenario.Simulation (read by attribute; knee_viz may not import sim)."""
    ids = sorted(sim.true_W[0])
    frames = range(len(sim.motion.t))
    return DemoScene(
        t=sim.motion.t,
        phase=sim.motion.phase,
        spans=spans,
        dof=sim.motion.dof,
        T_W_C=sim.T_W_C,
        ids=ids,
        positions=np.array([[sim.true_W[i][mid][0] for mid in ids] for i in frames]),
        normals=np.array([[sim.true_W[i][mid][1] for mid in ids] for i in frames]),
        B_F=sim.B_F_W,
        B_T=sim.B_T_W,
        femur_len=femur_len,
        tibia_len=tibia_len,
    )


def scene_from_layout(
    folder: str | Path,
    R_W_anat0: np.ndarray,
    hip_W: np.ndarray,
    fps: int,
    phase: np.ndarray,
    spans: list,
    page: dict | None = None,
) -> DemoScene:
    """DemoScene from a layout trial folder (scene.npz of sim/tattoo_layout.py, model world), turned into W.

    One rigid transform moves the model world so that the pose-0 femur frame has the axes R_W_anat0 (3, 3)
    and the hip sits at hip_W (3,) m, femur_len along -Z from the knee. Bone lengths come from the npz
    joints at pose 0 (hip to knee, knee to ankle). The skin radius of a segment is the median distance of
    its tattoo centres from the bone's long axis at pose 0. page: {'lede': str, 'footer': [str], 'room': bool}
    for the page text, and room False to leave out the table, torso and other leg.
    """
    with np.load(Path(folder) / SCENE_FILE) as z:
        scene = {key: z[key] for key in z.files}
    side = str(scene['side'])
    femur_index, tibia_index = bone_indices(side)
    with np.load(str(scene['npz'])) as export:  # only the joints: the export holds every frame's meshes
        joints = np.asarray(export['joints'][0], dtype=float)
    femur_len = float(np.linalg.norm(joints[femur_index] - joints[tibia_index]))
    tibia_len = float(np.linalg.norm(joints[tibia_index] - joints[tibia_index + 1]))  # the talus joint is next
    B_F_W0 = make_T(R_W_anat0, np.asarray(hip_W, dtype=float) - femur_len * R_W_anat0[:, 2])
    T_W_model = B_F_W0 @ inv_T(scene['B_F'][0])
    B_F, B_T = T_W_model @ scene['B_F'], T_W_model @ scene['B_T']
    ids = [int(i) for i in scene['ids']]
    segment_map = io.read_segment_map(Path(folder) / 'segment_map.csv')
    segments = [segment_map[i][0] for i in ids]
    radius = {}
    for seg, B0 in (('FEMUR', B_F[0]), ('TIBIA', B_T[0])):
        local = local_points(B0, apply_T(T_W_model, scene['centres'][0][[s == seg for s in segments]]))
        radius[seg] = round(float(np.median(np.hypot(local[:, 0], local[:, 1]))), 4)
    n = len(B_F)
    return DemoScene(
        t=np.arange(n) / fps,
        phase=np.asarray(phase),
        spans=spans,
        dof=knee_angles.decompose(inv_T(B_F) @ B_T, side),
        T_W_C=T_W_model @ scene['T_world_cam'],
        ids=ids,
        positions=apply_T(T_W_model, scene['centres']),
        normals=scene['normals'] @ T_W_model[:3, :3].T,
        B_F=B_F,
        B_T=B_T,
        femur_len=femur_len,
        tibia_len=tibia_len,
        fps=fps,
        radius=radius,
        page=page,
    )


def pose12(T: np.ndarray) -> list | None:
    """Top three rows rounded to 5 digits; None if any entry is not finite."""
    return None if not np.all(np.isfinite(T)) else [round(float(v), 5) for v in T[:3, :].ravel()]


def tracked_world(diag: dict, ids: list[int], T_W_C: np.ndarray, n: int) -> list:
    """Per frame and tattoo: the tracked point (diagnostics Q, camera frame) in W, None where not seen."""
    row_of = {int(f): i for i, f in enumerate(diag['frame'])}
    column_of = {int(m): k for k, m in enumerate(diag['ids'])}
    out = []
    for i in range(n):
        row = []
        for mid in ids:
            p = diag['Q'][row_of[i], column_of[mid]] if i in row_of and mid in column_of else None
            row.append(
                None if p is None or not np.all(np.isfinite(p)) else [round(float(c), 4) for c in apply_T(T_W_C, p)]
            )
        out.append(row)
    return out


def build_payload(run_dir: str | Path, scene: DemoScene, real: dict | None) -> dict:
    """The page's data: the run folder's numbers on the scene. real: load_real() of the rigid-scene run."""
    run = run_folder.read(run_dir)
    diag = run_folder.read_diagnostics(run_dir)
    bones = run_folder.read_bone_frames(run_dir)
    est, errors = run.estimates, run.errors
    segment_of = {int(m): str(s) for m, s in zip(diag['ids'], diag['segment'], strict=True)}
    n, T_W_C = len(scene.t), scene.T_W_C
    return {
        'label': run.meta['label'],
        'fps': scene.fps,
        't': rounded(scene.t, 3),
        'phases': [{'name': name, 'start': float(a), 'end': float(b)} for name, a, b in scene.spans],
        'phase': [int(p) for p in scene.phase],
        'cam': [round(float(v), 5) for v in T_W_C[:3, :].ravel()],
        'femur_len': scene.femur_len,
        'tibia_len': scene.tibia_len,
        'radius': scene.radius,
        'ids': scene.ids,
        'seg': [segment_of[i] for i in scene.ids],
        'BF': [pose12(B) for B in scene.B_F],
        'BT': [pose12(B) for B in scene.B_T],
        'BF_est': [pose12(T_W_C @ B) for B in bones['B_F']],
        'BT_est': [pose12(T_W_C @ B) for B in bones['B_T']],
        'markers': [[[round(float(c), 4) for c in p] for p in frame] for frame in scene.positions],
        'normals': [[[round(float(c), 3) for c in p] for p in frame] for frame in scene.normals],
        'tracked': tracked_world(diag, scene.ids, T_W_C, n),
        'truth': {k: rounded(scene.dof[k], 3) for k in knee_angles.DOF},
        'est': {k: rounded(est[k], 3) for k in knee_angles.DOF},
        'err': {src: {k: rounded(errors[src][k], 3) for k in knee_angles.DOF} for src in SOURCE_NAMES},
        'n_used': {
            'FEMUR': [int(v) for v in est['n_markers_femur']],
            'TIBIA': [int(v) for v in est['n_markers_tibia']],
        },
        'marker_err_mm': rounded(run.marker_errors['median_mm'], 2),
        'summary': {src: dof_summary(errors[src], ('median', 'p95')) for src in SOURCE_NAMES},
        'real': real,
        **(scene.page or {}),
    }


def load_real(run_dir: str | Path) -> dict | None:
    """Summary of the real rigid-scene run (scripts/make_rigid_trial.py), if present."""
    p = Path(run_dir)
    if not (p / 'summary.csv').exists() or not (p / 'pair_distances.csv').exists():
        return None
    s = pd.read_csv(p / 'summary.csv', header=[0, 1], index_col=0)['total']
    est = pd.read_csv(p / 'estimates.csv')
    pairs = pd.read_csv(p / 'pair_distances.csv')
    return {
        'sigma_marker_mm': float(np.median(pairs['sd_mm']) / np.sqrt(2)),
        'frames': int(len(est)),
        'frames_ok': int((est['status'] == 'OK').sum()),
        'markers': int(len(set(pairs['id_a']) | set(pairs['id_b']))),
        'dof': {k: {'median': float(s.loc[k, 'median']), 'p95': float(s.loc[k, 'p95'])} for k in knee_angles.DOF},
    }


def write_viewer(payload: dict, out: str | Path) -> Path:
    """out/viewer.html (one file, works offline) and out/web/{index.html, data.json, vendor/}."""
    out = Path(out)
    page.write_web(out / 'web', TEMPLATE, payload)
    return page.write_page(out / 'viewer.html', TEMPLATE, 'KT_DATA', payload)
