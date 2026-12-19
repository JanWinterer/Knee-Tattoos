"""Builds a Trial from a rendered trial folder (made by scripts/make_rendered_trial.py).

The folder holds spec.json, aruco/ and scene.npz (tattoo layout, camera and true poses, from
sim/tattoo_layout.py), scene.blend, render/ (Blender colour and depth frames) and tracked/ (marker_tracking
output). The Trial is in the camera frame, like the tracked points.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.data import io, trial
from calibrated_kabsch.data.skel import skin_note, source_name
from calibrated_kabsch.data.trial import Trial, Truth

RENDER_DIR, TRACKED_DIR = 'render', 'tracked'
SCENE_FILE, SPEC_FILE = 'scene.npz', 'spec.json'
RENDER_NOTE = 'rendered in Blender, tracked by marker_tracking'


def is_rendered(folder: str | Path) -> bool:
    return (Path(folder) / RENDER_DIR).is_dir() and (Path(folder) / SCENE_FILE).exists()


def build_trial(folder: str | Path) -> Trial:
    """Trial from a rendered + tracked folder (camera frame). Also writes the Trial files into it."""
    folder = Path(folder)
    sc = np.load(folder / SCENE_FILE)
    spec = json.loads((folder / SPEC_FILE).read_text())
    T_C_W = inv_T(sc['T_world_cam'])  # world to camera
    centres = apply_T(T_C_W, sc['centres'])  # (P,K,3)
    ids = [int(i) for i in sc['ids']]
    B_F, B_T = T_C_W @ sc['B_F'], T_C_W @ sc['B_T']  # true bone frames in camera coordinates
    side, npz = str(sc['side']), str(sc['npz'])
    truth = Truth(
        T_FT=inv_T(B_F) @ B_T,
        B_F=B_F,
        B_T=B_T,
        points={p: {m: centres[p, k] for k, m in enumerate(ids)} for p in range(len(centres))},
        knee_deg=np.asarray(sc['knee_deg'], dtype=float),
    )
    t = Trial(
        name=folder.name,
        markers=io.read_markers(folder / TRACKED_DIR / 'markers_camera.csv'),
        segment_map=io.read_segment_map(folder / 'segment_map.csv'),
        side=side,
        fps=float(spec['fps']),
        source=source_name(npz, side),
        notes=[RENDER_NOTE, skin_note(npz)],
        calib_frames=[0],
        truth=truth,
        extras={'kind': 'rendered', 'npz': npz},
    )
    trial.save(t, folder)
    return t
