"""One dataset shard: a body performing a motion with an artefact mix (M7; MASTER_PLAN 5.1 and 5.5).

Per body (BodyLayout, taken from the rest pose, frame 0 of its holds motion):
- tattoo sites: n skin vertices per segment, spread by farthest-point sampling over the tattoo patch region
  (sim/anthropometrics.patch_masks: the layout band facing the layout camera at pose 0). Every shard of the
  body has the same tattoos, so the holds shard calibrates the tattoos of the motion shards.
- the camera: the layout camera (sim/tattoo_layout.layout_camera) at the rest knee. Markers and truth are in
  its frame, as in a layout trial, and depth_noise_d456 runs along its rays.

Per shard (make_shard): the body's 6-DOF npz for the motion, without skin artefact (body_npz: stand-in arrays,
or a SKEL export made with the licensed models); the skin families of the mix from the body seed (tissue
seed rule); the tattoo centres, the skin vertices themselves, in the camera frame; the truth; then the
recording families of the mix from the shard seed, with the calibration frames kept by dropout.

No rendering, no tracker and no occlusion: the markers are the true centres plus the recording families, and
only dropout removes tattoos. (A fixed camera would not see every thigh tattoo through a heel slide.)
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.data import io
from calibrated_kabsch.data.dataset import HOLDS_MOTION, Body, Shard, ShardInfo, shard_file_name, shard_from_trial
from calibrated_kabsch.data.skel import (
    SKEL6DOF_LABEL,
    SKEL_NOTE,
    STANDIN_NOTE,
    bone_indices,
    farthest_points,
    true_bone_frames,
)
from calibrated_kabsch.data.trial import Trial, Truth
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.anthropometrics import patch_masks
from calibrated_kabsch.sim.artefacts.base import MarkerContext, SkinMotion
from calibrated_kabsch.sim.artefacts.registry import apply_markers, apply_skin
from calibrated_kabsch.sim.motion_presets import PRESET_NOTE, calibration_hold_frames
from calibrated_kabsch.sim.motion_table import read_motion_csv, write_motion_csv
from calibrated_kabsch.sim.skel6dof import augment_to_6dof
from calibrated_kabsch.sim.sta_field import SEGMENTS
from calibrated_kabsch.sim.standin import StandinShape, standin_arrays
from calibrated_kabsch.sim.tattoo_layout import LAYOUT_FPS, layout_camera

PATCH = {'FEMUR': 'thigh', 'TIBIA': 'shank'}  # segment -> its patch region in anthropometrics.patch_masks
EXPORT_SCRIPT = REPO / 'scripts' / 'knee_bend_export.py'
SHARD_NOTE = 'dataset shard: true tattoo centres plus the recording families (no rendering, no tracker)'


@dataclass(frozen=True)
class BodyLayout:
    """Tattoo sites and camera of one body, the same in all its shards.

    vertices: skin vertex of each tattoo; the tattoo id is its position in this tuple, femur tattoos first.
    segments: FEMUR or TIBIA per tattoo. T_world_cam: the layout camera in the mesh world (SKEL axes).
    """

    vertices: tuple[int, ...]
    segments: tuple[str, ...]
    T_world_cam: np.ndarray


def skel_export(body: Body, table: pd.DataFrame, side: str, folder: str | Path) -> tuple[dict, pd.DataFrame]:
    """The SKEL export of a body posed by the table (scripts/knee_bend_export.py, needs torch, skel and the
    licensed models). The table goes through a motion CSV, so the table returned is the one SKEL was posed
    with (10 significant digits). Files are written into folder."""
    folder = Path(folder)
    csv = write_motion_csv(table, folder / 'motion.csv')
    out = folder / 'export.npz'
    command = [
        sys.executable,
        str(EXPORT_SCRIPT),
        '--gender',
        body.gender,
        '--side',
        side,
        '--motion',
        str(csv),
        '--betas=' + ','.join(repr(float(b)) for b in body.betas),
        '--body-id',
        body.body_id,
        '--out',
        str(out),
    ]
    done = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f'SKEL export of {body.body_id} failed (exit {done.returncode}): {done.stderr[-2000:]}')
    return io.load_npz(out), read_motion_csv(csv)


def body_npz(
    body: Body, table: pd.DataFrame, side: str, folder: str | Path | None = None
) -> tuple[dict, dict, pd.DataFrame]:
    """The body moved by the table: (6-DOF npz without skin artefact, the export it was made from, the table).

    Stand-in: standin_arrays in float64 with the body's shape. SKEL: skel_export into folder (required).
    """
    if body.generator == 'standin':
        export = standin_arrays(side, motion=table, dtype=np.float64, shape=StandinShape(**body.shape))
    else:
        if folder is None:
            raise ValueError(f'body {body.body_id}: a SKEL export needs a folder for its files')
        export, table = skel_export(body, table, side, folder)
    return augment_to_6dof(export, table, side), export, table


def tattoo_vertices(npz: dict, n_per_segment: int) -> dict[str, np.ndarray]:
    """segment -> n_per_segment skin vertices of its patch region, spread by farthest-point sampling at pose 0
    from the region's first vertex. ValueError if the region has fewer vertices."""
    masks = patch_masks(npz)
    skin0 = np.asarray(npz['skin_verts_no_sta'], dtype=float)[0]
    out = {}
    for segment in SEGMENTS:
        candidates = np.flatnonzero(masks[PATCH[segment]])
        if len(candidates) < n_per_segment:
            raise ValueError(f'{segment}: {len(candidates)} patch vertices, fewer than {n_per_segment} tattoos')
        out[segment] = candidates[farthest_points(skin0[candidates], n_per_segment, 0)]
    return out


def body_layout(npz: dict, n_per_segment: int) -> BodyLayout:
    """The tattoo sites and camera of a body, from frame 0 (the rest pose) of one of its 6-DOF npz files."""
    side = str(npz['side'])
    _, tibia = bone_indices(side)
    sites = tattoo_vertices(npz, n_per_segment)
    return BodyLayout(
        vertices=tuple(int(v) for segment in SEGMENTS for v in sites[segment]),
        segments=tuple(segment for segment in SEGMENTS for _ in sites[segment]),
        T_world_cam=layout_camera(np.asarray(npz['joints'], dtype=float)[0, tibia], side),
    )


def shard_trial(npz: dict, layout: BodyLayout, info: ShardInfo) -> Trial:
    """The Trial of one shard: npz has the skin families applied (registry.apply_skin); the recording
    families of info.artefacts are applied here, from their seeds (the shard seed)."""
    side = str(npz['side'])
    T_cam_world = inv_T(layout.T_world_cam)
    centres = apply_T(T_cam_world, np.asarray(npz['skin_verts'], dtype=float)[:, list(layout.vertices)])
    ids = range(len(layout.vertices))
    true_points = {frame: {k: centres[frame, k] for k in ids} for frame in range(len(centres))}
    B_world_F, B_world_T = true_bone_frames(npz, side)
    B_F, B_T = T_cam_world @ B_world_F, T_cam_world @ B_world_T
    truth = Truth(
        T_FT=inv_T(B_F) @ B_T,
        B_F=B_F,
        B_T=B_T,
        points=true_points,
        knee_deg=np.asarray(npz['knee_deg'], dtype=float),
    )
    calib_poses = calibration_hold_frames() if info.motion == HOLDS_MOTION else None  # make_preset's holds
    calib_frames = list(calib_poses[0]) if calib_poses else [0]  # the reference hold, or the rest frame
    context = MarkerContext(keep_frames=tuple(calib_frames))  # markers in the camera frame: identity camera
    body = info.body
    source = 'STAND-IN mesh (not SKEL)' if body.generator == 'standin' else f'SKEL {body.gender}'
    return Trial(
        name=Path(shard_file_name(info)).stem,
        markers=apply_markers(true_points, info.artefacts, context),
        segment_map={k: (segment, True) for k, segment in enumerate(layout.segments)},
        side=side,
        fps=LAYOUT_FPS,
        source=f'{source} body {body.body_id}, {side} knee, dataset shard',
        notes=[
            SHARD_NOTE,
            STANDIN_NOTE if body.generator == 'standin' else SKEL_NOTE,
            f'6-DOF generator: {SKEL6DOF_LABEL}',
            info.label,
            PRESET_NOTE,
        ],
        calib_frames=calib_frames,
        truth=truth,
        extras={
            'kind': 'dataset_shard',
            'tattoo_vertices': list(layout.vertices),
            'T_world_cam': [float(x) for x in layout.T_world_cam.ravel()],
        },
        calib_poses=calib_poses,
    )


def make_shard(npz: dict, table: pd.DataFrame, layout: BodyLayout, info: ShardInfo) -> Shard:
    """The shard of a body's 6-DOF npz (no skin artefact yet) moved by table, with info.artefacts applied."""
    side = str(npz['side'])
    skin = apply_skin(SkinMotion(npz, table, side, LAYOUT_FPS), info.artefacts, info.body.anthropometrics)
    return shard_from_trial(shard_trial(skin, layout, info), info, table)
