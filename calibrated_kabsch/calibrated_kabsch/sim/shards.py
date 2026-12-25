"""One dataset shard: a body performing a motion with an artefact mix.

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

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.data import io
from calibrated_kabsch.data.dataset import Body, Shard, ShardInfo, shard_file_name, shard_from_trial
from calibrated_kabsch.data.skel import (
    SKEL6DOF_LABEL,
    bone_indices,
    drift_note,
    farthest_points,
    source_label,
    true_bone_frames,
)
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.anthropometrics import patch_masks
from calibrated_kabsch.sim.artefacts.base import MarkerContext, SkinMotion
from calibrated_kabsch.sim.artefacts.registry import apply_markers, apply_skin
from calibrated_kabsch.sim.motion_presets import PRESET_NOTE, preset_hold_frames
from calibrated_kabsch.sim.motion_table import read_motion_csv, write_motion_csv
from calibrated_kabsch.sim.skel6dof import augment_to_6dof
from calibrated_kabsch.sim.skin_cover import BodyCover, SkinCoverError
from calibrated_kabsch.sim.sta_field import SEGMENTS
from calibrated_kabsch.sim.standin import StandinShape, standin_arrays
from calibrated_kabsch.sim.strict_layout import SegmentLayout, interpolate, strict_cameras, strict_segments
from calibrated_kabsch.sim.tattoo_layout import LAYOUT_FPS, camera_points, camera_truth, layout_camera

EXPORT_SCRIPT = REPO / 'scripts' / 'knee_bend_export.py'
SHARD_NOTE = 'dataset shard: true tattoo centres plus the recording families (no rendering, no tracker)'


@dataclass(frozen=True)
class BodyLayout:
    """Tattoo sites and camera of one body, the same in all its shards.

    vertices: skin vertex of each tattoo; the tattoo id is its position in this tuple, femur tattoos first.
        In a surface layout, the vertex of the tattoo's triangle with the largest weight (a display anchor only).
    segments: FEMUR or TIBIA per tattoo. T_world_cam: the layout camera in the mesh world (SKEL axes); in a
        two-camera layout the femur camera, the frame of the markers and the truth.
    triangles, weights: surface layout only (sim/strict_layout.py): (K, 3) skin vertex ids and barycentric
        weights of each tattoo. None: each tattoo is its vertex.
    T_world_cams: two-camera layout only: segment -> its camera (T_world_cam is the FEMUR one).
    """

    vertices: tuple[int, ...]
    segments: tuple[str, ...]
    T_world_cam: np.ndarray
    triangles: np.ndarray | None = None
    weights: np.ndarray | None = None
    T_world_cams: dict[str, np.ndarray] | None = None

    def points(self, verts: np.ndarray) -> np.ndarray:
        """(P, K, 3) tattoo centres from (P, V, 3) skin vertices."""
        if self.triangles is None:
            return verts[:, list(self.vertices)]
        return interpolate(verts, self.triangles, self.weights)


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
        candidates = np.flatnonzero(masks[segment])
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


def layout_of_shard(shard: Shard) -> BodyLayout:
    """The layout a shard was made with (shard_trial's extras)."""
    extras = json.loads(str(shard['trial']))['extras']

    def camera(values) -> np.ndarray:
        return np.asarray(values, dtype=float).reshape(4, 4)

    surface = 'tattoo_triangles' in extras
    return BodyLayout(
        vertices=tuple(extras['tattoo_vertices']),
        segments=tuple(str(s) for s in shard['marker_segment']),
        T_world_cam=camera(extras['T_world_cam']),
        triangles=np.asarray(extras['tattoo_triangles'], dtype=int) if surface else None,
        weights=np.asarray(extras['tattoo_weights'], dtype=float) if surface else None,
        T_world_cams={s: camera(T) for s, T in extras['T_world_cams'].items()} if 'T_world_cams' in extras else None,
    )


def strict_body_layout(npzs: list[dict], placement, n_per_segment: int) -> tuple[BodyLayout, dict[str, SegmentLayout]]:
    """The strict layout of a body (sim/strict_layout.py) from all its motions' 6-DOF npz files, the holds first
    (its frame 0 is the rest pose), and the per-segment report. StrictLayoutError if a segment fails the stop rule."""
    segments = strict_segments(npzs, placement, n_per_segment)
    triangles = np.concatenate([segments[s].triangles for s in SEGMENTS])
    weights = np.concatenate([segments[s].weights for s in SEGMENTS])
    cams = strict_cameras(npzs[0], placement)
    layout = BodyLayout(
        vertices=tuple(int(t[np.argmax(w)]) for t, w in zip(triangles, weights, strict=True)),
        segments=tuple(s for s in SEGMENTS for _ in segments[s].placed),
        T_world_cam=cams['FEMUR'],
        triangles=triangles,
        weights=weights,
        T_world_cams=cams,
    )
    return layout, segments


def shard_trial(npz: dict, layout: BodyLayout, info: ShardInfo, calib_poses: list[list[int]] | None = None) -> Trial:
    """The Trial of one shard: npz has the skin families applied (registry.apply_skin); the recording
    families of info.artefacts are applied here, from their seeds (the shard seed). calib_poses: the frames
    of each hold; None takes the preset's (motion_presets.preset_hold_frames, None for a motion without holds)."""
    side = str(npz['side'])
    centres = layout.points(np.asarray(npz['skin_verts'], dtype=float))  # (P, K, 3) world
    true_points = camera_points(layout.T_world_cam, centres, list(range(len(layout.vertices))))
    truth = camera_truth(layout.T_world_cam, *true_bone_frames(npz, side), true_points, npz['knee_deg'])
    calib_poses = calib_poses if calib_poses is not None else preset_hold_frames(info.motion)
    calib_frames = list(calib_poses[0]) if calib_poses else [0]  # the reference hold, or the rest frame
    context = MarkerContext(keep_frames=tuple(calib_frames))  # markers in the camera frame: identity camera
    extras = {
        'kind': 'dataset_shard',
        'tattoo_vertices': list(layout.vertices),
        'T_world_cam': [float(x) for x in layout.T_world_cam.ravel()],
    }
    if layout.T_world_cams is not None:  # two cameras: each tattoo's depth noise along its own camera's rays
        in_ref = {s: inv_T(layout.T_world_cam) @ T for s, T in layout.T_world_cams.items()}
        context = MarkerContext(
            keep_frames=context.keep_frames, T_markers_cam_of={k: in_ref[s] for k, s in enumerate(layout.segments)}
        )
        extras |= {
            'T_world_cams': {s: [float(x) for x in T.ravel()] for s, T in layout.T_world_cams.items()},
        }
    if layout.triangles is not None:
        extras |= {
            'tattoo_triangles': layout.triangles.astype(int).tolist(),
            'tattoo_weights': layout.weights.tolist(),
        }
    body = info.body
    return Trial(
        name=Path(shard_file_name(info)).stem,
        markers=apply_markers(true_points, info.artefacts, context),
        segment_map={k: (segment, True) for k, segment in enumerate(layout.segments)},
        side=side,
        fps=LAYOUT_FPS,
        source=f'{source_label(body.gender)} body {body.body_id}, {side} knee, dataset shard',
        notes=[
            SHARD_NOTE,
            drift_note(body.gender),
            f'6-DOF generator: {SKEL6DOF_LABEL}',
            info.label,
            PRESET_NOTE,
        ],
        calib_frames=calib_frames,
        truth=truth,
        extras=extras,
        calib_poses=calib_poses,
    )


def layout_sites(layout: BodyLayout) -> dict[str, np.ndarray]:
    """segment -> the skin vertices of its tattoos (surface layout: every vertex of their triangles)."""
    if layout.triangles is not None:
        return {s: np.unique(layout.triangles[[g == s for g in layout.segments]]) for s in SEGMENTS}
    return {s: np.array([v for v, g in zip(layout.vertices, layout.segments, strict=True) if g == s]) for s in SEGMENTS}


def make_shard(
    npz: dict,
    table: pd.DataFrame,
    layout: BodyLayout,
    info: ShardInfo,
    calib_poses: list[list[int]] | None = None,
    cover: BodyCover | None = None,
) -> Shard:
    """The shard of a body's 6-DOF npz (no skin artefact yet) moved by table, with info.artefacts applied.
    calib_poses: see shard_trial. cover: see registry.apply_skin."""
    side = str(npz['side'])
    motion = SkinMotion(npz, table, side, LAYOUT_FPS, layout_sites(layout))
    try:
        skin = apply_skin(motion, info.artefacts, info.body.anthropometrics, cover)
    except SkinCoverError as error:
        raise SkinCoverError(f'{info.body.body_id} {info.motion}: {error}') from error
    return shard_from_trial(shard_trial(skin, layout, info, calib_poses), info, table)
