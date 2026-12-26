"""The skin and bone meshes of dataset bodies for the explorer page (python -m knee_viz explorer).

The shards keep only the tattoo points, so the mesh is made again the way generate.body_shards made the shard:
the body from the population seed, its layout from frame 0 of the holds motion, the motion's 6-DOF npz (SKEL:
a new SKEL export, needs torch, skel and the licensed models), the skin families of its mix from the body seed.
The re-made tattoo centres must equal the shard's true points (checked, MESH_TOL_M), so the mesh is the body the
predictions were made on.

Only the leg is kept: the skin vertices whose bone label is the femur or the tibia of the side, the faces among
them, and the femur and tibia bone meshes in their true bone frame at frame 0 (anatomical frames,
data.skel.true_bone_frames). Coordinates: SKEL world (metres, y up); T_world_cam moves the shard's camera-frame
poses into it. The stand-in body has the same arrays (sim/standin.py) but tissue_mm.

File <out>/<body>__<motion>.npz: skin_verts (P, V, 3) float32 with the skin artefacts, skin_faces (F, 3),
tattoo_index (N,) into skin_verts (strict layouts: the vertex of the tattoo's triangle with the largest weight, a
display anchor), femur_verts and tibia_verts (local, float32), femur_faces, tibia_faces,
T_world_cam (4, 4), true_B_F and true_B_T (P, 4, 4) world, frames (P,), tissue_mm (2, P) the thinnest tissue over
femur and tibia (negative: bone outside the skin, sim/skin_cover.py); and a JSON next to it with body_id, motion,
dataset, config_hash, the check's largest difference.
"""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from calibrated_kabsch import parallel
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.data.skel import bone_indices, true_bone_frames
from calibrated_kabsch.sim.artefacts.base import SkinMotion
from calibrated_kabsch.sim.artefacts.registry import apply_skin, make_artefact
from calibrated_kabsch.sim.dataset_config import DatasetConfig
from calibrated_kabsch.sim.fitted_skin import body_skin
from calibrated_kabsch.sim.generate import LAYOUT_DIR, default_workers, layout_elsewhere, moved_body, shard_seed
from calibrated_kabsch.sim.population import measured, population_body
from calibrated_kabsch.sim.shards import body_layout, strict_body_layout
from calibrated_kabsch.sim.skin_cover import tissue_over_bone
from calibrated_kabsch.sim.tattoo_layout import LAYOUT_FPS

MESH_TOL_M = 1e-6  # re-made tattoo centres against the shard's true points

FORMAT_VERSION = 1

logger = logging.getLogger(__name__)


def body_index(body_id: str) -> int:
    """'skel_008' -> 8 (population.population_body names body i '<generator>_<i:03d>')."""
    return int(body_id.rsplit('_', 1)[1])


def leg_mesh(npz: dict, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(vertex ids, faces renumbered) of the skin labelled femur or tibia of the side."""
    fi, ti = bone_indices(side)
    label = np.asarray(npz['skin_label'])
    keep = np.flatnonzero(np.isin(label, (fi, ti)))
    remap = np.full(len(label), -1)
    remap[keep] = np.arange(len(keep))
    faces = np.asarray(npz['skin_faces'])
    faces = remap[faces[np.all(remap[faces] >= 0, axis=1)]]
    return keep, faces


def bone_mesh(npz: dict, label: int, frame0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(vertices in the bone frame frame0 at pose 0, faces renumbered) of one bone label."""
    labels = np.asarray(npz['bone_label'])
    idx = np.flatnonzero(labels == label)
    remap = np.full(len(labels), -1)
    remap[idx] = np.arange(len(idx))
    faces = np.asarray(npz['bone_faces'])
    faces = remap[faces[np.all(labels[faces] == label, axis=1)]]
    return apply_T(inv_T(frame0), np.asarray(npz['bone_verts'], dtype=float)[0, idx]), faces


def motion_shard(folder: Path, rows, body_id: str, motion: str) -> dict:
    rows = rows[(rows['body_id'] == body_id) & (rows['motion'] == motion)]
    if len(rows) != 1:
        raise ValueError(f'{folder}: {len(rows)} shards of {body_id} {motion}, expected 1')
    return dataset.read_shard(folder / dataset.SHARDS_DIR / rows['file'].iloc[0])


def body_views(
    config: DatasetConfig, folder: str | Path, body_id: str, motions: list[str] | None = None
) -> Iterator[tuple[dict, dict]]:
    """(arrays, record) of the file above per motion (default: every motion of the dataset) of one body, for the dataset
    folder made from config. Every motion is made again anyway, so ask for all you need at once."""
    folder = Path(folder)
    manifest = dataset.read_manifest(folder)
    if manifest.config_hash != config.config_hash:
        raise ValueError(
            f'{folder}: config hash {manifest.config_hash[:12]}, the config gives {config.config_hash[:12]}'
        )
    motions = list(config.motions) if motions is None else motions
    shards = {motion: motion_shard(folder, manifest.shards, body_id, motion) for motion in motions}
    index = body_index(body_id)
    body = population_body(config.generator, config.population_seed, index, config.betas_std)
    if body.body_id != body_id:
        raise ValueError(f'body {index} of the population is {body.body_id}, not {body_id}')
    layout = cover = None
    with tempfile.TemporaryDirectory(prefix=f'{body_id}_view_') as tmp:
        moved = moved_body(config, body, tmp)
        if config.layout_from is not None:
            layout = layout_elsewhere(config, body_id)
        elif config.placement is not None:  # chosen from every motion, as generate.body_shards does
            moved = list(moved)
            layout = saved_strict_layout(config, folder, body_id, [m[1] for m in moved])
        for motion, npz, export, table, _ in moved:  # the holds first: they give the layout and the measured body
            if motion == HOLDS_MOTION:
                if body.generator == 'skel':
                    body = measured(body, export)
                if layout is None:
                    layout = body_layout(npz, config.n_tattoos_per_segment)
                cover = body_skin(config.skin_cover, config.fitted_skin, npz, body.seed)
            elif motion in shards:
                if cover is not None:
                    npz = cover.at_rest(npz)
                yield view_arrays(config, manifest, shards[motion], body, index, layout, npz, table, motion, cover)


def saved_strict_layout(config: DatasetConfig, folder: Path, body_id: str, exports: list[dict]):
    """The strict layout chosen again from every motion (shards.strict_body_layout, deterministic), checked against the
    dataset's layout/<body_id>.npz."""
    layout, segments = strict_body_layout(exports, config.placement, config.n_tattoos_per_segment)
    saved = folder / LAYOUT_DIR / f'{body_id}.npz'
    if saved.exists():
        record = np.load(saved)
        for seg, s in segments.items():
            if not np.array_equal(record[f'{seg}_placed'], s.placed):
                raise ValueError(f'{body_id} {seg}: re-chosen tattoos differ from {saved}')
    return layout


def view_arrays(config, manifest, shard: dict, body, index: int, layout, npz: dict, table, motion: str, cover=None):
    """(arrays, record) of one body's motion: skin with its families, check against the shard, leg and bones."""
    body_id = body.body_id
    seed = shard_seed(config.recording_seed, body.seed, motion)
    artefacts = [make_artefact(name, config.params[name], body.seed, seed) for name in config.mix_of(index)]
    skin = apply_skin(SkinMotion(npz, table, config.side, LAYOUT_FPS), artefacts, body.anthropometrics, cover)
    side = config.side
    T_world_cam = layout.T_world_cam
    verts = np.asarray(skin['skin_verts'], dtype=float)
    tattoos = layout.points(verts)
    true_points = np.asarray(shard['true_points'], dtype=float)  # (P, N, 3) camera frame, tattoo order
    remade = apply_T(inv_T(T_world_cam), tattoos.reshape(-1, 3)).reshape(tattoos.shape)
    worst = float(np.nanmax(np.abs(remade - true_points)))
    if not worst <= MESH_TOL_M:
        raise ValueError(f'{body_id} {motion}: re-made tattoo centres differ from the shard by {worst:.3g} m')
    keep, faces = leg_mesh(npz, side)
    B_F, B_T = true_bone_frames(npz, side)
    fi, ti = bone_indices(side)
    femur_verts, femur_faces = bone_mesh(npz, fi, B_F[0])
    tibia_verts, tibia_faces = bone_mesh(npz, ti, B_T[0])
    position = {int(v): i for i, v in enumerate(keep)}
    missing = [v for v in layout.vertices if v not in position]
    if missing:
        raise ValueError(f'{body_id}: tattoo vertices {missing} are not on the leg mesh')
    arrays = {
        'skin_verts': verts[:, keep].astype(np.float32),
        'skin_faces': faces.astype(np.uint32),
        'tattoo_index': np.array([position[int(v)] for v in layout.vertices], dtype=np.uint32),
        'femur_verts': femur_verts.astype(np.float32),
        'femur_faces': femur_faces.astype(np.uint32),
        'tibia_verts': tibia_verts.astype(np.float32),
        'tibia_faces': tibia_faces.astype(np.uint32),
        'T_world_cam': T_world_cam,
        'true_B_F': B_F,
        'true_B_T': B_T,
        'frames': np.arange(len(verts)),
    }
    if config.generator == 'skel':  # the stand-in's skin is simple tubes: its thickness says nothing
        arrays['tissue_mm'] = (1000.0 * tissue_over_bone(skin)).astype(np.float32)
    record = {
        'format_version': FORMAT_VERSION,
        'body_id': body_id,
        'motion': motion,
        'dataset': manifest.name,
        'config_hash': manifest.config_hash,
        'generator': config.generator,
        'side': side,
        'check_max_abs_m': worst,
        'n_skin_vertices': int(len(keep)),
    }
    return arrays, record


@dataclass(frozen=True)
class ViewTask:
    """What a worker needs to write the meshes of one body."""

    config: DatasetConfig
    folder: Path
    body_id: str
    motions: list[str] | None
    out: Path


def write_body_views(task: ViewTask) -> list[Path]:
    """Write <out>/<body>__<motion>.npz and .json for each motion of one body; returns the npz paths."""
    task.out.mkdir(parents=True, exist_ok=True)
    paths = []
    for arrays, record in body_views(task.config, task.folder, task.body_id, task.motions):
        path = task.out / f'{task.body_id}__{record["motion"]}.npz'
        np.savez_compressed(path, **arrays)
        path.with_suffix('.json').write_text(json.dumps(record, indent=1))
        paths.append(path)
    return paths


def write_views(
    config: DatasetConfig,
    folder: str | Path,
    bodies: list[str],
    out: str | Path,
    motions: list[str] | None = None,
    workers: int | None = None,
) -> None:
    """The meshes of these bodies, several bodies at a time (at most 2 for SKEL, see generate.default_workers)."""
    tasks = [ViewTask(config, Path(folder), body, motions, Path(out)) for body in bodies]
    workers = workers or default_workers(config.generator)
    done = map(write_body_views, tasks) if workers == 1 else parallel.map_unordered(write_body_views, tasks, workers)
    for n, paths in enumerate(done, start=1):
        logger.info('%d/%d bodies: %s', n, len(tasks), ', '.join(p.stem for p in paths))
