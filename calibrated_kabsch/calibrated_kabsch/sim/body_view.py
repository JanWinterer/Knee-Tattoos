"""The skin and bone meshes of one dataset body for the learning viewer (M8c step 7).

The shards keep only the tattoo points, so the mesh is made again the way generate.body_shards made the shard:
the body from the population seed, its layout from frame 0 of the holds motion, the motion's 6-DOF npz (SKEL:
a new SKEL export, needs torch, skel and the licensed models), the skin families of its mix from the body seed.
The re-made tattoo centres must equal the shard's true points (checked, MESH_TOL_M), so the mesh is the body the
predictions were made on.

Only the leg is kept: the skin vertices whose bone label is the femur or the tibia of the side, the faces among
them, and the femur and tibia bone meshes in their true bone frame at frame 0 (anatomical frames,
data.skel.true_bone_frames). Coordinates: SKEL world (metres, y up); T_world_cam moves the shard's camera-frame
poses into it. The stand-in body has the same arrays (sim/standin.py).

File <out>/<body>__<motion>.npz: skin_verts (P, V, 3) float32 with the skin artefacts, skin_faces (F, 3),
tattoo_index (N,) into skin_verts (strict layouts: the vertex of the tattoo's triangle with the largest weight, a
display anchor), femur_verts and tibia_verts (local, float32), femur_faces, tibia_faces,
T_world_cam (4, 4), true_B_F and true_B_T (P, 4, 4) world, frames (P,); and a JSON next to it with body_id, motion,
dataset, config_hash, the check's largest difference.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.data.skel import bone_indices, true_bone_frames
from calibrated_kabsch.sim.artefacts.base import SkinMotion
from calibrated_kabsch.sim.artefacts.registry import apply_skin, make_artefact
from calibrated_kabsch.sim.dataset_config import DatasetConfig
from calibrated_kabsch.sim.generate import LAYOUT_DIR, motion_table, moved_body, shard_seed
from calibrated_kabsch.sim.population import measured, population_body
from calibrated_kabsch.sim.shards import body_layout, body_npz, strict_body_layout
from calibrated_kabsch.sim.tattoo_layout import LAYOUT_FPS

MESH_TOL_M = 1e-6  # re-made tattoo centres against the shard's true points

FORMAT_VERSION = 1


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


def body_view(config: DatasetConfig, folder: str | Path, body_id: str, motion: str) -> tuple[dict, dict]:
    """(arrays, record) of the file above, for body_id's motion shard in the dataset folder made from config."""
    folder = Path(folder)
    manifest = dataset.read_manifest(folder)
    if manifest.config_hash != config.config_hash:
        raise ValueError(
            f'{folder}: config hash {manifest.config_hash[:12]}, the config gives {config.config_hash[:12]}'
        )
    rows = manifest.shards[(manifest.shards['body_id'] == body_id) & (manifest.shards['motion'] == motion)]
    if len(rows) != 1:
        raise ValueError(f'{folder}: {len(rows)} shards of {body_id} {motion}, expected 1')
    shard = dataset.read_shard(folder / dataset.SHARDS_DIR / rows['file'].iloc[0])
    index = body_index(body_id)
    body = population_body(config.generator, config.population_seed, index, config.betas_std)
    if body.body_id != body_id:
        raise ValueError(f'body {index} of the population is {body.body_id}, not {body_id}')
    with tempfile.TemporaryDirectory(prefix=f'{body_id}_view_') as tmp:
        if config.placement is not None:  # strict layout: chosen from every motion, as generate.body_shards does
            return strict_view(config, folder, manifest, shard, body, body_id, motion, tmp)
        table, _ = motion_table(config, HOLDS_MOTION)
        npz, export, _ = body_npz(body, table, config.side, tmp)
        if body.generator == 'skel':
            body = measured(body, export)
        layout = body_layout(npz, config.n_tattoos_per_segment)
        if motion != HOLDS_MOTION:
            table, _ = motion_table(config, motion)
            npz, _, table = body_npz(body, table, config.side, tmp)
    return view_arrays(config, manifest, shard, body, index, layout, npz, table, motion)


def strict_view(config, folder: Path, manifest, shard: dict, body, body_id: str, motion: str, tmp: str):
    """body_view for a strict-placement dataset (M13b): every motion exported, the layout re-chosen from them
    (shards.strict_body_layout, deterministic) and checked against the saved layout/<body_id>.npz."""
    moved = list(moved_body(config, body, tmp))
    if body.generator == 'skel':
        body = measured(body, moved[0][2])
    layout, segments = strict_body_layout([m[1] for m in moved], config.placement, config.n_tattoos_per_segment)
    saved = folder / LAYOUT_DIR / f'{body_id}.npz'
    if saved.exists():
        record = np.load(saved)
        for seg, s in segments.items():
            if not np.array_equal(record[f'{seg}_placed'], s.placed):
                raise ValueError(f'{body_id} {seg}: re-chosen tattoos differ from {saved}')
    _, npz, _, table, _ = next(m for m in moved if m[0] == motion)
    return view_arrays(config, manifest, shard, body, body_index(body_id), layout, npz, table, motion)


def view_arrays(config, manifest, shard: dict, body, index: int, layout, npz: dict, table, motion: str):
    """(arrays, record) of one body's motion: skin with its families, check against the shard, leg and bones."""
    body_id = body.body_id
    seed = shard_seed(config.recording_seed, body.seed, motion)
    artefacts = [make_artefact(name, config.params[name], body.seed, seed) for name in config.mix_of(index)]
    skin = apply_skin(SkinMotion(npz, table, config.side, LAYOUT_FPS), artefacts, body.anthropometrics)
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


def write_body_view(config: DatasetConfig, folder: str | Path, body_id: str, motion: str, out: str | Path) -> Path:
    """Write <out>/<body>__<motion>.npz and .json; returns the npz path."""
    arrays, record = body_view(config, folder, body_id, motion)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{body_id}__{motion}.npz'
    np.savez_compressed(path, **arrays)
    path.with_suffix('.json').write_text(json.dumps(record, indent=1))
    return path
