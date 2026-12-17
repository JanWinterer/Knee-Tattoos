"""Turns a SKEL knee export (flexion and hip only) into an exact 6-DOF knee motion.

SKEL can only bend the knee about its hinge. This module moves the tibia, talus, calcaneus and toes of one
leg by one rigid transform per frame, so that the knee pose from data/skel.true_T_FT equals the commanded
six values of the motion table exactly. Everything else (femur, pelvis, other leg, mesh topology, vertex
ids) stays as SKEL made it.

Frames used here (all 4x4, T_A_B maps points from frame B into frame A, metres):
    T_world_femur           anatomical femur frame, as data/skel.true_bone_frames builds it
    T_world_knee0           the same frame at pose 0 (B0): anatomical axes at the pose-0 knee joint
    T_femur_tibia           anatomical tibia frame in femur coordinates: the knee pose (knee_angles)
    T_world_tibia_bone      SKEL's own tibia bone transform (bone_transforms[:, tibia])
    world_delta             the correction, in world coordinates: new tibia bone = world_delta @ old

For every frame t:
    T_world_tibia_bone_target(t) = T_world_femur(t) @ T_femur_tibia_target(t) @ inv(T_world_knee0)
                                   @ T_world_tibia_bone(0)
    world_delta(t)               = T_world_tibia_bone_target(t) @ inv(T_world_tibia_bone(t))

Why this gives the exact truth: true_bone_frames computes the tibia frame as
T_world_tibia_bone(t) @ inv(T_world_tibia_bone(0)) @ T_world_knee0. With the target bone transform in place
of SKEL's, that product is T_world_femur(t) @ T_femur_tibia_target(t), so T_FT is the commanded pose.

The skin follows the tibia only as much as SKEL's skinning lets it: new = old + w * (world_delta @ old - old)
with w = skin_w_tibia_chain. This is the linear blend of the delta (as in SKEL's linear blend skinning), not
a re-run of SKEL, so SKEL's pose correctives are not updated for the non-flexion values.

Two numerical points (docs/SKEL_6DOF.md):
- SKEL exports are float32, whose rotations are orthonormal only to about 1e-7. Every bone rotation is
  first projected onto the nearest exact rotation in float64, and the output is float64, so the truth is
  exact to about 1e-12 instead of 1e-5 deg.
- SKEL's knee hinge axis is not exactly the Grood-Suntay flexion axis, so world_delta is not the identity
  even for pure flexion on real SKEL: it corrects SKEL's small coupled varus and rotation to zero.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import inv_T, make_T
from calibrated_kabsch.data.skel import SKEL6DOF_LABEL, SKEL_TO_ANAT, bone_indices
from calibrated_kabsch.sim.motion_table import (
    HIP_COLUMNS,
    KNEE_COLUMNS,
    MOTION_COLUMNS,
    motion_table_array,
    skel_pose_param,
    validate_motion_table,
)

GENERATOR_VERSION = 'skel6dof 1.0'
OUTPUT_LABEL = SKEL6DOF_LABEL  # defined in data/skel.py so that trial labels can use it too
# SKEL bones moved by the tibia correction: tibia, talus, calcaneus, toes of each leg.
TIBIA_CHAIN_BONES = {'right': (2, 3, 4, 5), 'left': (7, 8, 9, 10)}
# Arrays whose values the augmentation can change; they are written as float64.
GEOMETRY_KEYS = ('skin_verts', 'bone_verts', 'joints', 'bone_transforms')


def nearest_rotations(matrices: np.ndarray) -> np.ndarray:
    """The exact rotation nearest to each of a stack of almost-rotation matrices.

    Uses the singular value decomposition M = U S V^T: the nearest rotation is U V^T, with the sign of the
    last column of U flipped if that would otherwise be a mirror image.

    Args:
        matrices: (..., 3, 3) matrices that are rotations up to rounding (for example float32 SKEL output).

    Returns:
        (..., 3, 3) float64 rotation matrices (orthonormal, determinant +1).
    """
    matrices = np.asarray(matrices, dtype=float)
    left_vectors, _, right_vectors_transposed = np.linalg.svd(matrices)
    # +1 for a proper rotation, -1 if U V^T would be a reflection
    handedness = np.sign(np.linalg.det(left_vectors @ right_vectors_transposed))
    left_vectors[..., :, 2] *= handedness[..., None]
    return left_vectors @ right_vectors_transposed


def exact_bone_transforms(bone_transforms: np.ndarray) -> np.ndarray:
    """Float64 copy of all bone transforms with each rotation projected onto the nearest exact rotation.

    Args:
        bone_transforms: (P, B, 4, 4) SKEL bone-to-world transforms.

    Returns:
        (P, B, 4, 4) float64 transforms; translations unchanged.
    """
    exact = np.array(bone_transforms, dtype=float)
    exact[..., :3, :3] = nearest_rotations(exact[..., :3, :3])
    return exact


def reference_knee_frame(joints: np.ndarray, side: str) -> np.ndarray:
    """B0: the anatomical frame at the pose-0 knee joint, exactly as data/skel.true_bone_frames builds it.

    Args:
        joints: (P, J, 3) joint centres in SKEL world, metres.
        side: 'right' or 'left'.

    Returns:
        (4, 4) T_world_knee0; its columns are the anatomical X, Y, Z axes in SKEL world.
    """
    _, tibia_index = bone_indices(side)
    knee_joint_pose0 = np.asarray(joints, dtype=float)[0, tibia_index]
    return make_T(SKEL_TO_ANAT.T, knee_joint_pose0)


def femur_frames(bone_transforms: np.ndarray, T_world_knee0: np.ndarray, side: str) -> np.ndarray:
    """Anatomical femur frame per frame, as data/skel.true_bone_frames builds it.

    Args:
        bone_transforms: (P, B, 4, 4) bone-to-world transforms (exact rotations).
        T_world_knee0: (4, 4) B0 from reference_knee_frame.
        side: 'right' or 'left'.

    Returns:
        (P, 4, 4) T_world_femur.
    """
    femur_index, _ = bone_indices(side)
    T_world_femur_bone = bone_transforms[:, femur_index]
    # how the femur bone moved since pose 0, in world coordinates
    femur_motion_world = T_world_femur_bone @ inv_T(T_world_femur_bone[0])
    # carry the pose-0 anatomical frame along with the femur
    return femur_motion_world @ T_world_knee0


def commanded_knee_poses(table: pd.DataFrame, side: str) -> np.ndarray:
    """The commanded tibia-in-femur pose of every frame.

    Args:
        table: validated motion table.
        side: 'right' or 'left'.

    Returns:
        (P, 4, 4) T_femur_tibia from knee_angles.compose of the six knee columns.
    """
    knee_values = table[list(KNEE_COLUMNS)].to_numpy(dtype=float)
    return np.stack([knee_angles.compose(*row, side=side) for row in knee_values])


def tibia_bone_targets(
    T_world_femur: np.ndarray,
    T_femur_tibia: np.ndarray,
    T_world_knee0: np.ndarray,
    T_world_tibia_bone_pose0: np.ndarray,
) -> np.ndarray:
    """SKEL tibia bone transform that gives the commanded knee pose, per frame.

    Args:
        T_world_femur: (P, 4, 4) anatomical femur frames.
        T_femur_tibia: (P, 4, 4) commanded knee poses.
        T_world_knee0: (4, 4) B0.
        T_world_tibia_bone_pose0: (4, 4) SKEL's tibia bone transform at pose 0.

    Returns:
        (P, 4, 4) T_world_tibia_bone_target.
    """
    # The SKEL tibia bone seen from the pose-0 anatomical tibia frame. It is fixed, because both are
    # attached to the tibia.
    T_tibia_anatomical_bone = inv_T(T_world_knee0) @ T_world_tibia_bone_pose0
    # where the anatomical tibia frame must be (femur frame followed by the knee pose), then the bone
    return T_world_femur @ T_femur_tibia @ T_tibia_anatomical_bone


def transform_points(transforms: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply one 4x4 transform per frame to that frame's points.

    Args:
        transforms: (P, 4, 4).
        points: (P, N, 3).

    Returns:
        (P, N, 3): rotation @ point + translation, frame by frame.
    """
    rotations = transforms[:, :3, :3]
    translations = transforms[:, :3, 3]
    # for every frame p and point n: sum over j of rotation[p, i, j] * point[p, n, j]
    rotated = np.einsum('pij,pnj->pni', rotations, points)
    return rotated + translations[:, None, :]


def blend_delta_into_skin(
    world_delta: np.ndarray, skin_verts: np.ndarray, skin_vertex_tibia_weight: np.ndarray
) -> np.ndarray:
    """Move the skin by the tibia correction, weighted by how much each vertex follows the tibia chain.

    Args:
        world_delta: (P, 4, 4) correction of the tibia chain, world coordinates.
        skin_verts: (P, V, 3) skin as SKEL posed it, metres.
        skin_vertex_tibia_weight: (V,) SKEL skin weight summed over tibia, talus, calcaneus and toes.

    Returns:
        (P, V, 3) skin: old + weight * (world_delta @ old - old).
    """
    fully_moved = transform_points(world_delta, skin_verts)
    weight = np.asarray(skin_vertex_tibia_weight, dtype=float)[None, :, None]  # broadcast over frames and xyz
    return skin_verts + weight * (fully_moved - skin_verts)


def check_input_matches_table(npz: dict, table: pd.DataFrame, side: str) -> None:
    """Make sure the export was posed with the table's flexion and hip angles.

    Without this check, a table with a different flexion would be applied on top of SKEL's flexion.
    The comparison is done in float32, the precision of the SKEL export.

    Args:
        npz: loaded export (data/io.load_npz).
        table: validated motion table.
        side: 'right' or 'left'.

    Raises:
        ValueError with a sentence saying what to fix.
    """
    if 'skin_w_tibia_chain' not in npz:
        raise ValueError(
            'The npz has no skin_w_tibia_chain. Export it again with scripts/knee_bend_export.py '
            '--motion (SKEL) or calibrated_kabsch/scripts/make_standin_npz.py --motion (stand-in).'
        )
    n_frames = len(npz['knee_deg'])
    if n_frames != len(table):
        raise ValueError(
            f'The npz has {n_frames} poses but the motion table has {len(table)} rows. Export the '
            'npz with the same motion table.'
        )
    commanded_flexion = table['flexion_deg'].to_numpy(dtype=float).astype(np.float32)
    if not np.array_equal(commanded_flexion, np.asarray(npz['knee_deg']).astype(np.float32)):
        raise ValueError(
            "The npz's knee_deg differs from the table's flexion_deg. Export the npz with the same "
            'motion table, otherwise the flexion would be applied twice.'
        )
    pose_names = [str(name) for name in npz['pose_param_names']]
    for column in HIP_COLUMNS:
        param_name = skel_pose_param(column, side)
        commanded_rad = np.radians(table[column].to_numpy(dtype=float)).astype(np.float32)
        if param_name not in pose_names:
            if commanded_rad.any():
                raise ValueError(
                    f'The table moves {column} but the npz has no pose parameter {param_name}. '
                    'Export the npz again with this motion table.'
                )
            continue
        exported_rad = np.asarray(npz['poses'])[:, pose_names.index(param_name)].astype(np.float32)
        if not np.array_equal(commanded_rad, exported_rad):
            raise ValueError(
                f"The npz's {param_name} differs from the table's {column}. Export the npz with the same motion table."
            )


def tibia_chain_deltas(npz: dict, table: pd.DataFrame, side: str) -> tuple[np.ndarray, np.ndarray]:
    """The exact bone transforms and the per-frame tibia correction.

    Args:
        npz: loaded export.
        table: validated motion table.
        side: 'right' or 'left'.

    Returns:
        (bone_transforms, world_delta): (P, B, 4, 4) float64 bone transforms with exact rotations (before
        the correction) and (P, 4, 4) world_delta.
    """
    _, tibia_index = bone_indices(side)
    bone_transforms = exact_bone_transforms(npz['bone_transforms'])
    T_world_knee0 = reference_knee_frame(npz['joints'], side)
    T_world_femur = femur_frames(bone_transforms, T_world_knee0, side)
    T_femur_tibia_target = commanded_knee_poses(table, side)
    T_world_tibia_bone = bone_transforms[:, tibia_index]
    T_world_tibia_bone_target = tibia_bone_targets(
        T_world_femur, T_femur_tibia_target, T_world_knee0, T_world_tibia_bone[0]
    )
    # the world-space move that takes SKEL's tibia bone to the target, frame by frame
    world_delta = T_world_tibia_bone_target @ inv_T(T_world_tibia_bone)
    return bone_transforms, world_delta


def augment_to_6dof(npz: dict, table: pd.DataFrame, side: str) -> dict:
    """Apply the commanded six knee values to a SKEL (or stand-in) export.

    Args:
        npz: loaded export posed with the table's flexion and hip angles, with skin_w_tibia_chain.
        table: motion table (validated here).
        side: 'right' or 'left'.

    Returns:
        A new dict with the same keys as npz plus: skin_verts_no_sta (= skin_verts here; sim/sta_field.py adds
        the skin artefact to skin_verts), dof_true (P, 6) and dof_columns, motion_table and motion_columns,
        tibia_world_delta (P, 4, 4), generator_version and label. Geometry arrays are float64; knee_deg is
        the commanded flexion.
    """
    table = validate_motion_table(table)
    check_input_matches_table(npz, table, side)
    bone_transforms, world_delta = tibia_chain_deltas(npz, table, side)
    chain_bones = list(TIBIA_CHAIN_BONES[side])

    # bones of the tibia chain: left-multiply by the world-space correction
    bone_transforms[:, chain_bones] = world_delta[:, None] @ bone_transforms[:, chain_bones]

    # joint centres of the tibia chain (knee, ankle, subtalar, toe joints) move with it
    joints = np.array(npz['joints'], dtype=float)
    joints[:, chain_bones] = transform_points(world_delta, joints[:, chain_bones])

    # bone mesh vertices of the tibia chain move rigidly with it
    bone_verts = np.array(npz['bone_verts'], dtype=float)
    in_chain = np.isin(np.asarray(npz['bone_label']), chain_bones)
    bone_verts[:, in_chain] = transform_points(world_delta, bone_verts[:, in_chain])

    skin_verts = blend_delta_into_skin(
        world_delta, np.asarray(npz['skin_verts'], dtype=float), npz['skin_w_tibia_chain']
    )

    out = dict(npz)
    out.update(
        bone_transforms=bone_transforms,
        joints=joints,
        bone_verts=bone_verts,
        skin_verts=skin_verts,
        skin_verts_no_sta=skin_verts.copy(),
        knee_deg=table['flexion_deg'].to_numpy(dtype=float),
        dof_true=table[list(KNEE_COLUMNS)].to_numpy(dtype=float),
        dof_columns=np.array(KNEE_COLUMNS),
        motion_table=motion_table_array(table),
        motion_columns=np.array(MOTION_COLUMNS),
        tibia_world_delta=world_delta,
        generator_version=GENERATOR_VERSION,
        label=OUTPUT_LABEL,
    )
    return out


def save_npz(data: dict, path: str | Path, compressed: bool = True) -> Path:
    """Write a 6-DOF npz. Plain Python values (strings, numbers) are stored as 0-d arrays, as SKEL does.

    Args:
        data: key -> array, string or number.
        path: output file; its folder is created if needed.
        compressed: zip-compress the file (False is faster to write and read, e.g. for a temporary file).

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    (np.savez_compressed if compressed else np.savez)(path, **{key: np.asarray(value) for key, value in data.items()})
    return path
