"""A stand-in for a SKEL knee-bend export, so the render chain can run without the licensed SKEL models.

The npz has the same keys, shapes and conventions as scripts/knee_bend_export.py: SKEL world, 46 poses,
knee 0 to 90 degrees. The geometry is simple tubes and cylinders. Skin near the knee is blended between
femur and tibia, so it deforms roughly like SKEL's. Its gender field is 'standin'.

Additions for the 6-DOF generator (sim/skel6dof.py):
- skin_w_tibia_chain and skin_w_femur: the blend weights the skin was made with, like the SKEL skin
  weights that knee_bend_export.py saves. They add up to 1 for every vertex.
- motion: a motion table (sim/motion_table.py). Like SKEL, the stand-in applies only flexion and the three
  hip angles; the other five knee values are left to skel6dof. The hip turns the whole leg about the hip
  centre: flexion moves the knee forward, adduction moves it towards the midline, internal rotation turns
  the front of the thigh towards the midline (an approximation of SKEL's hip; the knee truth does not
  depend on it).
- rigid_beyond_m: the tibia weight is an exponential that is never exactly 0 or 1. With this option,
  skin further than rigid_beyond_m from the knee (pose-0 height) gets weight exactly 0 or 1, so it is
  rigid with its bone, as many SKEL vertices are. Off by default.
- dtype: float32 like SKEL by default; tests use float64 to check exactness to 1e-9.
- shape: StandinShape (femur and tibia length, thigh and calf radii) for a body population
  (sim/population.py). The default shape gives the same arrays as before shapes existed, bit for bit.
  standin_arrays makes the arrays in memory; make_standin_npz writes them.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.motion_table import HIP_COLUMNS, MOTION_COLUMNS, motion_table_array, validate_motion_table

logger = logging.getLogger(__name__)

N_POSES, MAX_DEG = 46, 90.0
FEMUR_LEN, TIBIA_LEN = 0.42, 0.40
HIP_HEIGHT = 0.90
KNEE_CAP_RADIUS = 0.060  # knee-cap ball of the default shape; it scales with the thigh radius at the knee
JOINT_NAMES = [
    'pelvis',
    'femur_r',
    'tibia_r',
    'talus_r',
    'calcn_r',
    'toes_r',
    'femur_l',
    'tibia_l',
    'talus_l',
    'calcn_l',
    'toes_l',
    'lumbar_body',
    'thorax',
    'head',
    'scapula_r',
    'humerus_r',
    'ulna_r',
    'radius_r',
    'hand_r',
    'scapula_l',
    'humerus_l',
    'ulna_l',
    'radius_l',
    'hand_l',
]


def tube(y0: float, y1: float, r0: float, r1: float, n_around: int = 48, n_along: int = 36):
    """Open tube around the y axis from height y0 (radius r0) to y1 (radius r1). Returns verts (N,3), faces (F,3)."""
    a = np.linspace(0, 2 * np.pi, n_around, endpoint=False)
    t = np.linspace(0, 1, n_along)
    y = y0 + (y1 - y0) * t
    r = r0 + (r1 - r0) * t
    V = np.stack([np.outer(r, np.cos(a)), np.repeat(y[:, None], n_around, 1), np.outer(r, np.sin(a))], -1).reshape(
        -1, 3
    )
    F = []
    for i in range(n_along - 1):
        for j in range(n_around):
            p, q = i * n_around + j, i * n_around + (j + 1) % n_around
            F += [[p, q, p + n_around], [q, q + n_around, p + n_around]]
    return V, outward(V, np.array(F), np.zeros(3), axis=True)


def ball(c, r, n=16):
    """UV sphere. Returns verts, faces."""
    th = np.linspace(0, np.pi, n)[1:-1]
    ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    V = (
        [[0, r, 0]]
        + [[r * np.sin(t) * np.cos(p), r * np.cos(t), r * np.sin(t) * np.sin(p)] for t in th for p in ph]
        + [[0, -r, 0]]
    )
    V = np.array(V) + c
    m, F = len(ph), []
    for j in range(m):
        F.append([0, 1 + (j + 1) % m, 1 + j])
    for i in range(len(th) - 1):
        for j in range(m):
            p, q = 1 + i * m + j, 1 + i * m + (j + 1) % m
            F += [[p, q, p + m], [q, q + m, p + m]]
    last = len(V) - 1
    for j in range(m):
        F.append([last, 1 + (len(th) - 1) * m + j, 1 + (len(th) - 1) * m + (j + 1) % m])
    return V, outward(V, np.array(F), np.asarray(c, dtype=float), axis=False)


def outward(V: np.ndarray, F: np.ndarray, centre: np.ndarray, axis: bool) -> np.ndarray:
    """Flip faces so their normals point away from a centre point (ball) or the vertical axis through it (tube)."""
    c = V[F].mean(axis=1)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    away = c - centre
    if axis:
        away[:, 1] = 0.0
    flip = np.sum(n * away, axis=1) < 0
    F = F.copy()
    F[flip] = F[flip][:, ::-1]
    return F


def merge(parts):
    V, F, off = [], [], 0
    for v, f in parts:
        V.append(v)
        F.append(f + off)
        off += len(v)
    return np.vstack(V), np.vstack(F)


def hip_rotations(hip_angles_deg: np.ndarray, side: str) -> np.ndarray:
    """Rotation of the whole leg about the hip centre, in SKEL world, for each frame.

    Order: flexion about the left-right axis, then adduction about the forward axis, then rotation about
    the vertical axis (each about the already turned axes). SKEL world has x to the subject's left, y up
    and z forward:
        flexion   = rotation about x by -angle   (the knee moves forward, +z)
        adduction = rotation about z by +angle on the right leg, -angle on the left (knee towards midline)
        internal  = rotation about y by +angle on the right leg, -angle on the left (front turns medially)

    Args:
        hip_angles_deg: (P, 3) hip flexion, adduction and internal rotation in degrees.
        side: 'right' or 'left'.

    Returns:
        (P, 3, 3) rotation matrices; exactly the identity where all three angles are 0.
    """
    mirror = 1.0 if side == 'right' else -1.0  # the left leg is the mirror image in x
    hip_angles_rad = np.radians(np.asarray(hip_angles_deg, dtype=float))
    # intrinsic x, then z, then y: matrix = Rx(-flexion) @ Rz(mirror * adduction) @ Ry(mirror * rotation)
    euler_angles = np.column_stack(
        [-hip_angles_rad[:, 0], mirror * hip_angles_rad[:, 1], mirror * hip_angles_rad[:, 2]]
    )
    return Rotation.from_euler('XZY', euler_angles).as_matrix()


def carry_about(points: np.ndarray, pivot: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Rotate points about a pivot point.

    Args:
        points: (N, 3) points in metres.
        pivot: (3,) the point that stays still.
        rotation: (3, 3) rotation matrix.

    Returns:
        (N, 3) rotated points: rotation @ (point - pivot) + pivot, written for row vectors.
    """
    return (points - pivot) @ rotation.T + pivot


@dataclass(frozen=True)
class StandinShape:
    """Shape of the stand-in leg, metres. The defaults are the stand-in of every test and of the regression.

    The ankle stays at its default height above the floor (y = 0), so a longer femur or tibia raises the hip.
    The knee cap scales with the thigh radius at the knee.
    """

    femur_length_m: float = FEMUR_LEN  # hip centre to knee centre
    tibia_length_m: float = TIBIA_LEN  # knee centre to ankle centre
    thigh_radius_knee_m: float = 0.068  # skin tube radius at the knee end of the thigh
    thigh_radius_hip_m: float = 0.085
    calf_radius_ankle_m: float = 0.040
    calf_radius_knee_m: float = 0.057


def standin_arrays(
    side: str = 'right',
    motion: pd.DataFrame | None = None,
    rigid_beyond_m: float | None = None,
    dtype: type = np.float32,
    shape: StandinShape | None = None,
) -> dict[str, np.ndarray]:
    """The arrays of the stand-in npz, in memory (make_standin_npz writes them).

    Args:
        side: 'right' or 'left'.
        motion: optional motion table; flexion and hip angles are applied, one pose per row. Without it the
            knee bends from 0 to 90 deg in 46 poses.
        rigid_beyond_m: optional distance from the knee (pose-0 height, metres) beyond which the skin
            weights are exactly 0 or 1 (module docstring).
        dtype: float type of the arrays.
        shape: leg shape; None gives StandinShape(), the same arrays as before shapes existed, bit for bit.

    Returns:
        key -> array, with the keys and order of scripts/knee_bend_export.py plus the module docstring's.
    """
    shape = shape or StandinShape()
    sx = -1.0 if side == 'right' else 1.0  # x points to the subject's left, so the right leg is at -x
    fi, ti = (1, 2) if side == 'right' else (6, 7)
    # the ankle keeps its height: longer bones raise the hip (exactly HIP_HEIGHT for the default shape)
    hip_height = HIP_HEIGHT + (shape.femur_length_m - FEMUR_LEN) + (shape.tibia_length_m - TIBIA_LEN)
    hip = np.array([sx * 0.09, hip_height, 0.0])
    knee = hip - [0, shape.femur_length_m, 0]
    ankle = knee - [0, shape.tibia_length_m, 0]
    if motion is None:
        knee_deg = np.linspace(0, MAX_DEG, N_POSES)
        hip_angles_deg = np.zeros((N_POSES, 3))
    else:
        motion = validate_motion_table(motion)
        knee_deg = motion['flexion_deg'].to_numpy(dtype=float)
        hip_angles_deg = motion[list(HIP_COLUMNS)].to_numpy(dtype=float)
    n_poses = len(knee_deg)
    R = Rotation.from_euler('x', np.radians(knee_deg)[:, None]).as_matrix()  # +x rotation swings the ankle posterior
    hip_rotation = hip_rotations(hip_angles_deg, side)  # (P,3,3), identity without a motion

    # skin: thigh and shank tubes plus a knee cap, in the rest pose (centred on the leg axis)
    thigh_V, thigh_F = tube(knee[1] - 0.01, hip[1] - 0.03, shape.thigh_radius_knee_m, shape.thigh_radius_hip_m)
    shank_V, shank_F = tube(ankle[1] + 0.06, knee[1] - 0.01, shape.calf_radius_ankle_m, shape.calf_radius_knee_m)
    cap_radius = KNEE_CAP_RADIUS * (shape.thigh_radius_knee_m / StandinShape.thigh_radius_knee_m)
    cap_V, cap_F = ball(np.zeros(3) + [0, knee[1], 0], cap_radius)
    skin0, skin_F = merge([(thigh_V, thigh_F), (shank_V, shank_F), (cap_V, cap_F)])
    skin0[:, 0] += hip[0]
    height = skin0[:, 1] - knee[1]
    label = np.where(height >= 0, fi, ti).astype(np.int32)
    w_T = np.where(height >= 0, 0.5 * np.exp(-height / 0.035), 1 - 0.5 * np.exp(height / 0.035))  # tibia weight
    if rigid_beyond_m is not None:
        w_T[height >= rigid_beyond_m] = 0.0  # far up the thigh: moves with the femur only
        w_T[height <= -rigid_beyond_m] = 1.0  # far down the shank: moves with the tibia only

    # bones: femur shaft + condyles, tibia shaft + plateau, both rigid
    f_parts = [
        tube(knee[1] + 0.03, hip[1] - 0.02, 0.016, 0.014, 16, 8),
        ball([-0.022, knee[1] + 0.012, 0], 0.022, 10),
        ball([0.022, knee[1] + 0.012, 0], 0.022, 10),
        ball([0, hip[1], 0], 0.024, 10),
    ]
    t_parts = [
        tube(ankle[1] + 0.02, knee[1] - 0.03, 0.012, 0.016, 16, 8),
        tube(knee[1] - 0.03, knee[1] - 0.012, 0.036, 0.036, 24, 2),
    ]
    fV, fF = merge(f_parts)
    tV, tF = merge(t_parts)
    bone0, bone_F = merge([(fV, fF), (tV, tF)])
    bone0[:, 0] += hip[0]
    bone_label = np.r_[np.full(len(fV), fi), np.full(len(tV), ti)].astype(np.int32)

    skin = np.zeros((n_poses, len(skin0), 3))
    bones = np.zeros((n_poses, len(bone0), 3))
    bone_T = np.tile(np.eye(4), (n_poses, 24, 1, 1))
    joints = np.zeros((n_poses, 24, 3))
    is_tibia_bone = (bone_label == ti)[:, None]
    for p in range(n_poses):
        # Knee flexion first, in the leg's rest position; then the hip turns the whole leg about the hip centre.
        fem = carry_about(skin0, hip, hip_rotation[p])  # every vertex carried by the femur
        tib = carry_about(carry_about(skin0, knee, R[p]), hip, hip_rotation[p])  # every vertex carried by the tibia
        skin[p] = (1 - w_T)[:, None] * fem + w_T[:, None] * tib  # blend near the knee
        bones_femur_carried = carry_about(bone0, hip, hip_rotation[p])
        bones_tibia_carried = carry_about(carry_about(bone0, knee, R[p]), hip, hip_rotation[p])
        bones[p] = np.where(is_tibia_bone, bones_tibia_carried, bones_femur_carried)
        knee_now = carry_about(knee[None], hip, hip_rotation[p])[0]  # the knee centre moves with the femur
        bone_T[p, fi, :3, :3] = hip_rotation[p]
        bone_T[p, fi, :3, 3] = hip
        bone_T[p, ti, :3, :3] = hip_rotation[p] @ R[p]  # tibia orientation = hip, then knee
        bone_T[p, ti, :3, 3] = knee_now
        joints[p, fi], joints[p, ti] = hip, knee_now
        joints[p, ti + 1] = carry_about(carry_about(ankle[None], knee, R[p]), hip, hip_rotation[p])[0]

    names = [f'p{i}' for i in range(46)]
    names[0] = f'knee_angle_{side[0]}'  # same column name as SKEL
    # same hip column names as SKEL (columns 1-3 here, a different place than in SKEL, which is fine
    # because every reader looks the columns up by name)
    names[1:4] = [f'hip_flexion_{side[0]}', f'hip_adduction_{side[0]}', f'hip_rotation_{side[0]}']
    poses = np.zeros((n_poses, 46), dtype)
    poses[:, 0] = np.radians(knee_deg)
    poses[:, 1:4] = np.radians(hip_angles_deg)
    extra = {}
    if motion is not None:
        extra = {'motion_table': motion_table_array(motion).astype(dtype), 'motion_columns': np.array(MOTION_COLUMNS)}
    return dict(
        knee_deg=knee_deg.astype(dtype),
        poses=poses,
        pose_param_names=np.array(names),
        gender=np.array('standin'),
        side=np.array(side),
        betas=np.zeros(10, dtype),
        trans=np.zeros((n_poses, 3), dtype),
        skin_verts=skin.astype(dtype),
        skin_faces=skin_F.astype(np.int32),
        skin_vert_ids=np.arange(len(skin0), dtype=np.int32),
        skin_label=label,
        bone_verts=bones.astype(dtype),
        bone_faces=bone_F.astype(np.int32),
        bone_vert_ids=np.arange(len(bone0), dtype=np.int32),
        bone_label=bone_label,
        joints=joints.astype(dtype),
        joint_names=np.array(JOINT_NAMES),
        bone_transforms=bone_T.astype(dtype),
        units=np.array('metres; angles in poses = radians, knee_deg = degrees'),
        coordinate_system=np.array('SKEL world: y up, x = subject left (right leg is -x), z = forward'),
        skin_w_tibia_chain=w_T.astype(dtype),
        skin_w_femur=(1.0 - w_T).astype(dtype),
        **extra,
    )


def make_standin_npz(
    side: str = 'right',
    out: str | Path | None = None,
    motion: pd.DataFrame | None = None,
    rigid_beyond_m: float | None = None,
    dtype: type = np.float32,
    compressed: bool = True,
    shape: StandinShape | None = None,
) -> Path:
    """Write the stand-in npz (standin_arrays) and return its path.

    Args:
        side, motion, rigid_beyond_m, dtype, shape: see standin_arrays.
        out: output file. Defaults to output/standin/knee_bend_anim_standin_<side>.npz, but must be given
            when a motion or a shape is given, so the default stand-in file is not overwritten.
        compressed: zip-compress the file (False is faster to write and read, e.g. for a temporary file).

    Returns:
        The path written.
    """
    if motion is not None and out is None:
        raise ValueError('Give out= when you pass a motion table, so the default stand-in file is not overwritten.')
    if shape is not None and out is None:
        raise ValueError('Give out= when you pass a shape, so the default stand-in file is not overwritten.')
    arrays = standin_arrays(side, motion, rigid_beyond_m, dtype, shape)
    out = Path(out or REPO / f'output/standin/knee_bend_anim_standin_{side}.npz')
    out.parent.mkdir(parents=True, exist_ok=True)
    (np.savez_compressed if compressed else np.savez)(out, **arrays)
    n_poses, n_skin, _ = arrays['skin_verts'].shape
    logger.info(
        'Wrote %s: %d skin verts, %d bone verts, %d poses (STAND-IN, not SKEL)',
        out,
        n_skin,
        arrays['bone_verts'].shape[1],
        n_poses,
    )
    return out
