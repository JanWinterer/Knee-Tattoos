"""A stand-in for a SKEL knee-bend export, so the render chain can run without the licensed SKEL models.

The npz has the same keys, shapes and conventions as scripts/knee_bend_export.py: SKEL world, 46 poses,
knee 0 to 90 degrees. The geometry is simple tubes and cylinders. Skin near the knee is blended between
femur and tibia, so it deforms roughly like SKEL's. Its gender field is 'standin'.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from calibrated_kabsch.paths import REPO

N_POSES, MAX_DEG = 46, 90.0
FEMUR_LEN, TIBIA_LEN = 0.42, 0.40
HIP_HEIGHT = 0.90
JOINT_NAMES = ['pelvis', 'femur_r', 'tibia_r', 'talus_r', 'calcn_r', 'toes_r', 'femur_l', 'tibia_l', 'talus_l',
               'calcn_l', 'toes_l', 'lumbar_body', 'thorax', 'head', 'scapula_r', 'humerus_r', 'ulna_r',
               'radius_r', 'hand_r', 'scapula_l', 'humerus_l', 'ulna_l', 'radius_l', 'hand_l']


def tube(y0: float, y1: float, r0: float, r1: float, n_around: int = 48, n_along: int = 36):
    """Open tube around the y axis from height y0 (radius r0) to y1 (radius r1). Returns verts (N,3), faces (F,3)."""
    a = np.linspace(0, 2 * np.pi, n_around, endpoint=False)
    t = np.linspace(0, 1, n_along)
    y = y0 + (y1 - y0) * t
    r = r0 + (r1 - r0) * t
    V = np.stack([np.outer(r, np.cos(a)), np.repeat(y[:, None], n_around, 1), np.outer(r, np.sin(a))], -1).reshape(-1, 3)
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
    V = [[0, r, 0]] + [[r * np.sin(t) * np.cos(p), r * np.cos(t), r * np.sin(t) * np.sin(p)] for t in th for p in ph] + [[0, -r, 0]]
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


def make_standin_npz(side: str = 'right', out: str | Path | None = None) -> Path:
    """Write the stand-in npz and return its path."""
    sx = -1.0 if side == 'right' else 1.0  # x points to the subject's left, so the right leg is at -x
    fi, ti = (1, 2) if side == 'right' else (6, 7)
    hip = np.array([sx * 0.09, HIP_HEIGHT, 0.0])
    knee = hip - [0, FEMUR_LEN, 0]
    ankle = knee - [0, TIBIA_LEN, 0]
    knee_deg = np.linspace(0, MAX_DEG, N_POSES)
    R = Rotation.from_euler('x', np.radians(knee_deg)[:, None]).as_matrix()     # +x rotation swings the ankle posterior

    # skin: thigh and shank tubes plus a knee cap, in the rest pose (centred on the leg axis)
    thigh_V, thigh_F = tube(knee[1] - 0.01, hip[1] - 0.03, 0.068, 0.085)
    shank_V, shank_F = tube(ankle[1] + 0.06, knee[1] - 0.01, 0.040, 0.057)
    cap_V, cap_F = ball(np.zeros(3) + [0, knee[1], 0], 0.060)
    skin0, skin_F = merge([(thigh_V, thigh_F), (shank_V, shank_F), (cap_V, cap_F)])
    skin0[:, 0] += hip[0]
    height = skin0[:, 1] - knee[1]
    label = np.where(height >= 0, fi, ti).astype(np.int32)
    w_T = np.where(height >= 0, 0.5 * np.exp(-height / 0.035), 1 - 0.5 * np.exp(height / 0.035))  # tibia weight

    # bones: femur shaft + condyles, tibia shaft + plateau, both rigid
    f_parts = [tube(knee[1] + 0.03, hip[1] - 0.02, 0.016, 0.014, 16, 8), ball([-0.022, knee[1] + 0.012, 0], 0.022, 10),
               ball([0.022, knee[1] + 0.012, 0], 0.022, 10), ball([0, hip[1], 0], 0.024, 10)]
    t_parts = [tube(ankle[1] + 0.02, knee[1] - 0.03, 0.012, 0.016, 16, 8), tube(knee[1] - 0.03, knee[1] - 0.012, 0.036, 0.036, 24, 2)]
    fV, fF = merge(f_parts)
    tV, tF = merge(t_parts)
    bone0, bone_F = merge([(fV, fF), (tV, tF)])
    bone0[:, 0] += hip[0]
    bone_label = np.r_[np.full(len(fV), fi), np.full(len(tV), ti)].astype(np.int32)

    skin = np.zeros((N_POSES, len(skin0), 3))
    bones = np.zeros((N_POSES, len(bone0), 3))
    bone_T = np.tile(np.eye(4), (N_POSES, 24, 1, 1))
    joints = np.zeros((N_POSES, 24, 3))
    for p in range(N_POSES):
        tib = (skin0 - knee) @ R[p].T + knee                              # every vertex carried by the tibia
        skin[p] = (1 - w_T)[:, None] * skin0 + w_T[:, None] * tib         # blend near the knee
        bones[p] = np.where((bone_label == ti)[:, None], (bone0 - knee) @ R[p].T + knee, bone0)
        bone_T[p, fi, :3, 3] = hip
        bone_T[p, ti, :3, :3] = R[p]
        bone_T[p, ti, :3, 3] = knee
        joints[p, fi], joints[p, ti] = hip, knee
        joints[p, ti + 1] = (ankle - knee) @ R[p].T + knee

    out = Path(out or REPO / f'output/standin/knee_bend_anim_standin_{side}.npz')
    out.parent.mkdir(parents=True, exist_ok=True)
    names = [f'p{i}' for i in range(46)]
    names[0] = f'knee_angle_{side[0]}'                                   # same column name as SKEL
    poses = np.zeros((N_POSES, 46), np.float32)
    poses[:, 0] = np.radians(knee_deg)
    np.savez_compressed(
        out, knee_deg=knee_deg.astype(np.float32), poses=poses,
        pose_param_names=np.array(names), gender=np.array('standin'), side=np.array(side),
        betas=np.zeros(10, np.float32), trans=np.zeros((N_POSES, 3), np.float32),
        skin_verts=skin.astype(np.float32), skin_faces=skin_F.astype(np.int32),
        skin_vert_ids=np.arange(len(skin0), dtype=np.int32), skin_label=label,
        bone_verts=bones.astype(np.float32), bone_faces=bone_F.astype(np.int32),
        bone_vert_ids=np.arange(len(bone0), dtype=np.int32), bone_label=bone_label,
        joints=joints.astype(np.float32), joint_names=np.array(JOINT_NAMES), bone_transforms=bone_T.astype(np.float32),
        units=np.array('metres; angles in poses = radians, knee_deg = degrees'),
        coordinate_system=np.array('SKEL world: y up, x = subject left (right leg is -x), z = forward'))
    print(f'Wrote {out}: {len(skin0)} skin verts, {len(bone0)} bone verts, {N_POSES} poses (STAND-IN, not SKEL)')
    return out

