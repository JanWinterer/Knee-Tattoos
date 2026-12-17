"""
Export the SKEL knee flexion (0 -> 90 deg) of one leg for Blender.
Compute all poses in one SKEL call (batch) and check the result.

Run from the repo root:
    python scripts/knee_bend_export.py --gender male --side right

For the 6-DOF generator, pose SKEL with a motion table instead (flexion and hip angles only; the other five
knee values are added by scripts/make_skel6dof.py):
    python scripts/knee_bend_export.py --gender male --side right --motion output/skel6dof/motion/exam.csv
        -> output/skel6dof/skel_export_exam_male_right.npz
With --motion the npz also gets skin_w_tibia_chain, skin_w_femur (SKEL skin weights per exported skin
vertex), motion_table and motion_columns. Without --motion the output is the same as before.

Body shape (M5, calibrated_kabsch/sim/population.py): the betas default to 0, the average body.
    --betas-seed K [--betas-std S]   betas drawn from body seed K: S times standard normal, clipped at +-2.5
    --betas b0,b1,...                given betas (the rest 0, each within +-2.5), e.g. a body record's
    --body-id NAME                   goes into the default file name before the gender, e.g.
                                     knee_bend_anim_<body>_<gender>_<side>.npz (default b<K> with --betas-seed)
The betas are saved in the npz, as before. Every export also gets height_m: the highest minus the lowest
skin point of the whole SKEL body at the zero pose, in metres. A named body (--body-id, or b<K> from
--betas-seed) also gets body_id, which the skel viewer shows (M6); the average body's file is unchanged.
"""

import argparse
import os
from types import SimpleNamespace

import numpy as np
import torch
from skel.kin_skel import pose_param_names, skel_joints_name
from skel_setup import load_skel

N_POSES = 46  # 0, 2, 4, ..., 90 degrees
N_BETAS = 10  # SKEL's shape coefficients (checked against the loaded model)
MAX_DEG = 90
# SKEL bone indices of each leg: femur, tibia, talus, calcn, toes
LEG_BONES = {'right': [1, 2, 3, 4, 5], 'left': [6, 7, 8, 9, 10]}


def dominant_bone(weights):
    """For each vertex, the index of the bone that moves it most: (V,)."""
    w = weights.to_dense() if weights.is_sparse else weights
    return w.argmax(dim=1).numpy()


def submesh(faces, vert_bone, bones):
    """Keep faces whose 3 vertices all belong to `bones`, and renumber them.

    Returns (vert_ids, new_faces):
        vert_ids   original indices of the kept vertices, in order
        new_faces  faces using the new numbering 0..len(vert_ids)-1
    """
    faces = faces.numpy()
    keep_f = np.isin(vert_bone, bones)[faces].all(axis=1)  # True for faces fully on the leg
    faces = faces[keep_f]
    vert_ids = np.unique(faces)  # kept vertices, sorted
    remap = -np.ones(len(vert_bone), dtype=np.int64)  # old index -> new index (-1 = dropped)
    remap[vert_ids] = np.arange(len(vert_ids))
    return vert_ids, remap[faces]


def motion_pose(skel, motion, side):
    """SKEL pose vectors for a motion table: knee flexion and the three hip angles, by parameter name.

    Args:
        skel: the loaded SKEL model.
        motion: validated motion table (calibrated_kabsch/sim/motion_table.py).
        side: 'right' or 'left'.

    Returns:
        (P, 46) float32 tensor of pose parameters in radians.
    """
    from calibrated_kabsch.sim.motion_table import HIP_COLUMNS, skel_pose_param

    print('SKEL pose parameters:', list(pose_param_names))
    pose = torch.zeros(len(motion), skel.num_q_params)
    for column in ('flexion_deg',) + HIP_COLUMNS:
        name = skel_pose_param(column, side)
        if name not in pose_param_names:
            raise SystemExit(
                f'SKEL has no pose parameter {name!r} (needed for the column {column}). '
                f'Its parameters are listed above; update SKEL_POSE_PARAMS in motion_table.py.'
            )
        angles_rad = np.radians(motion[column].to_numpy(dtype=float))
        pose[:, pose_param_names.index(name)] = torch.tensor(angles_rad, dtype=torch.float32)
        print(f'  {column:13s} -> {name} (column {pose_param_names.index(name)})')
    return pose


def run_skel_in_chunks(skel, pose, betas, trans, chunk_size):
    """Run SKEL on a long motion a few poses at a time, to limit memory. Returns the joined outputs."""
    parts = []
    for start in range(0, len(pose), chunk_size):
        stop = start + chunk_size
        parts.append(skel(pose[start:stop], betas[start:stop], trans[start:stop]))
    joined = {
        name: torch.cat([getattr(part, name) for part in parts])
        for name in ('skin_verts', 'skel_verts', 'joints', 'joints_ori')
    }
    return SimpleNamespace(**joined)


def leg_skin_weights(skel, skin_vid, bones):
    """SKEL skin weights of the exported skin vertices: (tibia chain, femur), each (Vs,)."""
    weights = skel.skin_weights.to_dense() if skel.skin_weights.is_sparse else skel.skin_weights
    weights = weights.numpy()[skin_vid]  # (Vs, 24): rows in the same order as the exported skin vertices
    femur, tibia_chain = bones[0], bones[1:]  # tibia, talus, calcaneus, toes
    return weights[:, tibia_chain].sum(axis=1), weights[:, femur]


parser = argparse.ArgumentParser(description='Export the SKEL knee flexion of one leg for Blender.')
parser.add_argument('--gender', choices=['male', 'female'], default='male')
parser.add_argument('--side', choices=['right', 'left'], default='right')
parser.add_argument(
    '--motion', help='motion table CSV (flexion and hip angles are applied); default: 0-90 deg knee bend'
)
parser.add_argument('--betas-seed', type=int, help='draw the betas from this body seed (default: all 0)')
parser.add_argument('--betas-std', type=float, help='standard deviation of the drawn betas before the clip (default 1)')
parser.add_argument('--betas', help='comma-separated betas, the rest 0 (instead of --betas-seed)')
parser.add_argument('--body-id', help='body name for the default file name (default b<seed> with --betas-seed)')
parser.add_argument(
    '--out',
    help='output npz (default output/knee_bend/knee_bend_anim_<gender>_<side>.npz, '
    'or output/skel6dof/skel_export_<motion>_<gender>_<side>.npz with --motion)',
)
args = parser.parse_args()


def body_betas(args) -> tuple[np.ndarray, str]:
    """The betas (N_BETAS,) of the body, and its name for the file name ('' for the average body)."""
    if args.betas_seed is not None and args.betas:
        parser.error('give --betas-seed or --betas, not both')
    if args.betas_std is not None and args.betas_seed is None:
        parser.error('--betas-std only works together with --betas-seed')
    if args.betas_seed is not None:
        from calibrated_kabsch.sim.population import draw_betas  # only here: the default export needs no package

        betas = draw_betas(args.betas_seed, 1.0 if args.betas_std is None else args.betas_std, N_BETAS)
        return betas, args.body_id or f'b{args.betas_seed}'
    if args.betas:
        from calibrated_kabsch.sim.population import BETAS_CLIP  # only here, as draw_betas above

        given = [float(value) for value in args.betas.split(',')]
        if len(given) > N_BETAS:
            parser.error(f'--betas has {len(given)} values, SKEL has {N_BETAS}')
        if max(abs(value) for value in given) > BETAS_CLIP:
            parser.error(f'--betas {args.betas}: every beta must lie within +-{BETAS_CLIP}, the population clip')
        if not (args.body_id or args.out):
            parser.error('--betas needs --body-id or --out, so the average body file is not overwritten')
        return np.array(given + [0.0] * (N_BETAS - len(given))), args.body_id or ''
    return np.zeros(N_BETAS), args.body_id or ''


GENDER, SIDE = args.gender, args.side
BONES = LEG_BONES[SIDE]
KNEE_PARAM = f'knee_angle_{SIDE[0]}'  # SKEL pose names end in _r or _l
ANKLE = BONES[2]  # the ankle joint is where the talus starts
BETAS, BODY_ID = body_betas(args)
BODY = f'{BODY_ID}_' if BODY_ID else ''  # the body's part of the file name, before the gender
OUT = f'output/knee_bend/knee_bend_anim_{BODY}{GENDER}_{SIDE}.npz'  # each model/leg/body gets its own file
MOTION = None
if args.motion:
    from calibrated_kabsch.sim.motion_table import MOTION_COLUMNS, motion_table_array, read_motion_csv

    MOTION = read_motion_csv(args.motion)
    motion_name = os.path.splitext(os.path.basename(args.motion))[0]
    OUT = f'output/skel6dof/skel_export_{motion_name}_{BODY}{GENDER}_{SIDE}.npz'  # never overwrites the knee bend
OUT = args.out or OUT

skel = load_skel(GENDER)
if skel.num_betas != N_BETAS:
    raise SystemExit(f'SKEL has {skel.num_betas} betas, this script expects {N_BETAS}')
print('betas:', np.round(BETAS, 4).tolist(), '(all 0: the average body)' if not BETAS.any() else '')
BETAS_ROW = torch.tensor(BETAS, dtype=torch.float32)[None]  # (1, 10)

if MOTION is None:
    # Knee angle of every pose, evenly spaced from 0 to 90 degrees: (46,)
    knee_deg = np.linspace(0, MAX_DEG, N_POSES)

    # One row per pose: (46, 46). Only the chosen knee column is non-zero.
    pose = torch.zeros(N_POSES, skel.num_q_params)
    pose[:, pose_param_names.index(KNEE_PARAM)] = torch.tensor(np.radians(knee_deg), dtype=torch.float32)
    betas = BETAS_ROW.repeat(N_POSES, 1)  # the same body shape in every pose
    trans = torch.zeros(N_POSES, 3)

    with torch.no_grad():
        out = skel(pose, betas, trans)
else:
    # One row per motion frame: knee flexion and hip angles from the table, everything else 0.
    knee_deg = MOTION['flexion_deg'].to_numpy(dtype=float)
    pose = motion_pose(skel, MOTION, SIDE)
    betas = BETAS_ROW.repeat(len(pose), 1)
    trans = torch.zeros(len(pose), 3)
    with torch.no_grad():
        out = run_skel_in_chunks(skel, pose, betas, trans, chunk_size=N_POSES)
n_poses = len(knee_deg)
with torch.no_grad():  # the whole body, standing at the zero pose, for its height
    rest = skel(torch.zeros(1, skel.num_q_params), BETAS_ROW, torch.zeros(1, 3))
height_m = float(np.ptp(rest.skin_verts[0, :, 1].numpy()))
print(f'height (zero pose, whole body): {height_m:.4f} m')

print('knee angles:', knee_deg[:4], '...', knee_deg[-1])
print('skin_verts:', out.skin_verts.shape)  # expect (46, 6890, 3)
print('ankle first / last pose:', out.joints[0, ANKLE].numpy().round(3), out.joints[-1, ANKLE].numpy().round(3))

# Keep only the chosen leg. The selection depends on the skinning weights only (fixed for the model),
# so the same vertices, in the same order, are kept for every pose.
skin_bone = dominant_bone(skel.skin_weights)  # (6890,)
bone_bone = dominant_bone(skel.skel_weights_rigid)  # (247252,)
skin_vid, skin_f = submesh(skel.skin_f, skin_bone, BONES)
bone_vid, bone_f = submesh(skel.skel_f, bone_bone, BONES)

print(f'{SIDE}-leg skin:', len(skin_vid), 'verts,', len(skin_f), 'faces')
print(f'{SIDE}-leg bone:', len(bone_vid), 'verts,', len(bone_f), 'faces')

# Rigid transform of every SKEL bone in world coordinates: rotation = joints_ori, translation = joint centre.
# Femur = bone 1 (right) or 6 (left), tibia = 2 or 7. Maps bone-frame points to world: p_world = T @ p_bone.
n_joints = out.joints.shape[1]
bone_T = np.zeros((n_poses, n_joints, 4, 4), dtype=np.float32)
bone_T[..., :3, :3] = out.joints_ori.numpy()
bone_T[..., :3, 3] = out.joints.numpy()
bone_T[..., 3, 3] = 1.0

arrays = dict(
    # --- motion ---
    knee_deg=knee_deg.astype(np.float32),  # (P,)        knee flexion [deg], pose p = frame p
    poses=pose.numpy(),  # (P, 46)     full SKEL pose vector [rad]
    pose_param_names=np.array(pose_param_names),  # (46,)       name of each pose column
    # --- model configuration ---
    gender=np.array(GENDER),
    side=np.array(SIDE),  # which leg: 'right' or 'left'
    betas=betas[0].numpy(),  # (10,)       shape coefficients (0 = average)
    height_m=np.array(height_m),  # ()          standing height of the whole body at the zero pose [m]
    trans=trans.numpy(),  # (P, 3)      global translation [m]
    # --- skin (chosen leg) ---
    skin_verts=out.skin_verts.numpy()[:, skin_vid],  # (P, Vs, 3)  [m]
    skin_faces=skin_f.astype(np.int32),  # (Fs, 3)     same for every pose
    skin_vert_ids=skin_vid.astype(np.int32),  # (Vs,)       index in the full SKEL skin mesh
    skin_label=skin_bone[skin_vid].astype(np.int32),  # (Vs,)       dominant SKEL bone per skin vertex
    # --- bones (chosen leg) ---
    bone_verts=out.skel_verts.numpy()[:, bone_vid],  # (P, Vb, 3)  [m]
    bone_faces=bone_f.astype(np.int32),  # (Fb, 3)
    bone_vert_ids=bone_vid.astype(np.int32),  # (Vb,)       index in the full SKEL bone mesh
    bone_label=bone_bone[bone_vid].astype(np.int32),  # (Vb,)       SKEL bone per bone vertex (see joint_names)
    # --- joints and bone poses (all 24 SKEL bones) ---
    joints=out.joints.numpy(),  # (P, 24, 3)  joint centres [m]
    joint_names=np.array(skel_joints_name),  # (24,)
    bone_transforms=bone_T,  # (P, 24, 4, 4) rigid bone-to-world transforms
    # --- conventions ---
    units=np.array('metres; angles in poses = radians, knee_deg = degrees'),
    coordinate_system=np.array('SKEL world: y up, x = subject left (right leg is -x), z = forward'),
)
if BODY_ID:
    arrays['body_id'] = np.array(BODY_ID)  # ()          the body's name, e.g. skel_000
if MOTION is not None:
    skin_w_tibia_chain, skin_w_femur = leg_skin_weights(skel, skin_vid, BONES)
    arrays.update(
        skin_w_tibia_chain=skin_w_tibia_chain.astype(np.float32),  # (Vs,) skin weight on tibia+talus+calcn+toes
        skin_w_femur=skin_w_femur.astype(np.float32),  # (Vs,) skin weight on the femur
        motion_table=motion_table_array(MOTION),  # (P, 10) the motion table without its frame column
        motion_columns=np.array(MOTION_COLUMNS),  # (10,)
    )
    print(
        f'tibia-chain skin weight: {int((skin_w_tibia_chain > 0.999).sum())} vertices > 0.999, '
        f'{int((skin_w_tibia_chain == 0).sum())} vertices = 0'
    )
os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
np.savez_compressed(OUT, **arrays)
print(f'Saved {OUT}')
