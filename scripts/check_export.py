"""
Check a .npz made by knee_bend_export.py before it goes to Blender.
Normally run by run_knee_bend.py. Exits with an error if a check fails.

--recompute also re-runs SKEL and compares the vertices (needs the model files), with the saved betas.

Check 2b (M5): prints the betas; when the export has height_m (exports from M5 on), it must lie between
1.0 and 2.4 m, so a body shape that breaks SKEL is caught here.

6-DOF mode is chosen automatically when the npz has dof_true (made by scripts/make_skel6dof.py):
- check 5b (all other pose columns are 0) and check 8 (femur-tibia rotation == knee_deg) are replaced by:
  the true knee pose, decompose(true_T_FT), equals dof_true to 1e-6 deg and 1e-6 mm in every frame;
- check 6 measures the femur from the hip to the pose-0 knee point carried by the femur, because the knee
  joint (the tibia origin) moves with drawer and distraction;
- check 9 uses the largest movement over all frames, because a motion can end where it started;
- check 10 (--recompute) compares only what the 6-DOF step leaves as SKEL made it;
- extra checks: the 6-DOF keys are present, the STA displacement is 0 at pose 0, skin = skin without STA
  + STA displacement.
"""

import argparse
import sys

import numpy as np

parser = argparse.ArgumentParser(description='Validate a SKEL knee-bend export.')
parser.add_argument('npz', help='path to the .npz file')
parser.add_argument('--recompute', action='store_true', help='re-run SKEL and compare the vertices')
args = parser.parse_args()

d = np.load(args.npz)
failed = []
SIX_DOF = 'dof_true' in d.files  # made by scripts/make_skel6dof.py
EXACT = 1e-6  # deg and mm: how exactly the 6-DOF truth must match the command

side = str(d['side']) if 'side' in d.files else 'right'  # files made before --side existed are right-leg
FEMUR, TIBIA = (1, 2) if side == 'right' else (6, 7)  # SKEL bone indices
HIP, KNEE, ANKLE = FEMUR, TIBIA, TIBIA + 1  # joint index = index of the bone that starts there
KNEE_PARAM = f'knee_angle_{side[0]}'


def check(name, ok, detail=''):
    """Print PASS/FAIL and remember failures."""
    print(f'[{"PASS" if ok else "FAIL"}] {name}' + (f'  ({detail})' if detail else ''))
    if not ok:
        failed.append(name)


# 1. All expected arrays are there
expected = [
    'knee_deg',
    'poses',
    'pose_param_names',
    'gender',
    'betas',
    'trans',
    'skin_verts',
    'skin_faces',
    'skin_vert_ids',
    'skin_label',
    'bone_verts',
    'bone_faces',
    'bone_vert_ids',
    'bone_label',
    'joints',
    'joint_names',
    'bone_transforms',
    'units',
    'coordinate_system',
]
missing = [k for k in expected if k not in d.files]
check('all arrays present', not missing, f'missing: {missing}' if missing else f'{len(expected)} arrays')
if missing:
    sys.exit(1)
if SIX_DOF:
    print('6-DOF mode (dof_true found)')
    expected_6dof = [
        'dof_true',
        'dof_columns',
        'skin_verts_no_sta',
        'motion_table',
        'motion_columns',
        'skin_w_tibia_chain',
        'skin_w_femur',
        'sta_config',
        'sta_seed',
        'sta_displacement',
        'generator_version',
        'label',
    ]
    missing = [k for k in expected_6dof if k not in d.files]
    check('all 6-DOF arrays present', not missing, f'missing: {missing}' if missing else f'{len(expected_6dof)} arrays')
    if missing:
        sys.exit(1)

# 2. Shapes agree
P = len(d['knee_deg'])
Vs, Vb = d['skin_verts'].shape[1], d['bone_verts'].shape[1]
shapes_ok = (
    d['poses'].shape == (P, 46)
    and d['skin_verts'].shape == (P, Vs, 3)
    and d['bone_verts'].shape == (P, Vb, 3)
    and d['joints'].shape[0] == P
    and d['bone_transforms'].shape[0] == P
    and d['trans'].shape == (P, 3)
    and d['skin_label'].shape == (Vs,)
    and d['bone_label'].shape == (Vb,)
)
check('shapes consistent', shapes_ok, f'{P} poses, skin {Vs} verts, bones {Vb} verts')

# 2b. Body shape (M5): the betas, and the standing height when the export has it
betas = np.asarray(d['betas'], dtype=float)
print(f'[INFO] betas {np.round(betas, 3).tolist()}' + (' (all 0: the average body)' if not betas.any() else ''))
if 'height_m' in d.files:
    height = float(d['height_m'])
    check('height plausible (1.0 to 2.4 m)', 1.0 < height < 2.4, f'{height:.3f} m, whole body at the zero pose')

# 3. No invalid values
floats = ['knee_deg', 'poses', 'skin_verts', 'bone_verts', 'joints', 'bone_transforms']
bad = [k for k in floats if not np.isfinite(d[k]).all()]
check('no NaN / inf', not bad, f'bad: {bad}' if bad else '')
extent = max(np.abs(d['skin_verts']).max(), np.abs(d['bone_verts']).max())
check('coordinates plausible (< 2 m from origin)', extent < 2.0, f'max |coord| = {extent:.3f} m')

# 4. Faces and vertex ids are valid
for part, V in (('skin', Vs), ('bone', Vb)):
    f, ids = d[f'{part}_faces'], d[f'{part}_vert_ids']
    check(f'{part} faces valid', f.min() >= 0 and f.max() < V, f'{len(f)} faces, indices 0..{f.max()}')
    check(f'{part} vertex ids unique and sorted', len(ids) == V and (np.diff(ids) > 0).all())

# 5. Only the chosen knee moves, by knee_deg
names = list(d['pose_param_names'])
k = names.index(KNEE_PARAM)
check(
    f'{KNEE_PARAM} column == knee_deg',
    np.allclose(np.degrees(d['poses'][:, k]), d['knee_deg'], atol=1e-3),
    f'{d["knee_deg"][0]:g} -> {d["knee_deg"][-1]:g} deg',
)
if not SIX_DOF:
    others = np.delete(d['poses'], k, axis=1)
    check('all other pose columns are 0', np.abs(others).max() == 0)
else:
    # 5b and 8 in 6-DOF mode: the true knee pose (the same truth calibrated_kabsch uses) equals the command
    from calibrated_kabsch.core import knee_angles
    from calibrated_kabsch.data import io
    from calibrated_kabsch.data.skel import true_T_FT

    knee_values = knee_angles.decompose(true_T_FT(io.load_npz(args.npz), side), side)
    dof_errors = {
        str(name): np.abs(knee_values[str(name)] - d['dof_true'][:, i]).max() for i, name in enumerate(d['dof_columns'])
    }
    worst = max(dof_errors, key=dof_errors.get)
    check(
        'true knee pose == dof_true (all 6 DOF)',
        max(dof_errors.values()) < EXACT,
        f'largest error {dof_errors[worst]:.1e} in {worst}',
    )

# 6. Bone lengths stay constant
J = d['joints']
if SIX_DOF:
    # the knee joint moves with the tibia, so use the pose-0 knee point carried by the femur bone
    femur_T = d['bone_transforms'][:, FEMUR]
    knee_in_femur = np.linalg.inv(femur_T[0]) @ np.append(J[0, KNEE], 1.0)
    femur_knee_point = (femur_T @ knee_in_femur)[:, :3]
    femur_len = np.linalg.norm(femur_knee_point - J[:, HIP], axis=1)
else:
    femur_len = np.linalg.norm(J[:, KNEE] - J[:, HIP], axis=1)
tibia_len = np.linalg.norm(J[:, ANKLE] - J[:, KNEE], axis=1)
check('femur length constant', np.ptp(femur_len) < 1e-4, f'{femur_len.mean():.4f} m')
check('tibia length constant', np.ptp(tibia_len) < 1e-4, f'{tibia_len.mean():.4f} m')

# 7. bone_transforms match the bone mesh (tibia doesn't move in its own frame)
T = d['bone_transforms'][:, TIBIA]  # (P, 4, 4)
tib = d['bone_verts'][:, d['bone_label'] == TIBIA]  # (P, n, 3)
local = np.einsum('pji,pnj->pni', T[:, :3, :3], tib - T[:, None, :3, 3])  # world -> tibia frame
drift = np.abs(local - local[0]).max()
check('tibia mesh rigid in its bone frame', drift < 1e-4, f'max drift {drift * 1000:.4f} mm')

# 8. Tibia rotates relative to femur by the knee angle (6-DOF mode: replaced by the dof_true check in 5)
if SIX_DOF:
    print('[INFO] check 8 is covered by "true knee pose == dof_true" in 6-DOF mode')
Rf, Rt = d['bone_transforms'][:, FEMUR, :3, :3], d['bone_transforms'][:, TIBIA, :3, :3]
rel = np.einsum('pji,pjk->pik', Rf, Rt)  # tibia orientation seen from the femur
rel0 = rel[0]
rel = np.einsum('ji,pjk->pik', rel0, rel)  # rotation since pose 0
cos = (np.trace(rel, axis1=1, axis2=2) - 1) / 2
sin = (
    np.linalg.norm([rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0], rel[:, 1, 0] - rel[:, 0, 1]], axis=0) / 2
)
ang = np.degrees(np.arctan2(sin, cos))  # robust near 0 deg, unlike arccos
if not SIX_DOF:
    check(
        'femur-tibia rotation == knee_deg',
        np.allclose(ang, d['knee_deg'], atol=0.05),
        f'max error {np.abs(ang - d["knee_deg"]).max():.4f} deg',
    )

# 9. Skin moves with the bones
skin_tib = d['skin_verts'][:, d['skin_label'] == TIBIA].mean(axis=1)  # centre of shin skin, per pose
if SIX_DOF:
    # a 6-DOF motion may end where it started: take the largest movement away from pose 0
    skin_move = np.linalg.norm(skin_tib - skin_tib[0], axis=1).max()
    ankle_move = np.linalg.norm(J[:, ANKLE] - J[0, ANKLE], axis=1).max()
else:
    skin_move = np.linalg.norm(skin_tib[-1] - skin_tib[0])
    ankle_move = np.linalg.norm(J[-1, ANKLE] - J[0, ANKLE])
check(
    'skin moves with the bones',
    skin_move > 0.1 and ankle_move > 0.1,
    f'shin skin moved {skin_move:.3f} m, ankle {ankle_move:.3f} m',
)

# 6-DOF extras: the STA field is skin-only, zero at the calibration pose, and adds up
if SIX_DOF:
    sta = d['sta_displacement']
    check('STA displacement is 0 at pose 0', np.abs(sta[0]).max() == 0)
    check(
        'skin = skin without STA + STA displacement',
        np.abs(d['skin_verts'] - (d['skin_verts_no_sta'] + sta)).max() < 1e-12,
        f'largest STA displacement {np.linalg.norm(sta, axis=-1).max() * 1000:.2f} mm (ASSUMED amplitudes)',
    )

# 10. Optional: re-running SKEL gives the same result
if args.recompute:
    import torch

    sys.path.insert(0, 'scripts')
    from skel_setup import load_skel

    skel = load_skel(str(d['gender']))
    with torch.no_grad():
        out = skel(torch.tensor(d['poses']), torch.tensor(d['betas'])[None].expand(P, -1), torch.tensor(d['trans']))
    if SIX_DOF:
        # the 6-DOF step moved the tibia chain; everything else must still be exactly SKEL's
        untouched_skin = d['skin_w_tibia_chain'] == 0
        untouched_bone = ~np.isin(d['bone_label'], [TIBIA, TIBIA + 1, TIBIA + 2, TIBIA + 3])
        ds = np.abs(
            out.skin_verts.numpy()[:, d['skin_vert_ids'][untouched_skin]] - d['skin_verts_no_sta'][:, untouched_skin]
        ).max()
        db = np.abs(
            out.skel_verts.numpy()[:, d['bone_vert_ids'][untouched_bone]] - d['bone_verts'][:, untouched_bone]
        ).max()
        print(
            f'[INFO] 6-DOF mode: comparing {untouched_skin.sum()} skin and {untouched_bone.sum()} bone vertices '
            'that the tibia correction does not move'
        )
    else:
        ds = np.abs(out.skin_verts.numpy()[:, d['skin_vert_ids']] - d['skin_verts']).max()
        db = np.abs(out.skel_verts.numpy()[:, d['bone_vert_ids']] - d['bone_verts']).max()
    check('recomputed skin matches', ds < 1e-5, f'max diff {ds:.2e} m')
    check('recomputed bones match', db < 1e-5, f'max diff {db:.2e} m')

print(f'\n{args.npz}: gender={d["gender"]}, side={side}, {P} poses, units: {d["units"]}')
print(f'coordinate system: {d["coordinate_system"]}')
if failed:
    print(f'{len(failed)} check(s) FAILED: {failed}')
    sys.exit(1)
print('All checks passed.')
