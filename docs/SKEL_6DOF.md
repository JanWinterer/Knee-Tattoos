# SKEL 6-DOF generator

A synthetic knee data generator in which the tibia moves relative to the femur in all six degrees of
freedom (flexion, varus/valgus, internal/external rotation, medial/lateral shift, anterior/posterior
drawer, proximal/distal distraction) with **exact** ground truth, plus a switchable skin artefact (STA)
field.

**It is a test bench for the estimator.** The anatomy is not accurate, and every STA amplitude is an
ASSUMED test setting, not a measured soft-tissue value. Nothing made with it is a validation against real
tissue. Every output file carries
`label = "synthetic; assumed STA model; SKEL pose correctives not updated for non-flexion DOF"`, and trial
labels repeat it.

## How it works

1. **Motion table** (`sim/motion_table.py`): one CSV row per frame with `frame, flexion_deg, varus_deg,
   ie_deg, ml_mm, ap_mm, pd_mm, hip_flex_deg, hip_add_deg, hip_rot_deg, hand_press`. Row 0 is the
   reference pose and must have the six knee values and `hand_press` at 0 (see deviation 3).
   Presets (`sim/motion_presets.py`, amplitudes ASSUMED): `knee_bend` (today's 46-frame 0-90 deg bend),
   `exam` (flexion sweep, rotation stress and drawer at 90 deg, varus/valgus stress and drawer at 20 deg,
   hand pressing during each stress, hip flexing by half the knee flexion as a heel slide), `screw_home`
   (5 deg internal rotation coupled to the first 20 deg of flexion), `random` (smooth seeded curves).
2. **SKEL export** (`scripts/knee_bend_export.py --motion <csv>`): SKEL is posed with the table's knee
   flexion and hip angles only, looked up by name in `pose_param_names`. The npz also gets
   `skin_w_tibia_chain`, `skin_w_femur`, `motion_table`, `motion_columns`. The stand-in
   (`make_trial.py standin-npz --motion`) does the same without SKEL.
3. **6-DOF correction** (`sim/skel6dof.py`, pure numpy). For each frame t, with B0 the pose-0 anatomical
   frame that `data/skel.true_bone_frames` uses:

   ```
   T_world_femur(t)             = femur_bone(t) @ inv(femur_bone(0)) @ B0
   T_world_tibia_bone_target(t) = T_world_femur(t) @ compose(six values of row t) @ inv(B0) @ tibia_bone(0)
   world_delta(t)               = T_world_tibia_bone_target(t) @ inv(tibia_bone(t))
   ```

   `world_delta` is applied to the tibia, talus, calcaneus and toes (bone transforms, joints, bone
   vertices) and, blended by `skin_w_tibia_chain`, to the skin: `v' = v + w (world_delta v - v)`.
   `true_bone_frames` then gives exactly `T_FT = compose(row t)`. It is not changed.
4. **STA field** (`sim/sta_field.py`, `STAConfig`, all amplitudes 0 = off): skin only, after step 3, and
   exactly zero at pose 0.
   - rigid: each segment's skin slides rigidly over its bone, linear in the change of flexion and hip
     angles; random coefficients from the seed; weighted by the skin weights and faded to zero across the
     knee band. Idea after Bonci et al. 2014 (doi 10.1016/j.jbiomech.2014.04.029) and Camomilla et al.
     2015 (doi 10.1016/j.jbiomech.2015.05.007).
   - bumps: Gaussian bumps along the skin normal, growing with flexion change.
   - hysteresis: a slide signed by the flexion velocity.
   - press: a dent where `hand_press = 1`.

   Each component has its own random stream from the seed, so switching one on or off does not change
   the others.

## How to run

With SKEL and Blender (the command from the task, run on this machine, see "Runs" below):

```
python run_knee_bend.py male right --motion exam --sta configs/sta_default.json
python scripts/check_export.py output/skel6dof/skel6dof_exam_male_right_seed0.npz
python scripts/make_trial.py skel6dof --npz output/skel6dof/skel6dof_exam_male_right_seed0.npz
```

`run_knee_bend.py` builds the Blender scene when it finds Blender: set `BLENDER` (it looks in `/Applications`,
not `~/Applications`). Without Blender, or with `--no-blender`, it skips that step with a message; the npz is
still written and checked. `--motion` takes a preset name or a CSV; `--seed k` overrides the STA seed (and
seeds the random preset).

Without Blender, the pages still show SKEL (M3b): `make_trial.py skel6dof` on the `exam_fixed_hip` npz writes
the skel viewer for the layout run (`knee_viz report` of that run does the same), without camera images.
`run_demo.py --layout output/skel6dof/trials/layout_skel6dof_exam_fixed_hip_male_right_seed0` puts the same
layout trial, with simulated camera noise, into the demo viewer. `make_robust_viewer.py` and
`make_multi_pose_viewer.py` read the SKEL files by default.

For the rendered (Blender + marker_tracking) trial, use the exam with the hip held still (deviation 8):

```
python scripts/write_motion_preset.py exam --hip-per-knee 0 --out output/skel6dof/motion/exam_fixed_hip.csv
python run_knee_bend.py male right --motion output/skel6dof/motion/exam_fixed_hip.csv --sta configs/sta_default.json
python scripts/make_trial.py rendered --npz output/skel6dof/skel6dof_exam_fixed_hip_male_right_seed0.npz \
    --name skel6dof_exam_fixed_hip_male_right_seed0
```

Without SKEL (stand-in):

```
python scripts/make_trial.py standin-npz --motion exam
python scripts/make_skel6dof.py --npz output/skel6dof/skel_export_exam_standin_right.npz --motion exam --sta configs/sta_default.json
python scripts/check_export.py output/skel6dof/skel6dof_exam_standin_right_seed0.npz
python scripts/make_trial.py skel6dof --npz output/skel6dof/skel6dof_exam_standin_right_seed0.npz
```

`make_trial.py skel6dof` runs two trials through the existing pipeline and report: a dense trial
(`data/skel.dense_trial`) and a layout trial (the tattoo sites and camera of `sim/tattoo_layout.py`, with
the true tattoo centres as markers, no rendering). Outputs: `output/skel6dof/trials/` and
`output/skel6dof/runs/`.

## Output file

`output/skel6dof/skel6dof_<motion>_<gender>_<side>_seed<k>.npz`: every key of the knee-bend export (same
meaning, same mesh topology and vertex ids; geometry in float64) plus:

| key | content |
|---|---|
| `dof_true` (P,6), `dof_columns` | commanded = true knee pose, clinical units (deg, mm) |
| `skin_verts_no_sta` (P,V,3) | skin after the 6-DOF correction, before the STA |
| `sta_displacement` (P,V,3), `sta_config` (JSON), `sta_seed` | the STA field; `skin_verts = skin_verts_no_sta + sta_displacement` |
| `motion_table` (P,10), `motion_columns`, `motion_name`, `motion_note` | the motion; presets note that their amplitudes are ASSUMED |
| `skin_w_tibia_chain`, `skin_w_femur` (V,) | skin weights from the export |
| `tibia_world_delta` (P,4,4) | the correction applied to the tibia chain |
| `generator_version`, `label`, `sta_note`, `source_npz` | metadata |

`knee_deg` is the commanded flexion. `check_export.py` switches to its 6-DOF mode when `dof_true` exists.

## Deviations from the design, and why

1. **The identity requirement only holds for the stand-in.** SKEL's knee hinge axis is 0.93 deg away from
   the femur X axis (the Grood-Suntay flexion axis); it passes through the knee joint centre. Measured on
   `output/knee_bend/knee_bend_anim_male_right.npz`: pure SKEL flexion to 90 deg decomposes to 89.995 deg
   flexion, 1.30 deg varus and 0.20 deg IE, with translations below 0.001 mm. For the `knee_bend` preset
   the correction is therefore not the identity on SKEL: it rotates the tibia by up to 1.32 deg (at 90 deg)
   and moves the ankle by up to 9.5 mm, removing SKEL's coupled varus and IE. The design allows this ("D
   absorbs the difference"). The stand-in's hinge is the femur X axis, so there the correction is the
   identity (test 1).
2. **float64 output, rotations re-orthonormalised.** SKEL exports are float32. A float32 rotation is
   orthonormal only to about 1e-7 (about 6e-6 deg), more than the required 1e-6 deg. `skel6dof` projects
   every bone rotation onto the nearest exact rotation (SVD) and writes float64. The bone transforms of
   untouched bones therefore differ from the input by float32 rounding (below 1e-6). "Reproduces the input
   to 1e-9" (test 1) and "pose 0 unchanged to 1e-9" (test 3) are tested with a float64 stand-in; exact
   truth (test 2) is tested with float32 and float64 inputs.
3. **Row 0 must be zero.** `true_bone_frames` defines both bone frames at pose 0, so `T_FT(0)` is the
   identity whatever row 0 says. The loader rejects a non-zero knee value or `hand_press` in row 0, rather
   than silently ignoring it. Hip angles may be non-zero in row 0.
4. **Stand-in weights.** The stand-in's tibia weight is an exponential that is never exactly 0 or 1, so no
   stand-in vertex is exactly rigid with a bone. Without such vertices the "clean estimator" test cannot
   reach 1e-6. `make_standin_npz` got an optional `rigid_beyond_m` (off by default; the tests use 0.2 m)
   beyond which the weights are exactly 0 or 1. The default stand-in output is bit-identical to before,
   apart from the new weight keys and the hip names of pose columns 1-3 (they were placeholders `p1`-`p3`).
   The stand-in also accepts a motion (flexion and hip angles, like SKEL) and a `dtype`.
5. **SKEL thigh weights.** On real SKEL no thigh skin vertex has `skin_w_femur > 0.999`: the pelvis takes
   up to 0.64 of the weight. 180 of 691 right-leg vertices have `skin_w_tibia_chain > 0.999`, but none is
   exactly 1, and 65 have exactly 0. The "clean estimator" selection rule of test 6 therefore finds no
   femur markers on SKEL; test 6 runs on the stand-in only.
6. **`check_export.py` 6-DOF mode changes more than checks 5 and 8.** Check 6 (femur length) measures
   from the hip to the pose-0 knee point carried by the femur, because the knee joint (the tibia origin)
   moves with drawer and distraction. Check 9 (skin moves) uses the largest movement over all frames,
   because the exam and screw-home motions end where they start. Check 10 (`--recompute`) compares only
   the vertices the correction does not move. Extra checks: 6-DOF keys present, STA zero at pose 0, skin =
   skin without STA + STA. Hinge mode prints exactly what it printed before.
7. **File names and labels.** `data/skel.gender_of` read the gender from the second-to-last part of the
   file name; for `skel6dof_<motion>_<gender>_<side>_seed<k>` it is the third-to-last. `gender_of`,
   `skin_note` (and the new `is_skel6dof`, `SKEL6DOF_LABEL`) were extended so that a stand-in 6-DOF file
   is not labelled SKEL and trial labels carry the 6-DOF label. `true_bone_frames` is unchanged.
8. **Tattoo layout and the heel slide.** `sim/tattoo_layout.py` fixes the camera at the pose-0 knee and
   needs every tattoo visible in every frame. With the exam's heel slide (hip flexion up to 45 deg) the
   thigh leaves the view: 0 to 1 thigh candidates remain. This is a limit of the layout tool, not of the
   generator. `exam()` got `hip_per_knee` (default 0.5, unchanged) and the layout and rendered trials use
   the exam with the hip still (`exam_fixed_hip`). `make_trial.py skel6dof` reports the failure instead
   of crashing.
9. **Export output location.** `knee_bend_export.py --motion` writes
   `output/skel6dof/skel_export_<motion>_<gender>_<side>.npz`, so the hinge export in `output/knee_bend/`
   is never overwritten. It also got an optional `--out`. It runs SKEL in chunks of 46 poses to limit
   memory. Without `--motion` the content of its npz is identical to before (checked against the HEAD
   version of the script and the existing export).
10. **The output file name does not say whether the STA is on.** Two runs that differ only in the STA
    config get the same name; use `--out`, e.g. with a motion label like `exam-fixed-hip-sta-off`.
11. **A preset CSV for the SKEL export.** The export reads a CSV, so `run_knee_bend.py` first writes the
    preset with the new `scripts/write_motion_preset.py`, then passes the preset name (not the CSV) to
    `make_skel6dof.py`, so the output records that the amplitudes are ASSUMED.
12. **SKEL and Blender were available here.** The task assumed they would not be. Everything was run on
    this machine: SKEL export, 6-DOF step, checks, Blender import and a rendered + tracked trial.

## Known limits

- **LBS shear near the knee.** The skin gets the correction by linear blending of one rigid delta. This
  matches SKEL's linear blend skinning only where a vertex's tibia-chain weight is split between bones
  that move together. In the knee band the skin shears under varus, rotation and translation; it is not
  what SKEL would produce if it could do these motions.
- **Pose correctives not updated.** SKEL's pose-dependent skin correctives are computed for flexion and
  hip angles only, not for the five added values.
- **Assumed STA amplitudes.** All numbers in `configs/sta_default.json` and in the presets are test
  settings. With the default config on the exam, the rigid slide dominates: up to about 24 mm (SKEL) or
  26 mm (stand-in) of skin displacement, because it rotates about the knee centre and grows with the
  distance from it. Bumps reach about 6 mm, the press 5 mm, the hysteresis 1 mm.
- **Bone outside the skin.** SKEL's own shin comes through the skin at rest, and the rigid slide can push the skin through the
  bone further down the leg. The generator here does not correct this. Population datasets do, with the setting `skin_cover`
  (`sim/skin_cover.py`): it moves the skin only, so bones and truth stay as they are.
- **No patella, and the femur and tibia meshes overlap a little at rest** (about 6 mm on the two bodies checked). Not corrected.
- **SKEL hinge vs Grood-Suntay axis.** 0.93 deg, see deviation 1. Note that SKEL's own skin deformation
  for pure flexion belongs to SKEL's hinge; after the correction the bones follow the Grood-Suntay axis
  while the skin follows the blended correction.
- **SKEL thigh skin and the hip.** Thigh skin is partly weighted to the pelvis, so hip motion deforms it
  against the femur (deviation 5). With the heel slide this dominates the dense-trial error on SKEL.
- **Float32 bone meshes.** Bone vertices come from float32 SKEL output; the tibia mesh is rigid in its
  bone frame to about 0.0003 mm, not 1e-9.

## Runs on this machine (2026-12-07)

All with the oracle calibration (TRACKING-ONLY), right knee, STA from `configs/sta_default.json`
(ASSUMED amplitudes) unless "STA off". The errors are the skin moving against the bones (the model's
skinning plus the assumed STA), i.e. properties of this test bench, not of real tissue. Largest |error|
over 160 frames:

| npz | trial | flexion deg | varus deg | IE deg | ML mm | AP mm | PD mm |
|---|---|---|---|---|---|---|---|
| exam, stand-in | dense | 6.54 | 4.10 | 6.35 | 13.92 | 8.73 | 6.11 |
| exam_fixed_hip, stand-in | dense | 9.71 | 2.73 | 4.59 | 3.96 | 11.78 | 8.49 |
| exam_fixed_hip, stand-in | layout | 9.61 | 2.28 | 2.58 | 2.18 | 9.06 | 7.50 |
| exam_fixed_hip, stand-in, STA off | dense | 1.54 | 0.25 | 0.34 | 1.71 | 5.48 | 1.03 |
| exam_fixed_hip, stand-in, STA off | layout | 1.35 | 0.26 | 0.61 | 2.35 | 3.61 | 0.66 |
| exam, SKEL male | dense | 0.79 | 2.84 | 5.22 | 10.33 | 26.64 | 15.48 |
| exam, SKEL male | layout | not possible (deviation 8) | | | | | |
| exam_fixed_hip, SKEL male | dense | 9.12 | 1.95 | 3.84 | 6.60 | 19.01 | 17.56 |
| exam_fixed_hip, SKEL male | layout | 11.53 | 0.71 | 5.47 | 16.68 | 9.80 | 30.99 |
| exam_fixed_hip, SKEL male | rendered + tracked, total | 15.28 | 1.05 | 5.00 | 15.17 | 14.90 | 40.61 |

Rendered trial: 160/160 frames OK; the camera's share (tracking error) was at most 0.35 deg flexion,
1.06 deg IE and 2.39 mm AP. For every 6-DOF npz `check_export.py` passed and the truth error was at most
4.4e-13 mm / 8.5e-14 deg. The Blender scenes matched the npz to 2.5e-7 m.

Where the outputs are:
- `output/skel6dof/`: export, 6-DOF npz and `.blend` files, `motion/*.csv`, `trials/`, `runs/` (dense
  and layout).
- `output/calibrated_kabsch/trials|runs/skel6dof_exam_fixed_hip_male_right_seed0/`: the rendered trial.
  `make_trial.py rendered` always writes there.

## Tests

`calibrated_kabsch/tests/sim/`: `test_motion_table.py`, `test_standin.py`, `test_skel6dof.py` (tests 1-7),
`test_sta_field.py` (test 8), `test_skel6dof_scripts.py` (script chain and check_export), and
`test_skel6dof_on_skel.py` (skipped without a SKEL 6-DOF file in `output/skel6dof/`).

The "clean estimator" test with flexion (6b) records, does not assert. On the default stand-in (weights
never exactly 1), random motion seed 7, the largest errors were 0.08 deg flexion, 0.007 deg varus,
0.008 deg IE, 0.09 mm ML, 0.23 mm AP, 0.19 mm PD. That is the stand-in's own skin blending.

## Files

See `docs/archive/SKEL_6DOF_CHANGES.md` for every file created or modified.
