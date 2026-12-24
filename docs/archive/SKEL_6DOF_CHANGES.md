# SKEL 6-DOF: change log

Every file created or modified, per milestone, with one line on why. Nothing was committed; review with
`git status` / `git diff`. Note: `.gitignore` ignores `*.md` except `README.md`, so `git status` will not
show the files in `docs/` (use `git add -f` if you want to keep them).

## Milestone 1: read, baseline, plan

- `docs/SKEL_6DOF.md` (new): the plan and what reading the code showed.
- `docs/SKEL_6DOF_CHANGES.md` (new): this change log.

## Milestone 2: stand-in skin weights, motion table, presets

- `calibrated_kabsch/calibrated_kabsch/sim/motion_table.py` (new): load, validate, write the motion table CSV and its (P, 10) npz form.
- `calibrated_kabsch/calibrated_kabsch/sim/motion_presets.py` (new): presets knee_bend, exam, screw_home, random (ASSUMED amplitudes), and `load_motion` (preset name or CSV).
- `calibrated_kabsch/calibrated_kabsch/sim/standin.py` (modified): saves `skin_w_tibia_chain` / `skin_w_femur`; optional `motion` (flexion + hip angles), `rigid_beyond_m` (exact 0/1 weights far from the knee) and `dtype`. Default output arrays are bit-identical to before; only the placeholder pose names `p1..p3` became `hip_flexion_<s>`, `hip_adduction_<s>`, `hip_rotation_<s>`.
- `calibrated_kabsch/scripts/make_standin_npz.py` (modified): `--motion`, `--seed`, `--rigid-beyond-mm`; without them it behaves as before.
- `calibrated_kabsch/tests/sim/test_motion_table.py` (new): loader validation, round trips, every preset, knee_bend = today's export.
- `calibrated_kabsch/tests/sim/test_standin.py` (new): weights, rigid cut-off, motion with hip angles keeps pure-flexion truth.

## Milestone 3: 6-DOF augmentation

- `calibrated_kabsch/calibrated_kabsch/sim/skel6dof.py` (new): per-frame world-space rigid correction of the tibia chain so that `decompose(true_T_FT)` equals the commanded six values; float64 output with exact rotations.
- `calibrated_kabsch/calibrated_kabsch/sim/motion_table.py` (modified): `SKEL_POSE_PARAMS` / `skel_pose_param`, the SKEL pose names each column drives (shared by skel6dof and the export script).
- `calibrated_kabsch/tests/sim/conftest.py` (new): `standin_export` fixture (stand-in posed with a motion table, in a temp folder).
- `calibrated_kabsch/tests/sim/test_skel6dof.py` (new): tests 1 to 7 (identity, exact truth both sides and float32/float64, pose 0, rigid tibia and constant lengths, untouched thigh, clean estimator, no cross-talk) plus input-mismatch errors.

## Milestone 4: STA field

- `calibrated_kabsch/calibrated_kabsch/sim/sta_field.py` (new): `STAConfig` (all amplitudes 0 = off, ASSUMED), components rigid / bumps / hysteresis / press, all exactly zero at pose 0, skin only.
- `calibrated_kabsch/tests/sim/test_sta_field.py` (new): test 8 (zero at pose 0, bones untouched, rigid slide recovered exactly, seeds), press and hysteresis timing, config JSON.

## Milestone 5: scripts and checks

- `scripts/make_skel6dof.py` (new): export npz + motion (preset or CSV) + STA config -> `output/skel6dof/skel6dof_<motion>_<gender>_<side>_seed<k>.npz`, with metadata, and a read-back truth check.
- `scripts/write_motion_preset.py` (new): write a preset as a motion CSV (used by run_knee_bend.py, because the SKEL export reads a CSV).
- `configs/sta_default.json` (new): STA settings for the command in the task; every value labelled ASSUMED.
- `scripts/knee_bend_export.py` (modified): optional `--motion` (flexion + hip angles by SKEL parameter name, printed once, fails loudly if missing; runs SKEL in chunks of 46 poses; also saves `skin_w_tibia_chain`, `skin_w_femur`, `motion_table`, `motion_columns`; writes to `output/skel6dof/skel_export_<motion>_<gender>_<side>.npz`) and optional `--out`. Without them the npz content is identical to before (checked against the HEAD version and the existing export).
- `scripts/check_export.py` (modified): 6-DOF mode when `dof_true` exists (truth check replaces 5b and 8; femur length, skin movement and `--recompute` adapted; STA checks added). Hinge-mode output is identical to before (checked on the SKEL and stand-in exports).
- `run_knee_bend.py` (modified): optional `--motion`, `--sta`, `--seed`; with `--motion` runs preset CSV -> SKEL export -> make_skel6dof -> check -> Blender into `output/skel6dof/`. Without them unchanged.
- `calibrated_kabsch/calibrated_kabsch/data/skel.py` (modified): `SKEL6DOF_LABEL`, `is_skel6dof`; `gender_of` and `skin_note` understand `skel6dof_*` file names (otherwise a stand-in file would be labelled SKEL and the 6-DOF label would be missing from trial notes). `true_bone_frames` is unchanged.
- `calibrated_kabsch/calibrated_kabsch/sim/skel6dof.py` (modified): `save_npz`; `OUTPUT_LABEL` now comes from `data/skel.py`.
- `calibrated_kabsch/tests/sim/test_skel6dof_scripts.py` (new): script chain on the stand-in, check_export pass and catch, metadata, file-name helpers.
- `scripts/blender_import_knee.py`: not changed (it reads only keys whose meaning and shape stay the same).

## Milestone 6: end to end

- `calibrated_kabsch/scripts/make_skel6dof_trials.py` (new): dense trial and tattoo-layout trial (true tattoo centres, no rendering) of a 6-DOF npz through the existing pipeline and report, saved under `output/skel6dof/`. It reports instead of crashing when the layout camera cannot see the motion.
- `calibrated_kabsch/calibrated_kabsch/sim/motion_presets.py` (modified): `exam(hip_per_knee=...)`, default unchanged; 0 keeps the hip still so that `tattoo_layout` can see the thigh.
- `scripts/write_motion_preset.py` (modified): `--hip-per-knee` for the exam.
- `calibrated_kabsch/tests/sim/test_skel6dof_on_skel.py` (new): truth exact on a real SKEL 6-DOF file, and only the tibia chain moved; skips without one.
- `calibrated_kabsch/tests/sim/test_motion_table.py` (modified): test for `hip_per_knee`.
- Generated (git-ignored) outputs: `output/skel6dof/*` and `output/calibrated_kabsch/{trials,runs}/skel6dof_exam_fixed_hip_male_right_seed0/`. Nothing in `output/knee_bend/` or `output/standin/` was touched.

## Milestone 7: documentation

- `calibrated_kabsch/README.md` (modified): short "6-DOF SKEL generator" section and the sim/ line in the file tree.
- `docs/SKEL_6DOF.md` (rewritten from the plan): what was built, how to run, output keys, deviations, known limits, runs, tests.
