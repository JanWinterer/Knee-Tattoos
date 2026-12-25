# calibrated_kabsch

Estimates the pose of the tibia relative to the femur (3 rotations, 3 translations) from the 3D positions
of skin tattoos on the thigh and shank, as tracked by `marker_tracking`.

## How it works

No body model is fitted, and there is no scaling. The thigh tattoos are treated as one rigid body and
the shank tattoos as another.

1. **Calibration.** At one still pose, record each tattoo's position (P0) and each bone's coordinate
   frame (B0).
2. **Every frame.** Find the rotation and translation that carry the thigh tattoos from P0 to where
   they are now (a Kabsch fit), and assume the femur moved the same way. Do the same for the shank and
   tibia.
3. **Knee pose.** Express the tibia in the femur's frame and convert it to the six clinical values
   (Grood-Suntay): flexion, varus/valgus, internal/external rotation, and medio-lateral,
   anterior-posterior and proximal-distal shift.

In code:

```
M     = kabsch(P0, P_now)              per segment
B     = M @ B0                         bone frame now
T_FT  = inv(B_femur) @ B_tibia         tibia in femur coordinates
values = knee_angles.decompose(T_FT)
```

The bone frames B0 currently come from the simulation's ground truth (the "oracle" calibration). That
only measures how well the tattoos are tracked, so every such result is labelled TRACKING-ONLY. A real
calibration from pointer touches on the bone is planned but not built yet.

## Multi-pose calibration (optional)

`core/calibration/multi_pose/` records the bone frames at several still poses (for example holds at
0/30/60/90 deg) instead of one. Each pose k gives its own B0_k = inv(M_k) @ B_k; their spread is the
cluster sliding over the bone, which no residual can show. During tracking, a first pass with the average
B0 gives a knee pose. A second pass then uses the B0 the chosen mode gives for that pose:

- `reference`: one pose, the single-pose baseline
- `avg`
- `nearest`
- `weighted`: kernel over a distance
- `interp`: over flexion
- `auto`: picked from leave-one-pose-out scores

There are four distances between knee poses (flexion, rotation angle, shank-tattoo displacement in mm,
weighted clinical values). Every part is one file, and the registries in `config.py` turn names into
objects. The bone frames come from the truth, so results are TRACKING-ONLY. The method, the results on
synthetic data and their limits are in `docs/MULTI_POSE_CALIBRATION.md`.

```
python -m calibrated_kabsch run --trial <exam> --calibration multi_pose_oracle --calibration-trial <holds> \
    --multi-pose-mode interp
.venv/bin/python scripts/studies/compare_multi_pose.py    # every variant, holds -> exam trials
.venv/bin/python scripts/studies/make_multi_pose_viewer.py # interactive page of the same comparison
```

## Setup and tests

```
.venv/bin/pip install -e calibrated_kabsch --no-build-isolation --no-deps
.venv/bin/pip install -e viz --no-build-isolation --no-deps       # knee_viz: the figures
.venv/bin/python -m pytest calibrated_kabsch/tests
.venv/bin/python -m pytest viz/tests
```

Tests that need a SKEL export skip when there is none.

## Running it

`scripts/make_trial.py <kind>` makes a trial (a set of tattoo positions to test on), runs the estimator on it once and draws
the figures with `knee_viz`:

```
.venv/bin/python scripts/make_trial.py synth --noise-mm 1.7     # rigid synthetic motion, all 6 DOF
.venv/bin/python scripts/make_trial.py dense --npz output/knee_bend/knee_bend_anim_male_right.npz
.venv/bin/python scripts/make_trial.py rendered --npz output/knee_bend/knee_bend_anim_male_right.npz
.venv/bin/python scripts/make_trial.py rigid --markers <markers_camera.csv>
.venv/bin/python scripts/run_demo.py
.venv/bin/python scripts/make_trial.py standin-npz                     # SKEL-like npz without SKEL
```

- `synth`: cylinders with rigid markers. With no noise the error must be zero.
- `dense`: SKEL skin vertices used directly as perfect markers.
- `rendered`: the full chain. Places ArUco tattoos on the SKEL skin, renders the knee bend
  in Blender, tracks it with `marker_tracking`, then estimates. Needs Blender and OpenCV.
- `rigid`: a real recording of markers on one rigid object. Nothing moves, so everything it
  reports is camera noise.
- `run_demo`: a simulated knee exam with made-up skin drift and a camera model, plus a 3D viewer.
  `--layout <layout trial folder>` puts a layout trial of `make_trial.py skel6dof` (SKEL or stand-in) into
  the same viewer, with simulated camera noise on the true tattoo centres.

To run the estimator again on a saved trial, for example with other settings. `run` writes the numbers
only; `knee_viz report` draws the figures from the run folder (`make run TRIAL=<name>` does both):

```
.venv/bin/python -m calibrated_kabsch list
.venv/bin/python -m calibrated_kabsch run --trial skel_male_right --name my_test
.venv/bin/python -m knee_viz report skel_male_right/my_test
```

On SKEL data most of the error comes from SKEL's skinning: the skin slides over bones that stay still.
That is a property of the body model, not real soft-tissue motion, and the outputs say so.

## 6-DOF SKEL generator (test bench)

SKEL itself only bends the knee about a hinge. `sim/skel6dof.py` moves the tibia chain of a SKEL (or
stand-in) export by one rigid correction per frame, so the knee follows a motion table in all six DOF with
exact truth (`decompose(true_T_FT)` equals the command to about 1e-12). `sim/sta_field.py` adds an optional
skin artefact field whose amplitudes are ASSUMED, not measured. Results are a test bench for the estimator,
not a validation against real tissue. Details, limits and deviations: `docs/SKEL_6DOF.md`.

```
python run_knee_bend.py male right --motion exam --sta configs/sta_default.json     # SKEL (+ Blender scene if found)
python run_knee_bend.py male right --motion exam --sta configs/sta_default.json --no-blender   # no Blender step
python scripts/check_export.py output/skel6dof/skel6dof_exam_male_right_seed0.npz

# without SKEL, on the stand-in:
.venv/bin/python scripts/make_trial.py standin-npz --motion exam
.venv/bin/python scripts/make_skel6dof.py --npz output/skel6dof/skel_export_exam_standin_right.npz \
    --motion exam --sta configs/sta_default.json
.venv/bin/python scripts/make_trial.py skel6dof --npz output/skel6dof/skel6dof_exam_standin_right_seed0.npz
```

Motion presets (`sim/motion_presets.py`): `knee_bend`, `exam`, `screw_home`, `random`, or any motion CSV
(`sim/motion_table.py`).

## Robust per-segment fit (optional)

`core/robust/` can find bad tattoos inside each segment's rigid fit and give them less or no say: a
distance pre-gate (before any fit), a residual gate (after each fit) and Huber or Tukey soft weights. Each
part is switched on its own; all are off by default, and then the estimator is plain Kabsch, bit for bit.
It cannot see the rigid part of the skin artefact (the whole cluster sliding over the bone). The default
numbers are untuned starting values. Details, comparison on synthetic trials and deviations:
`docs/ROBUST_FIT.md`.

```
python -m calibrated_kabsch run --trial <trial> --pregate --residual-gate --weights huber
python -m calibrated_kabsch run --trial <trial> --robust-preset full_tukey
.venv/bin/python scripts/studies/compare_robust.py        # every preset on four stand-in trials
.venv/bin/python scripts/studies/make_robust_viewer.py     # interactive page, every preset on a SKEL 6-DOF npz
```

In Python: `EstimatorConfig(robust=RobustConfig(...))` or `EstimatorConfig(robust=PRESETS['full_huber'])`.

## Where things are

`docs/ARCHITECTURE.md`: data flow, what each package holds, the import rules, and how to add a method, dataset,
artefact or figure. Reading order for the method: `core/estimate.py`, then the files it calls.

## Trials and runs

Every data source becomes a `Trial` (`data/trial.py`): tattoo positions per frame, which tattoo belongs
to which bone, the leg side, and the ground truth when there is one. The estimator only gets the
positions and the segment map.

Outputs are git-ignored:

```
output/calibrated_kabsch/
  trials/<trial>/          the trial: trial.json, markers_camera.csv, segment_map.csv, truth.npz
                           (rendered trials also keep their render/ and tracked/ folders)
  runs/<trial>/<run>/      one run: run.json (format number, settings, date, git commit), calib.json,
                           estimates.csv, errors_*.csv, summary.csv, and what the figures draw:
                           truth.csv, marker_errors.csv, bone_frames.npz, and diagnostics.npz for
                           the viewers (data/run_folder.py). Figures (python -m knee_viz report) go
                           into the same folder, for rendered trials also the 3D viewer.
```

A dataset is a folder with `dataset.json` (name, generator version, config and its hash), `manifest.csv`
(one row per shard: file, body, generator, gender, motion, artefact family, seed, frame count, split tags)
and `shards/<body>__<motion>__<family>__seed<k>.npz`. A shard is one trial plus the record of how it was
made: the body (generator, gender, SKEL betas or stand-in shape, anthropometrics), the artefact families
with their ASSUMED settings, the motion table, and the label. `data/dataset.py` converts both ways
(`shard_from_trial`, `trial_from_shard`) without changing a number, and `check_manifest` checks a folder,
including that every body has exactly one holds shard (motion `calibration_holds`) and that every shard of
a body carries the same body record. `dataset.json` and `manifest.csv` hold no time, so a dataset generated
twice has the same bytes.

Bodies come from `sim/population.py`: `sample_bodies(n, 'standin' | 'skel', seed)` gives each body its own
seed, which draws its shape (stand-in lengths and radii in ASSUMED ranges, or SKEL betas: standard normal
clipped at ±2.5, genders alternating) and its tissue (the artefact coefficients, below). `sim/anthropometrics.py` measures the
eight anthropometrics of `dataset.ANTHROPOMETRICS` on the rest pose of an export: height, thigh and shank
length, thigh and calf girth, knee width, and the tissue thickness under the tattoo patches. A stand-in body
is measured at once; a SKEL body after its export (`population.measured`).

Artefact families (`sim/artefacts/`), every amplitude ASSUMED, one JSON config
each in `configs/artefacts/` whose every note says ASSUMED:

| Kind | Families | Seed |
|---|---|---|
| skin: displacement of the skin vertices, bones untouched, exactly 0 at pose 0 | `linear_rigid` (the sta_field rigid slide, bit for bit), `nonlinear_flexion` (saturating in flexion), `hip_driven` (hip angles only), `hysteresis` (viscoelastic lag: direction and history, dies away in holds), `nonuniform` (smooth non-rigid field), `press` (the sta_field dent) | the body seed's tissue stream |
| markers: recording noise on tattoo centres | `dropout` (bursts), `depth_noise_d456` (along the camera ray, sd 1 mm at 0.65 m times (depth / 0.65 m)²) | the shard seed |
| holds: error of the measured hold bone frames | `frame_error_d0` (one rotation per segment), `hold_touch_noise` (frames refitted from noisy divot touches) | the shard seed |

So every shard of a body (its holds shard included) sees the same tissue, and each shard its own noise
(`registry.make_artefact`). Each family draws from its own child stream, so switching one on or off
changes no other. A skin family's `tissue_link` (default off, for an ablation only) scales its amplitude by
the body's tissue thickness over the average SKEL male's, and its label then says "ASSUMED tissue link".

```
.venv/bin/python -m knee_viz artefacts configs/artefacts      # one PNG per family, 3 stand-in bodies
.venv/bin/python -m calibrated_kabsch artefacts configs/artefacts   # only the figure data (curves.csv)
```

Both write to `output/calibrated_kabsch/artefacts/`. The knee_viz command runs the calibrated_kabsch one
in its own process and draws the saved files.

Datasets come from a dataset config in `configs/datasets/` (keys in `sim/dataset_config.py`):

```
make data-smoke     # = python -m calibrated_kabsch generate --config configs/datasets/smoke.json --overwrite
.venv/bin/python -m calibrated_kabsch generate --config configs/datasets/standin_pop64.json
.venv/bin/python -m calibrated_kabsch generate --config configs/datasets/skel_pop32.json   # SKEL models, local only
```

A config may extend another one and give only what differs. The name and label are always its own:

```json
{
  "name": "skel_pop32_amp15",
  "extends": "skel_pop32_c00",
  "label": "synthetic: ... ASSUMED artefact amplitudes x1.5 of skel_pop32_c00 ...",
  "skin_scale": 1.5
}
```

`skin_scale` multiplies the amplitudes of the skin families, `recording_scale` those of the depth noise and the
dropout; 0 switches them off.

| Config | Bodies | Motions (plus one holds shard per body) | Artefact mixes, one per body in turn |
|---|---|---|---|
| `smoke.json` | 8 stand-in | exam, screw_home | linear_rigid, nonlinear_flexion or hysteresis; each + depth_noise_d456 + dropout |
| `standin_pop64.json` | 64 stand-in | exam, screw_home, random | linear_rigid, nonlinear_flexion, hip_driven or hysteresis; each + nonuniform + press + depth_noise_d456 + dropout |
| `skel_pop32.json` | 32 SKEL | as standin_pop64 | as standin_pop64 |

Per body (`sim/generate.py`, one task of a process pool): the holds shard and one shard per motion, all
with the same artefact mix, so the body has one tissue, and the same tattoos (`sim/shards.py`: 8 per segment
in the tattoo patch region, chosen at the rest pose, markers and truth in the layout camera frame). Skin
families take the body seed, recording families the shard seed. The markers are the true tattoo centres
plus the recording families: no rendering, no tracker, no occlusion. Dropout never removes the calibration
frames (the 0 deg hold, or frame 0). The manifest's split tags are `body:train` or `body:test` (the config's
seeded body split) and `family:<name>` for each family of the mix, for leave-bodies-out and
leave-family-out splits. Output: `output/calibrated_kabsch/datasets/<name>/`, plus `generate.json` (time,
wall time, workers, git state), the one file that differs between two runs. Holds families
(`frame_error_d0`, `hold_touch_noise`) are refused: no dataset has measured hold frames yet.

## Learned correction

`fit` trains the prior on a dataset and saves one model; `estimate` applies it to a trial with the patient's own holds;
`experiment run` compares methods on test bodies, with a 4-fold split by body:

```
.venv/bin/python -m calibrated_kabsch fit --dataset skel_pop32_covered_c00
.venv/bin/python -m calibrated_kabsch estimate --trial <shard or trial> --model <model folder> --holds <holds shard> --out <folder>
.venv/bin/python -m calibrated_kabsch experiment dry-run configs/experiments/e0_strict.json
.venv/bin/python -m calibrated_kabsch experiment run configs/experiments/e0_strict.json
```

A config with a `stress` key disturbs the tracking of the test bodies and writes `stress.csv`: error, share of frames
without an estimate and band coverage per disturbance, level, fit, method and K. The levels are test settings, not measurements:

```
.venv/bin/python -m calibrated_kabsch experiment run configs/experiments/stress_covered.json   # about 4 min
```

`preview` is the quick look at one test body: it fits on the `body:train` bodies, corrects the test body with its holds, and
`knee_viz` draws the correction and the flexion error:

```
.venv/bin/python -m knee_viz preview --body <test body>            # the main dataset, SKEL
.venv/bin/python -m calibrated_kabsch preview [--dataset <name>] --body <id>   # only the numbers
```

SKEL bodies with the strict tattoo placement and the bone kept under the skin (`skel_pop32_covered_c00`, `paths.MAIN_DATASET`)
are the default; `skel_pop32_strict_c00` is the same without the skin repair (`sim/skin_cover.py`). Stand-in datasets are
for tests, CI and quick checks; their label calls them the CI and no-licence fallback. Everything is synthetic with ASSUMED
amplitudes, oracle calibration and simulator holds: TRACKING-ONLY.

## Two kinds of error

When a trial has the true tattoo positions, the error is split in two by running the estimator on
those too:

- estimation error = estimate from the true positions − truth. This is the error of the method itself,
  e.g. skin moving against the bone.
- tracking error = estimate from the tracked positions − estimate from the true positions. This is the
  error the camera adds.

## Conventions

- Transforms are 4x4 arrays. `T_A_B` maps points from frame B into frame A, so `T_FT` is the tibia in
  femur coordinates.
- Metres and radians in code and files. Millimetres and degrees only in reports and in column names
  ending `_mm` / `_deg`.
- Anatomical axes for both legs: X to the subject's right, Y anterior, Z proximal. The bone origins are
  at the knee joint centre.
- Clinical signs are the same for both legs: flexion, varus, internal rotation, lateral shift,
  anterior drawer and distraction are positive.
- Missing data is absent or NaN, never 0.
- Segments are FEMUR, TIBIA or IGNORE. Tattoos in the incision zone are marked not admissible and are
  never used.
- The estimator keeps no state between frames. If a frame can't be estimated it gets NaN and a status;
  an earlier pose is never reused.
- SKEL world: y up, x to the subject's left, z forward. Femur and tibia are bones 1 and 2 (right leg) or
  6 and 7 (left leg).
