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

## Setup and tests

From the repo root, with the `.venv` described in the root `CLAUDE.md`:

```
.venv/bin/pip install -e calibrated_kabsch --no-build-isolation --no-deps
.venv/bin/python -m pytest calibrated_kabsch/tests
```

Tests that need a SKEL export skip when there is none.

## Running it

Each script makes a trial (a set of tattoo positions to test on) and runs the estimator on it once:

```
.venv/bin/python calibrated_kabsch/scripts/make_synth_trial.py --noise-mm 1.7     # rigid synthetic motion, all 6 DOF
.venv/bin/python calibrated_kabsch/scripts/make_dense_trial.py --npz output/knee_bend/knee_bend_anim_male_right.npz
.venv/bin/python calibrated_kabsch/scripts/make_rendered_trial.py --npz output/knee_bend/knee_bend_anim_male_right.npz
.venv/bin/python calibrated_kabsch/scripts/make_rigid_trial.py --markers <markers_camera.csv>
.venv/bin/python calibrated_kabsch/scripts/run_demo.py
.venv/bin/python calibrated_kabsch/scripts/make_standin_npz.py                     # SKEL-like npz without SKEL
```

- `make_synth_trial`: cylinders with rigid markers. With no noise the error must be zero.
- `make_dense_trial`: SKEL skin vertices used directly as perfect markers.
- `make_rendered_trial`: the full chain. Places ArUco tattoos on the SKEL skin, renders the knee bend
  in Blender, tracks it with `marker_tracking`, then estimates. Needs Blender and OpenCV.
- `make_rigid_trial`: a real recording of markers on one rigid object. Nothing moves, so everything it
  reports is camera noise.
- `run_demo`: a simulated knee exam with made-up skin drift and a camera model, plus a 3D viewer.

To run the estimator again on a saved trial, for example with other settings:

```
.venv/bin/python -m calibrated_kabsch list
.venv/bin/python -m calibrated_kabsch run --trial skel_male_right --name my_test
```

On SKEL data most of the error comes from SKEL's skinning: the skin slides over bones that stay still.
That is a property of the body model, not real soft-tissue motion, and the outputs say so.

## Where things are

```
calibrated_kabsch/
  calibrated_kabsch/       the Python package
    core/                  the method itself
      rigid_transforms.py    4x4 transforms and the Kabsch fit
      knee_angles.py         T_FT to the six clinical values and back
      segments.py            which tattoo belongs to which bone
      segment_fit.py         fit one segment, or report why it can't
      calibration/           P0 and B0, one file per calibration method
      estimate.py            one frame: fit both segments, then the knee pose
    data/                  turning each data source into a Trial; file formats
    sim/                   synthetic data with known truth
    evaluation/            errors against the truth
    report/                figures and the 3D viewers
    pipeline.py            one run: calibrate, estimate, score, write the run folder
    cli.py                 python -m calibrated_kabsch
  scripts/                 make a trial and run it
  tests/                   same layout as the package
  docs/                    design notes written before this structure
```

Reading order for the method: `core/estimate.py`, then the files it calls. For how a run is put
together: `data/trial.py`, then `pipeline.py`.

`core/` imports nothing from the rest of the package, so the estimator cannot see ground truth.
`tests/test_architecture.py` enforces this and the other import rules:

| Package | May import |
|---|---|
| core | core |
| data | core |
| sim | core, data |
| evaluation | core, data |
| report | core, data, evaluation |
| pipeline | core, data, evaluation |
| cli | everything except sim |

`paths.py` (output locations) may be used by data, sim, report, pipeline and cli. Scripts may import
anything.

## Trials and runs

Every data source becomes a `Trial` (`data/trial.py`): tattoo positions per frame, which tattoo belongs
to which bone, the leg side, and the ground truth when there is one. The estimator only gets the
positions and the segment map.

Outputs are git-ignored:

```
output/calibrated_kabsch/
  trials/<trial>/          the trial: trial.json, markers_camera.csv, segment_map.csv, truth.npz
                           (rendered trials also keep their render/ and tracked/ folders)
  runs/<trial>/<run>/      one run: run.json (settings, date, git commit), calib.json,
                           estimates.csv, errors_*.csv, summary.csv, figures
```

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

## Adding things

- A different fitting method (e.g. robust weights): add it to `FITTERS` in `core/segment_fit.py`, then
  choose it with `--fitter`.
- A real calibration: a new file in `core/calibration/`, registered in `CALIBRATIONS` in `pipeline.py`.
- A calibration that changes with flexion: a `Calibration` whose `reference()` uses the flexion. The
  estimator stays the same.
- A new data source (e.g. a phantom): a module in `data/` that returns a `Trial`, plus a script.
- A new figure: `report/`.

The plan for later versions is in `docs/IMPLEMENTATION_VERSIONS.md`.
