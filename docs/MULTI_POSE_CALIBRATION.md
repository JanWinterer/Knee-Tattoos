# Multi-pose calibration

Code: `calibrated_kabsch/calibrated_kabsch/core/calibration/multi_pose/`. Change log:
`docs/MULTI_POSE_CALIBRATION_CHANGES.md`.

## Why

The single-pose calibration records the tattoos (P0) and the bone frames (B0) at one still pose. When the
whole tattoo cluster slides over the bone as the knee bends (the rigid part of the skin artefact), the
Kabsch fit follows the cluster, and the error goes straight into the bone pose. No residual shows it: the
tattoos still agree with each other (`docs/ROBUST_FIT.md`, "what it cannot do").

If the bone frames are also known at a few more poses, each pose k gives its own bone frame in the
cluster's terms:

```
M_k   = kabsch(P0, P_k)          cluster motion from the reference pose to pose k, per segment
B0_k  = inv(M_k) @ B_k           the B0 that would make pose k exact
```

Without a slide every B0_k is the same. Their spread is the slide the poses saw. In the default synthetic
data it is 0.7 to 2.3 deg and 2.2 to 8.7 mm per pose and segment, relative to the average
(`output/multi_pose_compare/calibration.json`). During tracking, the method picks or blends the B0_k that fit the current knee pose.

B_k comes from the simulation's truth (the "oracle", plan choice C4), so every result is TRACKING-ONLY,
as with the single-pose oracle. P0 stays the reference pose's snapshot, so the tattoo fit of each frame is
unchanged; only B0 changes.

## How a frame is estimated

`core/estimate.py` does two passes when the calibration depends on the pose:

1. Fit both segments as before. Use the **average** B0 (B-avg, `mean_pose` over the poses) for a first
   knee pose `T_FT_first_pass`.
2. Ask the active mode for B0 at `T_FT_first_pass`, then compute the bone frames and the knee pose again
   with the same fits.

A single-pose calibration does one pass and gives the same numbers as before, bit for bit (checked on 128
arrays: largest difference 0.0). The results table gains `flexion_first_pass_deg`,
`nearest_calibration_pose`, `flexion_to_nearest_pose_deg` and `outside_calibrated_flexion`, but only for
multi-pose runs.

The calibration poses' own knee poses `T_k` are computed the same way as the first pass, with B-avg.
Distances therefore compare like with like.

## The parts

Each part is a small class in its own file. Names map to classes only in the registries of `config.py`.

### Modes (`modes/`): which B0 for the current knee pose

| mode | B0 used | settings |
|---|---|---|
| `reference` | B0 of one pose (`reference_pose`, default 0). The single-pose baseline: with pose 0 = the oracle's window it gives the oracle's numbers | `reference_pose` |
| `avg` | average of all B0_k (B-avg) | none |
| `nearest` | B0_k of the closest pose | `distance` |
| `weighted` | weighted average of all B0_k, weights from a kernel of the distance | `distance`, `kernel`, `kernel_bandwidth`, `inverse_distance_power` |
| `interp` | interpolation between the two poses on either side in flexion: Slerp for the rotation, a straight line for the origin. Outside the calibrated range the end pose is used (no extrapolation). Poses at the same flexion are averaged first | none (always flexion) |
| `auto` | whatever the selector picks | `selector` and its settings |

### Distances (`distances/`): how close two knee poses are

All take the current knee pose T (4x4) and the calibration poses T_k (K,4,4) and return K distances.

| distance | formula | units |
|---|---|---|
| `flexion` | \|θ(T) − θ(T_k)\| (Grood-Suntay flexion) | deg |
| `rotation_geodesic` | angle of R_kᵀ R | deg |
| `point_displacement` | rms over the shank tattoos p (tibia frame) of \|T p − T_k p\|. With E = T_k⁻¹ T, c and C the mean and covariance of p: \|(R_E − I)c + t_E\|² + tr((R_E − I)ᵀ(R_E − I) C) | mm |
| `weighted_dof` | sqrt(Σ_j ((v_j(T) − v_j(T_k)) / s_j)²) over the clinical values named in `dof_scales` | scale units |

`point_displacement` answers "how far would the shank tattoos be from where they were at pose k": it
mixes rotation and translation in one physical unit. `rotation_geodesic` ignores translation;
`weighted_dof` needs a scale per value, set by the user.

### Kernels (`kernels/`): distance to weight, for `weighted`

| kernel | weight | note |
|---|---|---|
| `gaussian` | exp(−(d² − d_min²) / 2h²) | shifted by the smallest distance, so far poses do not all underflow to 0 |
| `inverse_distance` | (d_min / d)^p | a zero distance gives that pose all the weight |

### Leave-one-pose-out check (`leave_one_out.py`)

For each held-out pose k: drop it, recompute the knee poses with the smaller table's average, ask the mode
for B0 at pose k's knee pose, and compare with the actual B0_k (rotation in deg, origin distance in mm;
the origin is at the knee). `held_out='inner'` (default) holds out only poses strictly inside the
calibrated flexion range, so with 4 poses at 0/30/60/90 the score rests on 2 poses (30 and 60). That is
little: a mode can win by luck. With 2 poses nothing is held out, every score has `n_predicted = 0`, and
`auto` falls back to `fallback_mode` (plan choice C5). `run.json` lists the scores, so the fallback can
be seen there.

### Selectors (`selectors/`): what `auto` picks

| selector | picks |
|---|---|
| `fixed` | always `fixed_mode` |
| `lowest_loo_error` | the candidate with the smallest leave-one-pose-out error (`selector_metric`: `translation_mm` or `rotation_deg`); ties go to the first listed |
| `design_rule` | `pass_mode` when interp's leave-one-out errors are below both thresholds, else `fail_mode`. The thresholds have **no default**: they must come from a noise-only simulation (not done yet), and building it without them is an error |

## Swapping and adding variants

- **Settings.** `MultiPoseConfig` is one flat, frozen dataclass, saved as JSON (`to_json`/`from_json`),
  checked on creation. `dataclasses.replace(config, mode='weighted', kernel_bandwidth=10.0)` gives a
  variant.
- **Without recalibrating.** `calib.with_config(other_config)` rebuilds the modes, scores and active mode
  on the same poses. `calib.with_mode(any_object, name)` makes any object with
  `reference_frame(segment, knee_pose, poses) -> (4,4)` the active mode, for example a new idea in a test.
- **A new mode, distance, kernel or selector.** Write its file in the matching folder and add one entry to
  `MODES`, `DISTANCES`, `KERNELS` or `SELECTORS` in `config.py`, plus its settings as config fields. The
  command line and the comparison script read the registries, so they pick it up.

## Using it

Python:

```python
from calibrated_kabsch.core.calibration.multi_pose import MultiPoseConfig

config = pipeline.RunConfig(calibration='multi_pose_oracle', multi_pose=MultiPoseConfig(mode='interp'))
result = pipeline.run(exam_trial, config, calibration_trial=holds_trial)  # holds_trial.calib_poses set
```

Command line (`--calibration multi_pose_oracle`):

```
python -m calibrated_kabsch run --trial <exam> --calibration multi_pose_oracle \
    --calibration-trial <holds> [--calib-poses "0-9;25-34;50-59;75-84"] \
    --multi-pose-mode weighted --pose-distance point_displacement --kernel gaussian --kernel-bandwidth 60
```

`--multi-pose-config <json>` starts from a settings file; the flags win over it. `--calib-poses` sets the
frames of each pose (default: the calibration trial's `calib_poses`, saved in `trial.json`). Run names
get the mode label plus a hash of every setting, and `_calibrated-on-<trial>` when a calibration trial is
given.

## Data

Calibration holds (plan choices C1 and C2): the `calibration_holds` motion preset
(`sim/motion_presets.py`), 1 s still holds at 0, 30, 60 and 90 deg joined by 1.5 s moves, 10 fps, the hip
flexing by half the knee flexion as in `exam`, no stress and no hand press. These are test settings.
`calibration_hold_frames()` gives the frames of each hold. Frame 0 is the same rest pose as the exam's;
the generated npz has the same skin, bones and joints at frame 0 as both exam npz files (largest
difference 0.0).

```
python scripts/write_motion_preset.py calibration_holds
python scripts/knee_bend_export.py --gender male --side right \
    --motion output/skel6dof/motion/calibration_holds.csv \
    --out output/skel6dof/skel_export_calibration_holds_male_right.npz
python scripts/make_skel6dof.py --npz output/skel6dof/skel_export_calibration_holds_male_right.npz \
    --motion calibration_holds --seed 0 --sta configs/sta_default.json \
    --out output/skel6dof/skel6dof_calibration_holds_male_right_seed0.npz
```

**What the evaluation can and cannot show.** The STA field (`sim/sta_field.py`) is a function of the
pose (flexion and hip angles), the hand press and the sign of the flexion speed (hysteresis). The
calibration therefore sees exactly the skin the exam shows wherever the exam is still, unpressed, and at
a calibrated flexion with the same hip angle. At the exam's 90 deg frames the skin differs from the 90 deg
hold only by the hand press: 5.15 mm while pressed, 0.0 when released. So the exam trial tests:

- the flexions between the holds,
- the hand press during the stress tests,
- hysteresis while moving.

It does not test a calibration made on a different day, with a different hip, or with tissue that
changes over time. The `exam_fixed_hip` trial keeps the hip still while the holds flex it, so its skin
slides differently at the same knee pose. That is the hip mismatch case.

## Results on synthetic data

`calibrated_kabsch/scripts/compare_multi_pose.py`. Calibration on the holds trial; dense skin-vertex
trials, 8 markers per segment; robust fit off; 160 exam frames, all OK. |error| median / max per value,
deg or mm. All 29 variants are in `output/multi_pose_compare/<trial>/table.csv`, with figures. These are
tests of the method on SKEL skinning plus an ASSUMED STA field, not evidence about real tissue, and there
are no pass/fail thresholds.

**Exam, hip flexing as in the holds:**

| variant | flexion | varus | ie | ml | ap | pd |
|---|---|---|---|---|---|---|
| reference(pose 0) = single pose | 0.68 / 2.09 | 0.46 / 4.46 | 1.28 / 5.19 | 0.52 / 13.06 | 8.39 / 22.31 | 2.88 / 11.53 |
| avg | 0.80 / 1.16 | 0.64 / 1.98 | 1.97 / 3.38 | 3.55 / 8.18 | 9.28 / 13.77 | 2.76 / 7.30 |
| nearest(flexion) | 0.17 / 0.49 | 0.07 / 0.31 | 0.40 / 1.38 | 0.36 / 3.61 | 1.38 / 5.13 | 0.58 / 3.41 |
| weighted(flexion, gaussian 20) | 0.09 / 0.24 | 0.10 / 0.26 | 0.18 / 1.24 | 0.76 / 2.28 | 0.99 / 2.42 | 0.78 / 2.40 |
| weighted(point_displacement, gaussian 60) | 0.08 / 0.22 | 0.06 / 0.15 | 0.13 / 0.91 | 0.50 / 1.30 | 0.53 / 1.96 | 0.45 / 1.56 |
| interp(flexion) | 0.06 / 0.22 | 0.03 / 0.11 | 0.04 / 0.65 | 0.23 / 0.71 | 0.41 / 1.85 | 0.17 / 0.98 |
| auto (picked interp) | same as interp | | | | | |

**Exam, hip still (hip mismatch):**

| variant | flexion | varus | ie | ml | ap | pd |
|---|---|---|---|---|---|---|
| reference(pose 0) = single pose | 2.61 / 9.05 | 0.33 / 2.63 | 0.61 / 3.54 | 2.49 / 5.21 | 1.40 / 17.69 | 6.28 / 16.95 |
| avg | 1.47 / 7.94 | 0.33 / 0.77 | 2.05 / 2.31 | 5.66 / 7.79 | 13.50 / 16.64 | 5.08 / 21.73 |
| nearest(flexion) | 1.80 / 6.87 | 0.24 / 2.46 | 1.12 / 3.19 | 2.87 / 13.64 | 8.22 / 17.34 | 2.96 / 28.62 |
| weighted(flexion, gaussian 20) | 1.87 / 6.98 | 0.12 / 2.31 | 0.76 / 1.90 | 3.37 / 12.24 | 6.61 / 13.83 | 3.42 / 27.61 |
| weighted(point_displacement, gaussian 60) | 1.83 / 6.90 | 0.17 / 2.42 | 0.85 / 2.19 | 3.14 / 12.93 | 7.29 / 14.70 | 3.01 / 28.38 |
| interp(flexion) | 1.87 / 6.87 | 0.17 / 2.46 | 0.76 / 2.11 | 2.96 / 13.30 | 7.06 / 14.22 | 2.92 / 28.62 |
| auto (picked interp) | same as interp | | | | | |

**Holds evaluated on themselves (circular; a check that the code does what it should):**

| variant | flexion | varus | ie | ml | ap | pd |
|---|---|---|---|---|---|---|
| reference(pose 0) | 1.11 / 2.04 | 1.18 / 4.05 | 2.20 / 4.53 | 1.31 / 10.29 | 14.73 / 21.95 | 2.79 / 11.45 |
| interp(flexion) | 0.01 / 0.04 | 0.01 / 0.11 | 0.02 / 0.13 | 0.17 / 0.59 | 0.02 / 0.37 | 0.03 / 0.76 |

What this shows, and what it does not:

- When the calibration poses see the same kind of skin slide as the trial (same hip coupling), the local
  modes remove most of the slide in this model: the largest AP error falls from 22.3 mm (single pose) to
  1.9 mm (interp). This is close to the best case, because here the slide depends only on the pose and
  the holds cover the exam's pose path.
- When the hip moves differently from the calibration (fixed hip), the knee pose cannot tell: T_FT does
  not contain the hip angle. Every distance on T_FT then picks the B0_k of a pose whose skin slid in
  another way. The result is mixed. For interp against the single pose, the largest flexion error falls
  from 9.05 to 6.87 deg, but the AP median rises from 1.40 to 7.06 mm and the largest PD error from 17.0
  to 28.6 mm. avg is no safe middle either (PD max 21.7 mm). Multi-pose calibration is only as good as the match between the
  calibration's poses and the trial's.
- `auto` picked interp in both trials, because its leave-one-out score uses only the calibration data
  (2 held-out poses). It cannot see a mismatch between the calibration and the trial.
- The four distances give almost the same `nearest` result here, because the holds differ only in flexion
  (and the hip, which the distances cannot see). They would differ for calibration poses that also vary in
  rotation or varus.

## Interactive viewer

```
.venv/bin/python calibrated_kabsch/scripts/make_multi_pose_viewer.py   # -> output/multi_pose_viewer/multi_pose_viewer.html
```

One self-contained page (about 9 MB, plus about 0.9 MB of inlined three.js and d3; it works offline), with the
same trials and the 29 variants of `compare_multi_pose.py`. The script also keeps the evaluation trials and one
run folder per trial and variant (with `diagnostics.npz`) under `output/multi_pose_viewer/`; the page is built
from those files. It shows:

- the leg in 3D, with the focus variant's and the single pose's estimated tibia on the true femur.
- per tattoo, the skin motion against the bone since the 0° pose, and the part the variant's bone frame
  still leaves unexplained.
- which calibration poses each variant uses at each frame (the modes' `pose_weights`), with the
  first-pass flexion.
- the error against time or against flexion.
- the rigid slide each variant leaves in the pose: rms of M·P0 − X·P0 with X = B_true·inv(B0_used).
- the spread of the calibration poses and the leave-one-pose-out scores.
- a sortable table of all variants.

The "Try these" cards pick their frames from the numbers. Code: `viz/knee_viz/viewers/multi_pose.py`,
`viz/knee_viz/templates/multi_pose.html`, the numbers in `calibrated_kabsch/evaluation/diagnostics.py`. Plan choice C6 (a calibration selector in the robust viewer)
is replaced by this separate page.

## Plan choices

| | choice |
|---|---|
| C1 | separate calibration-holds motion, same subject and STA seed; evaluate on the exam trials |
| C2 | 4 poses, at 0/30/60/90 deg |
| C3 | interp over flexion only |
| C4 | oracle B_k only (no pointer calibration yet) |
| C5 | with 2 poses, `auto` falls back to avg; the empty scores in `run.json` show it |
| C6 | built as a separate page instead of a selector in the robust viewer ("Interactive viewer") |
| C7 | the pose fits use the run's `RobustConfig` |
| C8 | flexion is the default distance; all four are built |
| C9 | Gaussian kernel by default, swappable (`kernel`) |
| C10 | `auto` uses a pluggable selector (`selector`) |

## Open

- B_k from a real calibration (pointer touches) instead of the truth.
- The design-rule thresholds need a noise-only simulation.
- A distance that sees the hip, for example from the femur's pose relative to the camera or pelvis.
  T_FT alone cannot see it (fixed-hip result above).
- One second pass only: B0 is looked up at the first-pass knee pose, which used B-avg, and the lookup is
  not repeated.
- `with_config` cannot change `reference_pose`, because P0 would change; calibrate again for that.
