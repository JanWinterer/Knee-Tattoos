# Robust per-segment fit (outlier detection and down-weighting)

Step 1 of several residual reduction methods. It finds bad tattoos inside the per-segment rigid fit and
gives them less or no say in the bone pose. Nothing else: no skin-to-bone offset model, no multi-pose
calibration, no temporal filtering.

Code: `calibrated_kabsch/calibrated_kabsch/core/robust/`. Change log: `docs/ROBUST_FIT_CHANGES.md`.

## What it does

Without it, each segment is fitted with plain Kabsch and every tattoo counts the same. One bad tattoo (a
tracker glitch, a tattoo on a skin fold, a wrong id) pulls the whole bone pose.

The robust fit has three methods, one file each in `core/robust/steps/`. Each is switched on its own in
`RobustConfig`; all are off by default. `RobustConfig.steps()` (`config.py`) is the one place that decides
which methods a fit includes; `fit.py` runs whatever steps it is given and knows no method by name.

| Method | Switch | Default | File | Kind |
|---|---|---|---|---|
| Distance pre-gate | `use_distance_pregate` | off | `steps/distance_pregate.py` | before-fit |
| Residual gate | `use_residual_gate` | off | `steps/residual_gate.py` | reweighting |
| Huber weights | `weight_function='huber'` | `none` | `steps/huber.py` | reweighting |
| Tukey weights | `weight_function='tukey'` | `none` | `steps/tukey.py` | reweighting |

A before-fit step has `keep(calibration_points, current_points) -> (n,) bool`. A reweighting step has
`weights(scaled_residuals) -> (n,) in [0, 1]`; the weights of all reweighting steps are multiplied, so a
gate is simply a weight of 0 or 1 and the order of the reweighting steps does not matter.

What `robust_fit` (`fit.py`) does:

1. **Before-fit steps.** Distance pre-gate (if on): for each tattoo, the distances to the other tattoos of
   the segment now are compared with the same distances in the calibration snapshot P0. Distances do not
   depend on the pose, so no fit is needed. Per tattoo, take the median of |distance now - distance at
   calibration| (Δd). A tattoo with Δd above `pregate_factor * scale` is dropped.
2. **Plain Kabsch** on the tattoos left.
3. Only if there is a reweighting step, repeat (iteratively reweighted least squares):
   a. **Residuals**: distance of each tattoo from where the latest fit puts it, mm.
   b. **Robust scale** (`scale.py`): `1.4826 * median(|residual|)`, at least `scale_floor_mm`; u = residual / scale.
   c. **Weights**: the product of every reweighting step's weight. Residual gate: 0 for u above
      `residual_gate_factor`, else 1. Huber: `w = 1` for |u| <= c, `c/|u|` beyond. Tukey:
      `w = (1 - (u/c)^2)^2` for |u| < c, 0 beyond.
   d. **Weighted Kabsch** (`rigid_transforms.kabsch` with weights) on the tattoos with non-zero weight.

   until the pose changes less than `convergence_rotation_deg` and `convergence_translation_mm`, or
   `max_iterations` is reached.

To add a method: a new file in `steps/` with one of the two interfaces, its switch and settings in
`RobustConfig`, one line in `RobustConfig.steps()`. `fit.py` does not change. `RobustFitInfo.dropped_by`
records which step gave which tattoo weight 0, under the step's name.

If fewer than `min_markers` tattoos keep a non-zero weight, or the kept ones lie almost on a line, the
segment fails with `TOO_FEW_AFTER_GATE` or `COLLINEAR_AFTER_GATE` and a NaN pose. It never falls back to the
plain fit.

The same scale rule (1.4826 * median, with the floor) is used by the pre-gate on the per-tattoo median
distance changes.

### Why two gates

- **Distance pre-gate: checks shape, before any fit.** A bad tattoo changes its distances to all
  neighbours; a good tattoo changes only its distance to the bad one. Strength: the bad tattoo cannot
  distort a fit first. Weakness: with 3 or 4 tattoos one bad tattoo changes a large share of all distances
  (2 of 3 with three tattoos), so it is hard to tell which one moved; with 3 it cannot tell at all.
  Found while testing: it only sees the part of a displacement that lies along the directions to the
  other tattoos. A tattoo moved across the cluster (for example out of the skin surface) changes its
  distances only to second order. On the 8-tattoo test cluster, 15 mm along the cluster's long axis gave
  a median distance change of 11.7 mm, 15 mm roughly outward gave 4.9 mm.
- **Residual gate: checks position, after a fit.** Strength: a clear per-tattoo distance in mm, sharpened by
  refitting. Weakness: the first fit already contains the bad tattoo and is pulled towards it, which hides
  part of its error and spreads it onto good tattoos, more so with few tattoos.
- **Together**: the pre-gate removes gross errors (tracker glitches, wrong ids, a tattoo on a skin fold),
  the residual gate cleans smaller deviations on a cleaner fit.

The residual gate is re-evaluated in every iteration, and the scale is computed from every tattoo the
pre-gate kept. A tattoo that a poor early fit dropped can come back once the fit improves.

### Known limit

This handles the non-rigid part of skin motion and gross tracking errors. **The rigid part of the skin
artefact (the whole tattoo cluster sliding over the bone) changes no distance and leaves no residual, so no
residual method sees it.** That is the job of later steps (skin-to-bone offset models). On the stand-in
with the default STA field, which is dominated by the rigid slide (`docs/SKEL_6DOF.md`), no gate rejected
anything (table below).

## How to turn it on

Python:

```python
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.core.robust import RobustConfig
from calibrated_kabsch.core.robust.presets import PRESETS

config = EstimatorConfig(robust=RobustConfig(use_distance_pregate=True, weight_function='huber'))
config = EstimatorConfig(robust=PRESETS['full_tukey'])  # or a named preset
robust = RobustConfig.from_json('my_robust.json')  # or a file (any subset of the fields)
PRESETS['gates_only'].to_json('my_robust.json')  # save settings
```

For one segment: `robust_fit(source_points, target_points, marker_ids, config)` returns the transform and
a `RobustFitInfo` (status, parts that ran, final weight per marker id, rejected ids and which gate rejected
them, iterations, converged, scale, rms of the kept tattoos). `segment_fit.fit_segment_with_info` returns
it inside a `SegmentFit`; `fit_segment` keeps its old 4-tuple.

Command line (every part off unless given; part flags override a preset or a file):

```
python -m calibrated_kabsch run --trial <trial> --pregate --weights huber
python -m calibrated_kabsch run --trial <trial> --robust-preset full_tukey --no-pregate
python -m calibrated_kabsch run --trial <trial> --robust-config my_robust.json --residual-gate-factor 4
```

Flags: `--pregate/--no-pregate`, `--pregate-factor`, `--residual-gate/--no-residual-gate`,
`--residual-gate-factor`, `--weights {none,huber,tukey}`, `--robust-preset <name>`,
`--robust-config <json>`. The settings are printed at the start of the run and saved in `run.json`
(`config.estimator.robust`). The default run name gets `_robust-<preset>` (or
`_robust-<parts>-<hash>` for custom settings), so runs with and without do not overwrite each other.

Presets (`core/robust/presets.py`): `off`, `pregate_only`, `residual_gate_only`, `huber_only`,
`tukey_only`, `gates_only`, `full_huber`, `full_tukey` (full = both gates + the weight function).

Outputs: `estimates.csv` has four new columns, `n_rejected_femur`, `n_rejected_tibia` (tattoos with final
weight 0: dropped by a gate, or a Tukey weight of exactly 0) and `rms_kept_femur_mm`, `rms_kept_tibia_mm`
(rms residual of the tattoos with non-zero weight). `n_markers_*` still counts the tattoos seen and passed
to the fit, and `rms_*_mm` is still over all of them (under the robust pose when it is on). With the robust
fit off, `n_rejected_*` is 0 and `rms_kept_*` equals `rms_*`. The "Tattoos used" panel of `errors.png`
shows the rejected counts when any is non-zero.

## Settings and defaults

**Every default number below is an untuned starting value, not an optimum.**

| Field | Default | Meaning |
|---|---|---|
| `use_distance_pregate` | `False` | distance pre-gate on |
| `pregate_factor` | 3.0 | pre-gate threshold, in scale units |
| `use_residual_gate` | `False` | residual gate on |
| `residual_gate_factor` | 3.0 | residual gate threshold, in scale units |
| `weight_function` | `'none'` | `none`, `huber`, `tukey` |
| `tuning_constant` | `None` | c of the weight function; None = Huber 1.345, Tukey 4.685 |
| `scale_floor_mm` | 1.7 | lower limit of every scale; near the camera noise measured on a real recording (`sim/scenario.NOISE`: 0.5 mm lateral, 1.5 mm depth per axis, about 1.7 mm in 3D) |
| `max_iterations` | 20 | most reweighting iterations |
| `convergence_rotation_deg` | 0.001 | stop when the rotation changes less than this ... |
| `convergence_translation_mm` | 0.001 | ... and the tattoo centroid moves less than this |

Notes on the numbers:
- 1.4826 makes the MAD equal to the standard deviation for one-dimensional normal data. The values here
  are 3D distances (residual norms, distance changes) with ideal value 0, so the MAD is taken about zero.
  For 3D residuals with normal noise sigma per axis the scale comes out at about 2.3 sigma.
- Huber 1.345 and Tukey 4.685 are the usual 95 %-efficiency constants for one-dimensional normal residuals
  scaled by their standard deviation. Here u is a 3D distance over the scale above, so that efficiency
  figure does not carry over exactly.
- The translation change for convergence is measured at the centroid of the segment's tattoos, not at the
  coordinate origin (often the camera, far away).

## Comparison on synthetic trials

`calibrated_kabsch/scripts/compare_robust.py` (outputs in `output/robust_compare/<trial>/`: `table.csv`
with median, p95 and max, `errors_vs_flexion.png`, `settings.json`). Stand-in mesh, exam motion
(160 frames, stress phases at fixed flexion 0, 20 and 90 deg), 12 dense skin-vertex markers per segment,
oracle calibration (TRACKING-ONLY), all presets with their default numbers.

1. `sta_off`: STA off, no noise. The only error source is the stand-in's own skin blending.
2. `sta_on`: STA from `configs/sta_default.json` (ASSUMED amplitudes).
3. `sta_on_noise`: as 2, plus camera noise and rare outliers from `sim/scenario.NOISE` (depth axis assumed
   along world z; dropout not simulated; seed 11).
4. `sta_on_gross`: as 2, plus gross outliers: in 10 % of the frames (16 frames, never the calibration
   frame) one or two tattoos per segment moved by 20 mm in a random direction (seed 0). **These are test
   settings, not measurements.**

**These are tests of the method on synthetic data (stand-in skinning plus an assumed STA field), not
evidence about real tissue.** No thresholds; numbers only. |error| median / max over 160 frames; deg for
flexion, varus, IE; mm for ML, AP, PD. All 160 frames were OK in every row. "rej F/T" = tattoo-frames with
weight 0, femur / tibia.

**1. sta_off**

| preset | rej F/T | flexion | varus | IE | ML | AP | PD |
|---|---|---|---|---|---|---|---|
| off | 0/0 | 0.51/1.54 | 0.02/0.24 | 0.09/0.34 | 0.14/1.71 | 1.23/5.48 | 0.34/1.03 |
| pregate_only | 0/46 | 0.51/1.55 | 0.02/0.29 | 0.09/0.21 | 0.08/1.48 | 1.23/5.47 | 0.34/1.48 |
| residual_gate_only | 0/0 | 0.51/1.54 | 0.02/0.24 | 0.09/0.34 | 0.14/1.71 | 1.23/5.48 | 0.34/1.03 |
| huber_only | 0/0 | 0.51/1.35 | 0.01/0.14 | 0.05/0.15 | 0.14/1.21 | 1.22/4.34 | 0.33/1.49 |
| tukey_only | 0/50 | 0.50/1.02 | 0.01/0.13 | 0.08/0.14 | 0.08/0.77 | 1.20/2.54 | 0.32/1.61 |
| gates_only | 0/46 | 0.51/1.55 | 0.02/0.29 | 0.09/0.21 | 0.08/1.48 | 1.23/5.47 | 0.34/1.48 |
| full_huber | 0/117 | 0.51/1.01 | 0.02/0.14 | 0.08/0.22 | 0.13/0.83 | 1.22/2.49 | 0.33/1.84 |
| full_tukey | 0/118 | 0.50/0.96 | 0.02/0.15 | 0.08/0.22 | 0.13/0.84 | 1.20/2.34 | 0.32/1.69 |

**2. sta_on**

| preset | rej F/T | flexion | varus | IE | ML | AP | PD |
|---|---|---|---|---|---|---|---|
| off | 0/0 | 1.98/6.54 | 0.19/4.10 | 1.94/6.35 | 3.35/13.92 | 0.79/8.72 | 2.29/6.11 |
| pregate_only | 0/0 | 1.98/6.54 | 0.19/4.10 | 1.94/6.35 | 3.35/13.92 | 0.79/8.72 | 2.29/6.11 |
| residual_gate_only | 0/0 | 1.98/6.54 | 0.19/4.10 | 1.94/6.35 | 3.35/13.92 | 0.79/8.72 | 2.29/6.11 |
| huber_only | 0/0 | 1.98/6.43 | 0.20/4.01 | 1.94/6.21 | 3.35/13.43 | 0.64/8.04 | 2.28/6.45 |
| tukey_only | 0/0 | 1.98/6.37 | 0.20/4.01 | 1.94/6.23 | 3.35/13.41 | 0.67/8.23 | 2.27/6.27 |
| gates_only | 0/0 | 1.98/6.54 | 0.19/4.10 | 1.94/6.35 | 3.35/13.92 | 0.79/8.72 | 2.29/6.11 |
| full_huber | 0/0 | 1.98/6.43 | 0.20/4.01 | 1.94/6.21 | 3.35/13.43 | 0.64/8.04 | 2.28/6.45 |
| full_tukey | 0/0 | 1.98/6.37 | 0.20/4.01 | 1.94/6.23 | 3.35/13.41 | 0.67/8.23 | 2.27/6.27 |

**3. sta_on_noise**

| preset | rej F/T | flexion | varus | IE | ML | AP | PD |
|---|---|---|---|---|---|---|---|
| off | 0/0 | 2.04/6.86 | 0.32/4.14 | 2.94/7.38 | 3.32/14.21 | 2.48/9.28 | 2.73/7.54 |
| pregate_only | 3/1 | 2.04/6.86 | 0.32/4.14 | 2.94/7.38 | 3.32/14.21 | 2.23/9.28 | 2.68/7.54 |
| residual_gate_only | 7/0 | 2.04/6.86 | 0.32/4.03 | 2.92/7.38 | 3.32/14.21 | 2.39/9.28 | 2.68/7.54 |
| huber_only | 0/0 | 2.00/6.88 | 0.32/4.11 | 2.90/7.38 | 3.32/14.15 | 2.32/9.27 | 2.66/7.44 |
| tukey_only | 2/0 | 2.00/6.86 | 0.33/4.04 | 2.85/7.38 | 3.33/14.14 | 2.21/9.26 | 2.60/7.47 |
| gates_only | 7/1 | 2.04/6.86 | 0.32/4.03 | 2.92/7.38 | 3.32/14.21 | 2.29/9.28 | 2.68/7.54 |
| full_huber | 10/1 | 2.00/6.88 | 0.33/4.04 | 2.90/7.38 | 3.32/14.15 | 2.20/9.27 | 2.62/7.44 |
| full_tukey | 10/2 | 2.00/6.86 | 0.33/4.04 | 2.85/7.38 | 3.33/14.14 | 2.21/9.26 | 2.60/7.47 |

**4. sta_on_gross**

| preset | rej F/T | flexion | varus | IE | ML | AP | PD |
|---|---|---|---|---|---|---|---|
| off | 0/0 | 2.08/7.47 | 0.28/6.80 | 2.16/7.55 | 3.91/17.33 | 1.14/10.23 | 2.36/12.05 |
| pregate_only | 26/17 | 1.99/6.67 | 0.20/6.80 | 1.90/7.32 | 3.41/16.60 | 0.93/10.23 | 2.18/7.31 |
| residual_gate_only | 22/22 | 1.99/8.16 | 0.20/5.60 | 1.88/6.72 | 3.15/16.98 | 0.83/12.85 | 2.18/12.19 |
| huber_only | 0/0 | 1.98/7.10 | 0.20/4.76 | 1.98/6.65 | 3.63/14.20 | 0.66/10.29 | 2.28/6.94 |
| tukey_only | 28/25 | 1.99/6.94 | 0.20/4.01 | 1.90/6.23 | 3.34/13.41 | 0.70/10.67 | 2.27/6.27 |
| gates_only | 27/22 | 1.99/7.32 | 0.20/5.60 | 1.90/6.35 | 3.34/16.21 | 0.83/12.66 | 2.18/6.19 |
| full_huber | 28/26 | 1.99/6.89 | 0.20/4.01 | 1.90/6.26 | 3.34/13.47 | 0.66/10.34 | 2.28/6.45 |
| full_tukey | 28/26 | 1.99/6.86 | 0.20/4.01 | 1.90/6.25 | 3.34/13.47 | 0.70/10.24 | 2.27/6.27 |

What the numbers show, without judging them:
- `sta_on`: no gate rejected a tattoo, and the soft weights changed the maxima by at most 0.7 mm / 0.5 deg.
  This matches the known limit: the default STA field is mostly a rigid slide.
- `sta_off`: the pre-gate dropped tibia tattoos (46 tattoo-frames) where the stand-in's skin blending
  deforms the shank; the residual gate dropped none. Several maxima fell with Tukey and the full presets
  (AP 5.48 to 2.34-2.54 mm), the PD maximum rose (1.03 to 1.48-1.84 mm).
- `sta_on_gross`: the injected outliers raised the plain-Kabsch maxima against `sta_on` (ML 13.92 to
  17.33 mm, PD 6.11 to 12.05 mm). Tukey alone and both full presets came back close to the `sta_on`
  maxima. The residual gate alone raised two maxima (flexion 7.47 to 8.16 deg, AP 10.23 to 12.85 mm); a
  possible reason is its known weakness (the first fit is pulled towards the outlier, so a good tattoo
  can be dropped), not checked frame by frame.
- In the figures, a preset whose result equals another one's is drawn on top of it and hidden (for
  example `residual_gate_only` equals `off` on `sta_off`).

## Interactive viewer on a SKEL 6-DOF trial

`calibrated_kabsch/scripts/make_robust_viewer.py` writes one HTML page,
`output/robust_viewer/<npz stem>/robust_viewer.html`, that runs every preset on a SKEL 6-DOF npz (default
`output/skel6dof/skel6dof_exam_male_right_seed0.npz`, exam motion, 160 frames) in five scenarios: STA off
(SKEL skinning only), STA on, STA + camera noise, STA + gross outliers (20 mm in 10 % of frames, test
settings) and both. 8 skin-vertex tattoos per segment outside the knee band, oracle calibration
(TRACKING-ONLY). three.js and d3 are inlined, so the page works offline. The scenario trials and one run
folder per scenario and preset (with `diagnostics.npz`) stay under `output/robust_viewer/<npz stem>/`; the
page is built from them (`viz/knee_viz/viewers/robust.py`, numbers in `evaluation/diagnostics.py`).

Views, all following one frame and one "focus" variant, with variants switched on and off as chips:

- 3D leg: skin, true bones, the tibia placed with the estimated knee pose (true size by default; a
  slider can exaggerate the error, and the view then says so), tattoos coloured by what the focus variant did with them, lines from each tattoo to where the
  true bone motion and the fitted motion put it. Per-frame error table, tattoo table, gate thresholds.
- Six knee-pose errors over time, with flexion and the exam phases above them.
- "What a rigid fit can see": per segment, rms skin motion against the bone split into the part absorbed
  into the fitted pose and the residual; and residual against knee error per frame.
- Tattoo x frame heatmap (verdict, weight, residual, pre-gate distance change, skin motion; injected
  outliers marked).
- Summary per scenario (median, p95, max of each error) and detection counts.
- "Try these" cards, each chosen from the numbers of the current file, not by hand.

The heatmap and detection counts call a tattoo "down-weighted" when its weight is below 0.9. This is a
display threshold only; the fit uses the weights as they are.

What it showed on the default file (one synthetic trial, one seed; not evidence about real tissue):

- The thigh tattoos move about 35 mm rms against the femur at 90 deg flexion even with the STA field
  off; SKEL weights thigh skin partly to the pelvis. Most of this is non-rigid and stays in the residual,
  about 10 mm rms is absorbed into the femur pose.
- That large non-rigid thigh motion raises the scale, so the pre-gate threshold on the thigh (factor 3)
  is about 70 to 80 mm while the knee is held at 90 deg (frames 40 to 80) in the scenarios without gross
  outliers, and between about 57 and 116 mm with them. A 20 mm outlier on the thigh in that phase is not
  dropped by the pre-gate.
- Gross outliers (54 injected): pre-gate alone drops 12, residual gate alone 8, full_tukey 17 and gives
  22 more a weight below 0.9; 15 keep a weight of 0.9 or more. No clean tattoo is dropped in this
  scenario. With camera noise added, full_huber and full_tukey drop 2 clean tattoo-frames.
- With STA on and no outliers, Huber or Tukey weights change the error maxima both ways: max flexion
  error 2.09 deg (off) and 3.01 deg (full_tukey), max PD 11.53 mm and 6.40 mm.
- Where the knee error comes from (STA on): moving the true knee point with each estimated bone instead of
  the true one shifts it by up to 15.0 mm (femur) and 17.4 mm (tibia) with plain Kabsch, from fit
  rotation errors of up to 4.4 and 4.6 deg acting over the distance from the tattoos to the knee (thigh
  tattoo centroid about 28 cm away, shank about 20 cm). full_tukey: 10.9 mm (femur) and 19.0 mm (tibia).
  The robust steps move the error by a few mm either way; they do not create it and cannot remove it.
- Choosing the 8 thigh tattoos in a mid-thigh band (150 to 300 mm above the knee) and the shank tattoos
  in a band 150 to 400 mm below it, instead of over the whole segment, did not lower the maximum errors
  (plain Kabsch: 30.6 vs 26.7 mm translation, 8.4 vs 6.7 deg rotation). The thigh skin moves 15 to 48 mm
  against the femur at every height on this model.
- Residual rms and knee rotation error have rank correlation 0.94 for full_tukey with STA on; in a
  scripted exam both grow with flexion, so this is partly a shared driver.

## Deviations from the design, and why

1. **Scale formula.** The design's formula line was cut off in the task text after `1.4826 * median(`.
   Implemented: `1.4826 * median(|values|)`, the MAD about zero, because every value is a distance whose
   ideal value is 0. Centring on the median of the residual norms would measure only their spread, which
   for 3D distances is much smaller than their size, and a gate at 3 scale units would then reject good
   tattoos.
2. **Settings and steps.** The design asks for one flat `RobustConfig`. It is the user-facing,
   JSON-friendly settings; `RobustConfig.steps()` builds one small frozen dataclass per method
   (`DistancePregate`, `ResidualGate`, `HuberWeights`, `TukeyWeights`) that holds that method's own
   settings, and each method only ever sees its own. `scale_floor_mm` is one field (as in the design) used
   by the pre-gate and the residual scale.
3. **Count and collinearity checks inside `robust_fit`.** `robust_fit` got two keyword arguments,
   `min_markers` and `min_spread_m` (defaults 3 and 1 mm, as in `segment_fit`), and checks the kept
   tattoos after the pre-gate and after every residual gate / weight step, before the weighted fit. A
   check only in `fit_segment`, after the loop, would let the loop compute a fit on too few or collinear
   tattoos. `fit_segment_with_info` reads the status from `RobustFitInfo`.
4. **`fit_segment` interface.** New `fit_segment_with_info` and `SegmentFit` dataclass; `fit_segment` keeps
   its 4-tuple and got an optional `robust=None`. With the robust fit on and a fitter other than
   `'kabsch'` it raises a `ValueError` (only `'kabsch'` exists today).
5. **"Weights alone never reject a tattoo outright"** holds for Huber. Tukey gives exactly 0 beyond its
   constant by design; such tattoos count in `n_rejected_*` and `rejected_ids`, but not in
   `pregate_rejected_ids` or `residual_gate_rejected_ids`. Test 8b checks it this way.
6. **Test 3b displaces along the cluster's long axis**, because of the pre-gate weakness found above
   (displacements across the cluster are seen only to second order). A second test records that weakness.
7. **Collinear-after-gate test uses the pre-gate.** With the residual gate alone, the first fit can turn
   about the line of the collinear tattoos and absorb most of the off-line tattoo's displacement, so the
   gate does not fire; that is a test-design limit, not a bug.
8. **Test 1 uses a stored baseline** (`tests/core/robust/data/off_baseline.npz`, recorded with the code
   before any change by `data/make_off_baseline.py`). Bit-exact holds on the same numpy/LAPACK build; on
   another build the SVD may differ in the last bit.
9. **Test files** are named `test_robust_*.py` and share helpers in `robust_test_data.py`, not a
   `conftest.py`: `tests/` has no `__init__.py`, so equal file names in two folders would clash.
10. **Extra CLI forms** `--no-pregate` and `--no-residual-gate`, so a part of a preset can also be switched
    off from the command line.
11. **Comparison trials.** Camera noise: the depth axis is assumed to be world z (the stand-in's anterior
    axis); dropout is not simulated. Gross outliers never touch the calibration frame (a bad P0 is a
    calibration problem, not what this step is about).

## Ideas for next steps (not built)

- Skin-to-bone offset models (A-rep, B-avg, B-interp) for the rigid part of the skin artefact, which this
  step cannot see.
- Multi-pose calibration.
- Temporal filtering across frames (for example a tattoo rejected in many consecutive frames).
- Tuning the factors, floor and constants on real recordings, with an independent reference.
- A pre-gate that also works with 3 or 4 tattoos, for example a leave-one-out rigidity check.
- Weighting by the camera's anisotropic noise (depth worse than lateral) instead of isotropic distances.
- Reporting per-tattoo rejection rates over a trial, as a tracking-quality flag.
