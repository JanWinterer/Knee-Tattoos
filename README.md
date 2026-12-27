# Surgical Tattoos for Knee Arthroplasty

**Topic area:** Computer vision, fiducial markers

## Problem

Robotic-assisted knee surgeries (e.g. MAKO) are more precise than manual surgeries, but require dynamic **tracking of the leg bones via optical markers** which are pinned into the bones. This is necessary for the robotic assistance, but harms the bone.

## Background and motivation

Less invasive would be **visual markers that are applied to the skin**, such as tattoos. However, soft tissue displacement occurs here, and the positions of the markers relative to the bone are not rigid. This makes it tricky to estimate the bone axes.

## Goal

Experimental evaluation of a non-invasive skin-based tracking method for tibia and femur axes.

## Proposed solution

Explore and compare skin-based marker approaches to ground truth data (e.g. using OptiTrack).

## Tasks and objectives

Using an artificial knee, create a prototype which compares skin-based marker precision to ground truth femur and tibia axes.

## Where to read

| To | Read |
|---|---|
| see the result | `make demo-skel` or `make demo` (below) |
| understand or change the code | `docs/ARCHITECTURE.md`: data flow, packages, how to add a method, dataset or figure |
| use the method package | `calibrated_kabsch/README.md` |
| calibrate a leg from touched points, then track it | `wand_calibration/README.md` |
| know what the results say | `docs/plan/STORY.md`, `docs/plan/M8C_RESULT.md` |
| see the state of the work | `docs/plan/PROGRESS.md` (older entries: `docs/archive/`) |

## Demo

> **All results are synthetic.** Simulated skin on simulated bodies, assumed artefact amplitudes, oracle calibration. Research prototype, not clinically valid.

```bash
make setup         # once: .venv and editable installs
make demo-skel     # the demo, from the saved SKEL results, no recompute (about 40 s)
make demo          # fallback without the SKEL licence: tiny stand-in run end to end (about 1 min)
make demo-wand     # calibrate a leg with a wand step by step, then track it; the page above is its second tab
```

`make demo-skel` and `make demo` build the same page, one offline HTML file (`outputs/viz/demo_skel.html`, `outputs/viz/demo_standin.html`), and open it. `make demo-skel` builds it twice, once per skin model: the second file is `outputs/viz/demo_skel_fitted.html`. Add `OPEN=` to build it without opening the browser. Times measured on one Mac.

**Calibrate a leg.** `make demo-wand` opens http://localhost:8765 (stop with Ctrl-C) with two tabs. "Calibrate a leg" shows the whole procedure on a simulated leg: a wand touches landmarks in the opened knee, hold after hold, the scanned bones are laid onto them, then the tattoos alone track the knee. Holds, landmarks, wand, leg and motion can be changed, and every run is calculated on this machine. "Method results" is the page described below, as it was last built. More: `wand_calibration/README.md`.

What the page of `make demo-skel` shows. The selectors at the top (body, motion, tattoo placement, extra holds K, value, methods) drive everything below them.

**Two skin models.** The button "Skin model" at the top left switches between them and keeps the body, the frame and everything else you chose. Keep both files in one folder: they link to each other.

| | Original | Fitted to measured legs |
|---|---|---|
| Page | teal | brown |
| Skin movement | SKEL's skin, plus assumed slides | the same, scaled to skin markers measured on a few real legs |
| Datasets, experiments | `skel_pop32_covered_*`, `e0_covered*`, `stress_covered`, `placement_shift` | `skel_pop32_fitted_*`, `e0_fitted*`, `stress_fitted`, `placement_shift_fitted` |
| Role | the default, all numbers in `docs/plan/STORY.md` | a second opinion, numbers in `docs/SKIN_MODELS.md` |

Bodies, bones, motions and tattoo spots are the same in both. Never mix their numbers in one table without naming the skin model.

| Part | Content |
|---|---|
| Leg in 3D | True and estimated bones, skin and tattoos of one of the 32 test bodies. Playback, camera views, error drawn ×5 or ×10, picture as PNG |
| Values at the frame | Truth, estimate and error of all six DOFs and the joint centre per method, tattoos seen, fit residual, thinnest tissue over the bone (negative: bone outside the skin), whether there is an estimate |
| Tattoos used | Five placements: near the knee, medium (the standard sites), high, very high, spread. Single tattoos on and off, by number or by a click on the leg; the page fits again at once. Error of this body for every placement and for the choice made |
| Values over time | The chosen value with its 95 % band, small charts of all others in three groups: rotation errors, translation errors, other. All values of the motion as CSV |
| Error and holds | RMSE against K: all bodies, the chosen body, and every body side by side |
| Knee angle | Flexion and varus RMSE per range of knee flexion |
| Uncertainty bands | How often the truth falls inside the 68 % and 95 % bands |
| Bad tracking | Camera noise, missing tattoos, outliers and fewer tattoos: error, frames without an estimate, and the 95 % band, for three fits |
| No skin artefacts | The same run with every skin-artefact model switched off |
| Tattoo placement | Error of every placement over all bodies, and what it costs to use a prior trained on another placement |
| Hip angle | An experiment: holds that also vary the hip, and a prior over knee and hip angle, against the usual methods, on a motion where both bend on their own. Its two methods are off at first (button "Methods") |
| Bone under the skin | Errors before and after the skin repair that keeps the bone inside the leg, and the thinnest tissue over the bone of every body |

Every tab offers its numbers as a table and as CSV; the tooltip of the CSV button names the saved run they come from. The page shows titles, controls, charts and numbers only. The findings are in `docs/plan/STORY.md` (original) and `docs/SKIN_MODELS.md` (fitted), with the errors of both skin models.

The page shows the repaired legs (`skel_pop32_covered_c00`: `sim/skin_cover.py` keeps the bone under the skin, reasons in `docs/plan/STORY.md`). The legs before the repair are still there; their page also has a tab "First and strict layout", the first tattoo layout against the strict one:

```bash
.venv/bin/python -m knee_viz explorer --dataset skel_pop32_strict_c00 --e0 e0_strict --coverage e0_strict_coverage \
  --stress stress_strict --sta-off e0_strict_sta_off --out outputs/viz/demo_skel_before_repair.html
```

`make demo-skel` reads saved results. On a machine with the SKEL licence and the datasets they are made with (for each skin model its datasets first, `generate --config <file>`: `configs/datasets/skel_pop32_covered_*.json`, then `skel_pop32_hip_*.json`; `skel_pop32_fitted_{c00,close,high,very_high,spread,sta_off}.json`, then `skel_pop32_fitted_hip_*.json`; times in `docs/plan/PROGRESS.md`, M15c to M15f):

```bash
.venv/bin/python -m calibrated_kabsch viewer-files --dataset skel_pop32_covered_c00 --hip skel_pop32_hip_c00
for p in close high very_high spread; do
  .venv/bin/python -m calibrated_kabsch viewer-files --dataset skel_pop32_covered_$p --hip skel_pop32_hip_$p --only predictions
done
.venv/bin/python -m calibrated_kabsch viewer-files --dataset skel_pop32_fitted_c00 --hip skel_pop32_fitted_hip_c00
for p in close high very_high spread; do
  .venv/bin/python -m calibrated_kabsch viewer-files --dataset skel_pop32_fitted_$p --hip skel_pop32_fitted_hip_$p --only predictions
done
for e in e0_covered e0_covered_coverage e0_covered_sta_off stress_covered placement_shift \
         e0_fitted e0_fitted_sta_off stress_fitted placement_shift_fitted; do
  .venv/bin/python -m calibrated_kabsch experiment run configs/experiments/$e.json
done
```

How to read it (the page itself does not repeat this; its data block carries the labels):
- **SYNTHETIC**, **ASSUMED amplitudes**, **TRACKING-ONLY** for every number: no real leg; artefact sizes assumed, not measured; holds and the reference calibration use the true bone poses.
- **Stand-in demo** (only `make demo`, named in the title): simple stand-in bodies, not SKEL. Tabs this run has no data for say "Not shown".
- How far a number may be used: flexion **REPORT**, varus **QUALIFY**, internal rotation **CHANGE ONLY**, translations and the joint centre **WITHHOLD**. The headline is flexion. The joint centre and the translations are a diagnostic display, not a result.
- The **angle-space floor** (CALIB_ORACLE) is a reference fitted with the truth, never a result.

## Synthetic knee bend

First, in-silico experiment: the [SKEL](https://github.com/MarilynKeller/SKEL) body model bends one knee from 0° to 90°, and the skin and bones are exported to an animated Blender scene.

### How it works

1. **Pose the body.** SKEL takes 46 joint angles. All are 0 (standing) except the chosen knee, which goes from 0° to 90° in 2° steps: 46 poses. *(`scripts/knee_bend_export.py`)*
2. **Generate skin and bones.** For each pose SKEL returns the skin mesh, the bone meshes, the joint centres and each bone's position and orientation (average body shape). *(`scripts/knee_bend_export.py`, model loaded by `scripts/skel_setup.py`)*
3. **Keep one leg.** Only the skin and bones of the chosen leg are kept. The same vertices are kept in every pose, in the same order. *(`scripts/knee_bend_export.py`)*
4. **Save the ground truth.** Everything is saved in a `.npz` file and checked automatically. *(`scripts/knee_bend_export.py`, checked by `scripts/check_export.py`)*
5. **Build the Blender scene.** Blender reads the `.npz`, creates the `Skin` and `Bones` objects, and stores each pose as a shape key: frame n = pose n. *(`viz/blender/blender_import_knee.py`)*

`run_knee_bend.py` runs all of these in order.

### Setup

Needs Python 3.12, git and [Blender](https://www.blender.org/download/) (Blender only for the scene step; see below)

```bash
python3.12 -m venv .venv            # Windows: py -3.12 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

SKEL model files: register at https://skel.is.tue.mpg.de, download `skel_models_v1.1.zip`, and put `skel_female.pkl` and `skel_male.pkl` in `models/skel/`. They are licensed for non-commercial research only, so `models/` is git-ignored and each person downloads their own copy.

### Run

From the repo root, with the environment active:

```bash
python run_knee_bend.py male right      # one case: male|female, right|left
python run_knee_bend.py all             # all four cases
```

Each case runs three steps and stops at the first error:

1. `scripts/knee_bend_export.py`: SKEL poses → `output/knee_bend/knee_bend_anim_<gender>_<side>.npz`
2. `scripts/check_export.py`: validates the `.npz` (shapes, NaNs, topology, angles, rigid bones)
3. `viz/blender/blender_import_knee.py`: `.npz` → `output/knee_bend/knee_bend_<gender>_<side>.blend`

Without Blender (not found, or `--no-blender`), step 3 is skipped with a message; the `.npz` is still written and checked:

```bash
python run_knee_bend.py male right --no-blender
```

Other bodies than SKEL's average one (body population, `calibrated_kabsch/sim/population.py`): `--betas-seed K` draws the 10 SKEL betas from body seed K (standard normal, clipped at ±2.5; `--betas-std` scales them before the clip), `--betas b0,b1,...` gives them directly (each within ±2.5, with `--body-id`). The body's name (`--body-id`, default `b<K>`) goes into every file name before the gender, so the average body's files stay as they are:

```bash
python run_knee_bend.py female right --betas-seed 7 --no-blender   # -> output/knee_bend/knee_bend_anim_b7_female_right.npz
```

`output/` is git-ignored; everything in it can be regenerated.

### Outputs

**Blender scene:** objects `Skin` and `Bones` (femur beige, tibia blue), camera and lights. The animation uses absolute **shape keys**, one per SKEL pose, not an armature. **Frame n = SKEL pose n** (frames 0–45 = knee 0°, 2°, …, 90°), with no interpolation between frames. Vertex order is the same in every frame, so a point on the skin keeps its index throughout the motion.

**Open the scene:** From the terminal:

```bash
open output/knee_bend/knee_bend_male_right.blend                                                           # macOS
```

**Ground truth (`.npz`, one row per pose):**

| Array | Shape | Content |
|---|---|---|
| `knee_deg` | (46,) | knee flexion [deg] |
| `poses` | (46, 46) | full SKEL pose vector [rad], names in `pose_param_names` |
| `skin_verts`, `skin_faces` | (46, V, 3), (F, 3) | skin of the chosen leg [m] |
| `bone_verts`, `bone_faces`, `bone_label` | (46, V, 3), (F, 3), (V,) | bones of the chosen leg, SKEL bone index per vertex |
| `joints` | (46, 24, 3) | all SKEL joint centres [m], names in `joint_names` |
| `bone_transforms` | (46, 24, 4, 4) | rigid bone-to-world transform of every SKEL bone (femur 1/6, tibia 2/7 for right/left) |
| `gender`, `side`, `betas`, `trans` | | model configuration (`betas` = 0: average body) |
| `height_m` | () | standing height of the whole body at the zero pose [m] (exports from M5 on) |
| `body_id` | () | the body's name, only for a named body (`--body-id` or `--betas-seed`; exports from M6 on); the skel viewer shows it |

Units: metres. Coordinates: SKEL's y up, x towards the subject's left, z forward. The Blender scene uses z up: Blender (x, y, z) = SKEL (x, −z, y).

### Known limitations

The following limitations are based on the SKEL model described by [Keller et al. (2023)](https://doi.org/10.1145/3618381):

- **Simplified knee kinematics.** SKEL uses a simplified hinge joint for the knee (Sec. 5.2). Consequently, it does not explicitly reproduce the full coupled rotations and translations of a real knee joint.
- **Limited soft-tissue realism.** The skin mesh deforms with the skeletal pose using linear blend skinning and pose-dependent corrections. However, muscles, fat, and skin sliding relative to the bones are not explicitly simulated using a physical soft-tissue model.
- **Skin deformation artefacts.** SKEL inherits pose-dependent deformation corrections from SMPL, which the authors acknowledge can produce artefacts in extreme poses (Sec. 5.2).

## References

- Keller, M., Werling, K., Shin, S., Delp, S., Pujades, S., Liu, C. K., & Black, M. J. (2023). From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital Humans. *ACM Transactions on Graphics*, 42(6), Article 553. https://doi.org/10.1145/3618381. Code: https://github.com/MarilynKeller/SKEL
- Coburn, K., Velhal, M., Goenezen, S., & Liang, H. (2023). Digital image correlation through surface patterning of skins to monitor knee motion. *Biotribology*, 35, 100251.
- Zamora, R., Punt, S. E., Christman-Skieller, C., Yildirim, C., Shapton, J. C., & Conrad 3rd, E. U. (2019). Are skin fiducials comparable to bone fiducials for registration when planning navigation-assisted musculoskeletal tumor resections in a cadaveric simulated tumor model? *Clinical Orthopaedics and Related Research*, 477(12), 2692.
- Tsukada, S., Ogawa, H., Nishino, M., Kurosaka, K., & Hirasawa, N. (2019). Augmented reality-based navigation system applied to tibial bone resection in total knee arthroplasty. *Journal of Experimental Orthopaedics*, 6(1), 44.
- Tsukada, S., Ogawa, H., Nishino, M., Kurosaka, K., & Hirasawa, N. (2021). Augmented reality-assisted femoral bone resection in total knee arthroplasty. *JBJS Open Access*, 6(3), e21-00001.
- Ancillao, A., Aertbeliën, E., & De Schutter, J. (2021). Effect of the soft tissue artifact on marker measurements and on the calculation of the helical axis of the knee during a gait cycle: A study on the CAMS-Knee data set. *Human Movement Science*, 80, 102866.
- Rath, B., Huber, T., Kamper, M., Beckmann, J., Hirschmann, M. T., Hammer, N., & Ullmann, D. (2026). Feasibility and accuracy of intraoperative 3D surface scanning to assess femoral component alignment relative to the native distal femoral articular surface in total knee arthroplasty. *Knee Surgery, Sports Traumatology, Arthroscopy*.
- Agarwal, B. B. (2009). Tattoo: a navigational tool, a lighthouse for biomolecular level precision in surgical endoscopy. Newton's apple or Eve's? *Surgical Endoscopy*, 23(5), 1166-1167.