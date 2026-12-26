# Review guide for the branches `slim-down`, `realistic-skin` and `wand_calibrated`

This guide helps you check the clean-up before anything is merged. All three are on GitHub; each one builds on the one before. `prototype/learned-correction`, `skel-6dof` and `main` are unchanged.

All results are synthetic, with ASSUMED artefact amplitudes and an oracle calibration (TRACKING-ONLY). Nothing here is clinically valid.

## The short version

- **The estimator gives the same numbers as before.** 75 reference files from before the clean-up are equal; five of them have the same lines in another order.
- **The code is better sorted, but not shorter.** The clean-up removed about as much as it added in structure. The stress tests, the demo page and their tests then added about 700 lines. See [Size](#size).
- **New: one demo page** with every value of all 32 test bodies.
- **New: stress tests** that show where the method breaks under bad tracking.
- **You need to decide three things.** See [Decisions](#decisions-for-you).

## 1. Look at the demo first

```bash
make demo-skel     # builds outputs/viz/demo_skel.html and demo_skel_fitted.html, opens the first, about 40 s
```

The selectors at the top (body, motion, K, value, methods) drive everything below them. The table in the [README](../README.md#demo) says what each part shows. The [demo script](plan/DEMO_SCRIPT.md) is a 5-minute talk along the page.

Three things to try:

1. Click a row in the value table. The two large charts switch to that value.
2. Choose K = 0, then K = 1. The green and blue curves drop towards zero error.
3. Open the tab "Bad tracking" and switch between the three fits. Watch "Fewer tattoos" at 4.

## 2. Read the code

Start with [ARCHITECTURE.md](ARCHITECTURE.md), one page. Then follow one recording through the code. All paths are below `calibrated_kabsch/calibrated_kabsch/`.

**A. From tattoos to knee angles** (the method without learning)

| Read | Question it answers |
|---|---|
| [data/trial.py](../calibrated_kabsch/calibrated_kabsch/data/trial.py) | What is a recording? `Trial` holds tattoo positions, `Truth` the true bones |
| [core/calibration/base.py](../calibrated_kabsch/calibrated_kabsch/core/calibration/base.py), [oracle.py](../calibrated_kabsch/calibrated_kabsch/core/calibration/oracle.py) | Where was each tattoo (P0) and each bone (B0) at the still pose? |
| [core/rigid_transforms.py](../calibrated_kabsch/calibrated_kabsch/core/rigid_transforms.py): `kabsch` | Which rotation and shift carry the old positions onto the new ones? |
| [core/segment_fit.py](../calibrated_kabsch/calibrated_kabsch/core/segment_fit.py): `fit_segment_with_info` | When is a fit refused (too few tattoos, tattoos on a line)? |
| [core/estimate.py](../calibrated_kabsch/calibrated_kabsch/core/estimate.py): `estimate_frame` | How do two segment fits become one knee pose? **The central function** |
| [core/knee_angles.py](../calibrated_kabsch/calibrated_kabsch/core/knee_angles.py): `decompose` | How does the pose become six clinical values? |

**B. The learned correction**

| Read | Question it answers |
|---|---|
| [learning/targets.py](../calibrated_kabsch/calibrated_kabsch/learning/targets.py) | What is learned? The step from the Kabsch bone pose to the true one |
| [learning/holds.py](../calibrated_kabsch/calibrated_kabsch/learning/holds.py) | What does a calibration hold add? `holds_only`, `prior_plus_holds` |
| [learning/fit_population.py](../calibrated_kabsch/calibrated_kabsch/learning/fit_population.py) | How do many bodies become one prior? |
| [core/correction/residual.py](../calibrated_kabsch/calibrated_kabsch/core/correction/residual.py) | Straight lines through the holds plus a learned residual: the main method |
| [learning/tuning.py](../calibrated_kabsch/calibrated_kabsch/learning/tuning.py), [learning/noise.py](../calibrated_kabsch/calibrated_kabsch/learning/noise.py) | How strong is the prior, and how wide is the 95 % band? |
| [core/correction/calibration.py](../calibrated_kabsch/calibrated_kabsch/core/correction/calibration.py) | How does the estimator apply it? |

**C. Testing it**

| Read | Question it answers |
|---|---|
| [experiments/evaluate.py](../calibrated_kabsch/calibrated_kabsch/experiments/evaluate.py) | The only loop over folds, bodies, methods and K, 85 lines |
| [experiments/methods/](../calibrated_kabsch/calibrated_kabsch/experiments/methods/) | One file per method. Start with `base.py`, then `prior_all_families.py` (21 lines) |
| [experiments/runner.py](../calibrated_kabsch/calibrated_kabsch/experiments/runner.py) | From a config to saved tables |
| [experiments/stress.py](../calibrated_kabsch/calibrated_kabsch/experiments/stress.py) | How the tracking is made worse |

For January, the table "Add something" in ARCHITECTURE.md says which file to touch for a new method, dataset, artefact or stress test.

## 3. What each step changed

`git show --stat <commit>` lists the files, `git show <commit>` shows the changes. Everything together: `git diff prototype/learned-correction..slim-down`.

| Commit | What | Why |
|---|---|---|
| `8e3c121` | CI tolerance for one hash test; dead code removed | The byte hash differs on Linux, so GitHub CI failed at this test and the later steps never ran |
| `021a46a` | One evaluation loop; `learning/` keeps only what training needs | The same loop was written three times |
| `eab3082` | One command line, one file per command; six trial scripts became one | Three entry points and 18 scripts |
| `1c67b30` | Dataset configs can extend each other | 18 artefact configs were copies with other amplitudes |
| `5093359` | Shared viewer code; a browser test opens every page | The templates repeated styles, 3D and chart code |
| `4b3bde3` | One architecture page; history moved to `docs/archive/` | Milestone notes made the code hard to read |
| `5b36e90` | Stress tests | Evidence for robustness |
| `88d3f48` | The demo page | Replaces the learning viewer and the page with five fixed images |
| `6908075`, `e1cd97b` | Fixes from the code review and the final checks | See [Bugs found](#bugs-found-on-the-way) |

The last commit adds this guide, the progress entry, a restart for a hung Chrome in the browser tests, and three small text corrections.

## 4. Where things went

### Commands

| Before | Now |
|---|---|
| `python -m calibrated_kabsch.learning fit` | `python -m calibrated_kabsch fit` |
| `python -m calibrated_kabsch.experiments run` or `dry-run` | `python -m calibrated_kabsch experiment run` or `dry-run` |
| `python -m calibrated_kabsch learning` | `python -m calibrated_kabsch viewer-files` |
| `python -m knee_viz learning`, `python -m knee_viz dashboard` | `python -m knee_viz explorer` |
| `make_synth_trial.py`, `make_dense_trial.py`, `make_skel6dof_trials.py`, `make_rendered_trial.py`, `make_rigid_trial.py`, `make_standin_npz.py` | `scripts/make_trial.py synth`, `dense`, `skel6dof`, `rendered`, `rigid`, `standin-npz` |

### Files

`ck/` stands for `calibrated_kabsch/calibrated_kabsch/`.

| Before | Now |
|---|---|
| `ck/experiments/methods/row_a.py`, `row_b.py` | `prior_all_families.py`, `prior_same_family.py` (ids in saved files stay `row_A`, `row_B`) |
| `ck/learning/angle_oracle.py`, `oracle_floor.py` | `ck/experiments/methods/oracle_angle.py`, `oracle_floor.py` |
| `ck/learning/consistency.py` (876 lines) | loop in `ck/experiments/evaluate.py`; splits and holds in `ck/learning/folds.py`, `holds.py`; tables in `ck/experiments/studies/consistency/` |
| `ck/learning/preview.py` | `ck/experiments/studies/preview.py` |
| `ck/learning/predictions.py` | `ck/experiments/viewer_predictions.py` |
| `ck/learning/prior_strength.py` | `ck/learning/tuning.py` |
| `ck/cli.py` (585 lines) | `ck/commands/`, one file per command |
| `configs/artefacts_amp15/`, `configs/artefacts_sta_off/` | `skin_scale` and `recording_scale` in the dataset configs |
| `calibrated_kabsch/scripts/compare_*.py`, `make_*_viewer.py` | `scripts/studies/` |
| `docs/plan/CODE_AUDIT.md`, `docs/SKEL_6DOF_CHANGES.md`, old entries of `PROGRESS.md` | `docs/archive/` |

### Deleted without a replacement

- `scripts/knee_bend.py`: early one-pose test, not part of the pipeline.
- `scripts/family_tables.py` and its test: made one table that is already in the docs.
- `make exp-smoke`: called a command and a config that do not exist.
- `motion_table_from_array`: unused.
- `test_e0_consistency.py`: compared two saved result files and was always skipped in CI. **This one was not in the plan you approved.**

Everything deleted is still in `prototype/learned-correction`.

## 5. Do the numbers still match?

| Check | Result |
|---|---|
| 75 reference files, recorded before the first change | All equal. Five consistency tables have the same lines in another order |
| `experiment run configs/experiments/demo.json` | Equal to the saved result, byte for byte |
| `experiment run` for `e0_strict_coverage` | Equal to the saved result, byte for byte |
| Stress test without disturbance against `e0_strict` | 21 RMSE values, largest difference 2e-16 |
| The demo page against the saved files (3 bodies, 3 motions, 6 K, 4 frames) | 2,592 shown values, 0 differ |
| Config hashes of saved datasets | 18 of 20 match |

The two hashes that do not match have other reasons: `standin_pop64` already differed before the clean-up, and `skel_pop32_amp15` has no saved dataset. The demo result depends on the number of BLAS threads in the 10th decimal, so it is byte-equal only with the same setting.

## 6. New results: bad tracking

These are the legs before the skin repair (section 7). The demo page shows the same test on the repaired legs.

Flexion error of prior + holds at K = 1, all 32 test bodies, `skel_pop32_strict_c00`. Undisturbed: RMSE 1.25 deg, and the 95 % band holds the truth in 95 % of the frames. For comparison, plain Kabsch undisturbed has 5.55 deg. The levels are test settings, not measurements of our camera.

| Disturbance | Level | RMSE (deg) | Truth in the 95 % band | Frames without an estimate |
|---|---|---|---|---|
| Extra camera noise | 1 mm | 1.52 | 91 % | 0 % |
| | 2 mm | 2.13 | 75 % | 0 % |
| | 4 mm | 3.71 | 49 % | 0 % |
| Missing tattoos | 10 % | 1.37 | 93 % | 0.1 % |
| | 25 % | 2.21 | 88 % | 1.5 % |
| | 50 % | 2.43 | 78 % | 31.4 % |
| Outliers of 20 mm | 5 % of frames | 1.60 | 93 % | 0 % |
| | 10 % | 1.85 | 90 % | 0 % |
| | 25 % | 2.48 | 82 % | 0 % |
| Tattoos per segment | 6 | 1.31 | 95 % | 0 % |
| | 4 | 4.62 | 93 % | 0.8 % |
| | 3 | 1.26 | 95 % | 10.9 % |

Source: `python -m calibrated_kabsch experiment run configs/experiments/stress_strict.json --workers 4` (commit `e1cd97b`, 180 s).

What this means, including what does not look good:

- **The 95 % band is too narrow under bad tracking.** It was learned on normal tracking and does not know that the tracking got worse.
- **The robust fit helps against outliers** (2.48 to 1.68 deg at 25 %) and does not help against noise.
- **From one hold on, the prior adds almost nothing** to holds only. This was already so before the clean-up.
- **Few tattoos can give a wrong pose without a warning.** If the visible tattoos lie almost on a line, the rotation about that line is a guess. At 4 tattoos the median error is only 0.49 deg, but a few frames are far off and raise the RMSE to 4.62 deg. The row with 3 tattoos looks better because there every frame with a lost tattoo is refused.

## 7. Added later: the bone stays under the skin

You saw the true bone poke through the skin. It did so in 97 % of the frames, by up to 60 mm. Now it does in none.

- **What changed:** one new file, [sim/skin_cover.py](../calibrated_kabsch/calibrated_kabsch/sim/skin_cover.py). It moves skin only. Bones, true motion, tattoo spots and SKEL's files are the same.
- **It is a dataset setting.** The old datasets and results stay valid and unchanged. The new ones are called `skel_pop32_covered_*`, and `make demo-skel` uses them.
- **See it:** tab "Bone under the skin", and the row "Thinnest tissue over the bone" in the value table (negative: bone outside).
- **What it does to the results:** flexion and varus after the holds get better, internal rotation gets worse, plain Kabsch gets harder on varus. The findings are the same.
- **Why this way, and what stays inaccurate:** [the story](plan/STORY.md), "Conclusion on the leg model".

Commits: `git log --grep '^M15c'`.

## 8. Added later: other tattoo placements, tattoos on and off

- **Choose where the tattoos sit** (selector "Tattoos"): near the knee, medium (the standard sites), high, very high, spread. All except medium are outside the surgical sites and carry the label "stress test only".
- **Switch tattoos off:** click a number below the 3D leg, or a tattoo on the leg. The table next to it shows the error of this body for every placement and for your choice.
- **How it works:** the page fits again in the browser ([fit.js](../viz/knee_viz/static/explorer/fit.js)). It compares itself with the saved Python results of the same body and shows a warning if they differ. A test compares the two frame by frame.
- **The prior depends on the placement.** Its training target is the step from the Kabsch bone to the true bone, and that changes with the tattoo spots. So every placement has its own prior. Tattoos you switch off do not change the prior: it was trained with all of them on.
- **What it costs to use the wrong prior:** a lot without an extra hold, almost nothing from one hold on (tab "Tattoo placement", K = 0 and K = 1). Near the knee at K = 0, the prior of the medium placement gives 8.26 deg flexion RMSE, its own prior 3.72 deg, plain Kabsch 5.36 deg. At K = 1 it is 1.54 against 1.52 deg.
- **No advice where to put tattoos.** How far skin really moves at each place is assumed here, not measured.

Commits: `git log --grep '^M15d'`.

## 9. Added later: the hip angle, an experiment

- **Why:** thigh skin also moves when the hip bends. The usual methods know only the knee angle, and in their holds the hip always bends half as much as the knee. So they cannot tell the two apart.
- **What is new:** five holds that vary both angles (knee/hip 0/0, 90/45, 0/45, 90/90, 45/45), one motion in which both bend on their own, and two methods: holds only with the hip, and the prior with the hip.
- **See it:** tab "Hip angle", then the button "Show knee and hip on the leg". Compare green (today) with magenta (with the hip). The two new methods are off at first, so the rest of the page looks as before.
- **Result, four extra holds each, medium placement:** varus RMSE 3.27 to 0.97 deg when the hip moves on its own; no loss in the usual motions (flexion 0.87 and 0.86 deg). Very high on the thigh: flexion 5.01 to 0.76 deg.
- **Today's methods did not change:** all 48,160 saved arrays of the five placements are bit for bit the same.
- **Where in the code:** [hip.py](../calibrated_kabsch/calibrated_kabsch/core/correction/hip.py) (the mathematics), [holds_hip.py](../calibrated_kabsch/calibrated_kabsch/experiments/methods/holds_hip.py) and [prior_hip.py](../calibrated_kabsch/calibrated_kabsch/experiments/methods/prior_hip.py) (the methods), `add_hip` in [folds.py](../calibrated_kabsch/calibrated_kabsch/learning/folds.py) (the second dataset).
- **Limits:** how much hip bending moves the skin is assumed. The hip angle is read from the thigh tattoos and assumes that the pelvis lies still. `fit`, `estimate` and the stress tests do not know the hip.

Commits: `git log --grep '^M15e'`.

## 10. Only on the branch `realistic-skin`: a second skin model

- **Why:** next to skin markers measured on real legs, our skin moves too much in some directions, slides too little with the joint angles and too much with the knee speed.
- **What is new:** a dataset setting, `fitted_skin` ([fitted_skin.py](../calibrated_kabsch/calibrated_kabsch/sim/fitted_skin.py)), with its own datasets (`skel_pop32_fitted_*`) and experiments (`e0_fitted*`, `stress_fitted`, `placement_shift_fitted`). It moves skin only, on the same bodies, bones, motions and tattoo spots.
- **The original stays the default.** Its datasets, hashes, results and numbers are untouched.
- **See it:** `make demo-skel` now builds two pages. The first selector, "Skin model", switches between them and keeps your view: teal is the original, brown the fitted one. The tab "Skin models" shows the errors of both on one scale.
- **Results and limits:** [SKIN_MODELS.md](SKIN_MODELS.md). The factors come from a few people, two of them body donors.

Commits: `git log --grep '^M15f'`.

## 11. Only on the branch `wand_calibrated`: calibrate a leg with a wand

- **Why:** until now every hold took the bone position straight from the simulator, at fixed poses. A real leg offers neither.
- **What is new:** the whole procedure. A wand touches landmarks of the opened knee, the scanned bones are laid onto these points at every hold, and the holds correct the tattoos. Its own folder, [wand_calibration/](../wand_calibration/README.md); nothing else imports it.
- **See it:** `make demo-wand`, tab "Calibrate a leg". Press "Play everything", then change something on the left and press Calculate. The second tab is the demo page as before.
- **What you can change:** number and pose of the holds (nine angles and shifts), which landmarks the wand touches, further points, angle and errors of the wand, leg, skin, tattoos, motion, and which angles the correction uses. All of it is one JSON file, the same for the page and the command line.
- **Where points come from does not matter:** simulator, CSV, JSON, NPZ, several systems in one leg.
- **Check against the old code:** with exact bone poses, the results equal "holds only" on all 32 bodies and both skin models.
- **Results and limits:** [the README of the folder](../wand_calibration/README.md), "What it finds" and "A real leg".

Read the code in this order: `procedure.py` (the settings), `run.py` (the procedure on one page), `frames.py` (from the points to the bone), `landmarks.py`, `correction.py`, then `sources/`.

## Decisions for you

1. **Stricter line check?** The estimator refuses a frame when the tattoos of a segment spread less than 1 mm (rms) to the side of a line. With 3 mm, the RMSE at 4 tattoos falls from 4.62 to 1.38 deg, and frames without an estimate rise from 0.8 to 2.0 %. Undisturbed results do not change. I kept 1 mm because I chose the 3 mm after seeing these results. I recommend 3 mm, confirmed on another dataset first. On the repaired legs it also helps (2.71 to 1.10 deg, frames without an estimate 0.6 to 1.9 %), but these are the same bodies.
2. **Keep all four side parts?** They are the main lever if you still want less code, see [Size](#size).
3. **Merge and push?** See [After your review](#after-your-review).

## Behaviour that changed

- A K above the number of holds a body has is left out in `preview` and `consistency`.
- `consistency` also computes the noise of the bands, so it takes longer. Its CSV rows come in another order.
- Every command logs its progress to stderr. A failing command ends with one line; `--traceback` shows the full error.
- `--dataset` accepts a name or a path.
- In the older viewers, a click in a chart pauses the playback, and the arrow keys no longer move the frame while a selector has the focus.

## Bugs found on the way

The code review had nine findings, all in code changed on this branch and all fixed. The most relevant ones:

- A lost calibration hold shifted the meaning of K in the stress test. No published number was affected, because it only happened at a hold beyond K = 2.
- Outliers were drawn anew at every level. Now a frame with outliers at 5 % also has them at 10 %.
- The demo page could mix results of two datasets. It now refuses.

## Size

| | Before | After the clean-up (step 6) | Now |
|---|---|---|---|
| Python lines, all files | 37,670 | 37,629 | 38,323 |
| Code lines of both packages, without comments and blank lines | 12,798 | 12,914 | 13,000 |
| Largest module (lines) | 876 | 501 | 501 |
| Functions longer than 60 lines | 22 | 16 | 16 |
| Longest function (lines) | 180 | 128 | 128 |
| Config files | 60 | 42 | 43 |
| Script files | 18 | 11 | 11 |
| Milestone notes in the package code | 189 | 11 | 11 |

"Before" is commit `3211b3d`, "Now" is `e1cd97b`.

A search for unused code finds eight small functions, about 60 lines, that only tests use or that describe an interface for January. The rest is in use.

So less code now means fewer features. The four parts you chose to keep are about 9,700 lines, tests and pages included:

| Part | Lines | Files |
|---|---|---|
| Multi-pose calibration | 3,734 | 36 |
| Robust outlier fit | 2,874 | 23 |
| Finished studies (consistency, preview) | 2,411 | 16 |
| Blender render chain | 724 | 5 |

My order for cutting would be the finished studies first (their results are saved), then multi-pose calibration. The robust fit should stay, since it helps against outliers.

## Still open

- **GitHub CI was green** for everything up to section 7. For the newest state see the Actions page of the repository.
- **Browser tests can be slow or stall on a busy Mac.** For about half an hour headless Chrome hung on a different page each time; I did not find the cause. The tests now start a hung Chrome again, up to three times. An error in the page itself still fails at once.
- The five E7 configs have never been run.
- The tibia placement fix, E7, E10 and the full E12 stay in January, as planned.
- `/simplify` was not run as a separate step. `PROGRESS.md` had it deferred to January.

## After your review

To accept, tell me to merge, or do it yourself:

```bash
git checkout prototype/learned-correction
git merge --ff-only slim-down      # no push yet
```

To compare old and new while reading, open the old version next to this one. It leaves this folder as it is:

```bash
git worktree add --detach ../Knee-Tattoos-old prototype/learned-correction
```

To drop everything, delete the branch. The version for presenting, tag `v0.2-xmas`, stays in either case.
