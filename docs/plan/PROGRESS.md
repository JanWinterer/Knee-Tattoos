# Progress log

Branch: `prototype/learned-correction` (from `skel-6dof` at `a32a3b8`).
Plan: `docs/plan/MASTER_PLAN.md`. Milestones: `docs/plan/MILESTONES.md`.

## Status board

| Milestone | Status | Commit | Date |
|---|---|---|---|
| M0 Bootstrap | DONE | de18f05, 36ceea4 (CI fix) | 2026-12-16 |
| M1 Lint and hygiene | DONE | see `git log --grep '^M1'` | 2026-12-16 |
| M1b Separate-branch policy | DONE | see `git log --grep '^M1b'` | 2026-12-16 |
| M2 viz package skeleton | DONE | see `git log --grep '^M2'` | 2026-12-16 |
| M3 Viewers, diagnostics, offline assets | DONE (Wi-Fi-off check passed, user, 2026-12-17) | see `git log --grep '^M3'` | 2026-12-16 |
| M3b SKEL visuals without Blender | DONE | see `git log --grep '^M3b'` | 2026-12-17 |
| M4 Dataset shards | DONE | see `git log --grep '^M4'` | 2026-12-17 |
| M5 Body population | DONE | see `git log --grep '^M5'` | 2026-12-17 |
| M6 Artefact families | DONE | see `git log --grep '^M6'` | 2026-12-17 |
| M7 Generate command | DONE | see `git log --grep '^M7'` | 2026-12-17 |
| M8 SE(3) and targets | DONE | see `git log --grep '^M8:'` | 2026-12-17 |
| M8b Learning slice | DONE | see `git log --grep '^M8b:'` | 2026-12-18 |
| M8c Population consistency, SKEL default | DONE (verdict: no clear win, `docs/plan/M8C_RESULT.md`) | see `git log --grep '^M8c'`, tag `m8c-done` | 2026-12-18 |
| M9 Features and basis | MOVED to January, merged with M18 (user, 2026-12-18) | | |
| M10 Correction model and population fit | DONE (compressed: save and load of row A) | see `git log --grep '^M10'` | 2026-12-19 |
| M11 Holds, fine-tuning, estimator integration | DONE (compressed: CorrectionCalibration, estimate CLI) | see `git log --grep '^M11'`, tags `m11-done`, `phase-3-done` | 2026-12-19 |
| M12 Methods, experiments, runner | DONE | see `git log --grep '^M12'`, tag `m12-done` | 2026-12-19 |
| M13 Metrics and policy | DONE | see `git log --grep '^M13'`, tag `m13-done` | 2026-12-19 |
| M13b Strict placement and coverage fix (before M14) | DONE (strict datasets, M8c conclusions hold, predictive sd 95 % band in target, 68 % too wide on c00 from heavy tails, K = 0 gain at c00 is shared SKEL skinning; MAIN_DATASET = skel_pop32_strict_c00) | see `git log --grep '^M13b'`, tag `m13b-done` | 2026-12-19 |
| M14 Comparison figures and dashboard (cut for the demo) | DONE (dashboard from saved results; landmark decision recorded, tibia fix and E12 after the demo) | see `git log --grep '^M14'`, tags `m14-done`, `phase-4-done` (/simplify deferred to January week 1, user) | 2026-12-19 |
| M15 Demo and release | DONE (`make demo-skel` 2.3 s, `make demo` stand-in 139 s; phase 5 review open, user) | see `git log --grep '^M15'`, tag `v0.2-xmas` | 2026-12-19 |
| M15b Slimmer code, robustness experiment, interactive demo | WAITING FOR REVIEW (user), branch `slim-down`, pushed 2026-12-25; `docs/REVIEW_GUIDE.md` | see `git log --grep '^M15b'` | 2026-12-24 |
| M15c Bone stays under the skin, also on the demo page | WAITING FOR REVIEW (user), branch `slim-down`, pushed 2026-12-25; MAIN_DATASET = skel_pop32_covered_c00 | see `git log --grep '^M15c'` | 2026-12-25 |
| M15d Tattoo placements and tattoo switches on the demo page | WAITING FOR REVIEW, branch `slim-down`, pushed 2026-12-25 | see `git log --grep '^M15d'` | 2026-12-25 |
| M15e Hip angle in the calibration and in the prior | WAITING FOR REVIEW, branch `slim-down`, pushed 2026-12-25 | see `git log --grep '^M15e'` | 2026-12-25 |
| M15f Second skin model, fitted to measured legs, and a switch on the demo page | WAITING FOR REVIEW, branch `realistic-skin`; the original skin stays the default | see `git log --grep '^M15f'` | 2026-12-26 |
| M16 Calibration with a wand, any holds, any source of points | WAITING FOR REVIEW, branch `wand_calibrated`, pushed 2026-12-26 after the user had inspected it in the demo | see `git log --grep '^M16'` | 2026-12-26 |

Status values: TODO, IN PROGRESS, WAITING FOR REVIEW, DONE, BLOCKED (with reason).

## Log

Newest entry on top. Per milestone: plan, what changed (files), commands run with results, open issues, next step.
Entries M0 to M15: `docs/archive/PROGRESS_M0_M15.md`.

### M16 Calibration with a wand (2026-12-26, waiting for review)

**Plan** (approved by the user, 2026-12-26; replaces the touch-noise model of M16: OptiTrack is taken as exact). (1) New top-level folder `wand_calibration/`: a package on top of `calibrated_kabsch`, which never imports it. (2) One JSON file describes a procedure: holds (nine angles and shifts each), points per bone, wand angle and errors, source, correction, motion; what is left out gets a default. (3) Labelled points from any source (simulator, CSV, JSON, NPZ, arrays) -> bone frames from landmarks, bone pose per hold -> correction through any set of holds -> tracking. (4) Commands `run`, `sweep`, `export`, `page`, `demo`. (5) `make demo-wand`: a local server with two tabs, the new procedure (every run computed in Python) and today's demo, unchanged. (6) Then stop for the user's inspection.

**What changed.** `wand_calibration/` (new): about 2,900 lines of Python, 840 of page code, 1,550 of tests, nine examples in `setups/`, its own README. No existing module changed. Changed files: `Makefile` (`demo-wand`, install, tests), CI, ruff sources, the two architecture tests (nothing imports the new package), docs.

**Second round, after the user's inspection (2026-12-26).** The user asked for a real OptiTrack probe, no points on bone a surgeon cannot reach, an explanation and a check of how the points place the bone, and real surgical landmarks to choose from. (1) The probe is drawn to scale: length from a paper, the rest fitted to four OptiTrack pictures, since there is no public drawing. (2) Hip centre and ankles are gone; every point lies in the opened knee, places outside are refused. (3) The bone now comes from its scan, as in image-based robots: at every hold the scan is laid onto the touched landmarks and then onto the bone surface. Without a scan the first touches take its place and the angles count from that hold. (4) Seven landmarks per bone with their use and sources; the page has a checklist. The probe has to get there: joint surfaces open from 45 deg (ASSUMED), nothing from behind or through bone; a point out of reach at a hold is left out there.

**Demo without text (2026-12-27, the user's wish, pushed after they had seen it in the demo).** Both tabs show titles, controls, charts and numbers only: label tags, sentences and footers are gone, and so are the result tabs "Findings" and "Skin models" with their code (`story_points`, `skin_table`, `--story`; `--note` became `--title`). The labels stay in the data block of each page, the README and the reports. The chart of the thinnest tissue is now on the page of the fitted skin under "Bone under the skin". Then, on request: no reporting badges, no message about the calibrated flexion range (nor on the calibration tab), and the charts per value stand in framed groups: rotation, translation (with the joint centre), other. How far each number may be used is in the README. Two slow tests of the wand moved to the slow group. Tests of `viz` and `wand_calibration`, slow ones too: 425 passed; `calibrated_kabsch` and `marker_tracking` have no changes and were not run again, except the architecture test.

**Decided on the way.** The wand has a known tip; its errors are settings, 0 by default (user: OptiTrack is accurate enough). A hand that misses slides along the bone, so its tip stays on the surface. The bone axes are those of the scan, the simulator's own here, so angles are the same as in the other tab. The learned prior is not used: it adds little once there is an extra hold. The default leg is the first one, as planned; it has the largest flexion error of the 32 after the calibration.

**Corrected on the way.** At first every body got the same random misses of the hand, so a mean over 32 bodies held a single draw and pointed to varus instead of flexion. Now each leg has its own draw, `sweep --repeats` adds more, and a test checks it. All numbers with a missing hand were measured again after that.

**Commands and results** (one Mac; synthetic, skin movement ASSUMED; 32 bodies, fitted skin, medium tattoos, exact wand unless named; flexion / varus / internal rotation, rms, deg). `wand` stands for `python -m wand_calibration`; the full commands are in `wand_calibration/README.md`.

| Command | Result |
|---|---|
| `wand sweep --vary holds ... --bodies all`, random motion | tattoos alone 2.32 / 3.19 / 4.51; one extra hold (90) 1.00 / 1.28 / 2.88; two (30, 90) 0.79 / 1.16 / 2.37; four (30, 60, 90, 110) 0.79 / 1.16 / 2.37 |
| the same with `tracking.motion=knee_hip` | tattoos alone 3.03 / 4.57 / 6.37; 0, 30, 90 1.21 / 1.66 / 4.00; four corners of knee and hip 0.83 / 1.10 / 2.16; with 45/45 0.58 / 0.79 / 1.44 |
| `wand sweep --vary wand.miss_mm --values 0 0.3 0.5 1 2 --repeats 3 --bodies all` | flexion 0.79, 0.82, 0.87, 1.04, 1.55 |
| `wand sweep --set wand.miss_mm=1 --vary points ... --repeats 3 --bodies all` | 3, 4, all 7 landmarks, 10, 25, 40 points per bone: flexion 2.14, 1.04, 0.94, 0.83, 0.79, 0.79 |
| `wand sweep --set wand.miss_mm=1 --vary frames ... --repeats 3 --bodies all` | with a scan 1.04 / 1.53 / 2.52; without 1.49 / 1.74 / 2.62 |
| `wand sweep hip_holds --vary correction ... --bodies all` | over the knee 1.15 / 1.69 / 2.94, knee and hip 0.83 / 1.10 / 2.16 |
| `pytest wand_calibration/tests/test_run.py -m slow` | with exact bone poses equal to "holds only", 32 bodies, both skins, 0, 1, 2 and 5 extra holds, within 1e-8 |
| `pytest wand_calibration/tests/test_landmarks.py -m slow` | the landmarks lie where anatomy puts them on four SKEL bodies; the default ones are reached at knee 0, 60 and 90, the joint surfaces only when bent |
| the page in headless Chrome (`test_browser.py`) | holds, landmarks and wand changed on the page: every value shown equals Python's; a saved run opens offline |
| every test, slow ones too, in parallel parts; `make lint`; `make regression` | 2,183 passed, 0 failed, the regression tests included; lint clean |
| the new package in a copy without `models/` and `output/`, as in CI | 172 passed, the 7 that need SKEL are skipped |
| time | a sweep over all bodies 2 to 6 minutes with three at a time, on a Mac short of memory; the fast tests of the package 24 s alone |

**Open.** The scan counts as exact: the errors of a real one (outlining the bone in the CT, cartilage) are not simulated. Without a scan the long axes stay unknown. OptiTrack's own export is untested: no sample file. The sizes of the probe except its length come from pictures. The CI time of the fast tests can only be read after a push.

### M15f Second skin model, fitted to measured legs (2026-12-26, waiting for review)

**Plan** (user, 2026-12-26: on a new branch, both skin models, clearly told apart, and a switch between them in the demo). (1) Branch `realistic-skin` from `slim-down`; `slim-down` stays as it is. (2) Dataset key `fitted_skin` (`sim/fitted_skin.py`), on top of `skin_cover`: how much of SKEL's own skin movement is kept per bone and direction, larger slides with the joint angles (each leg its own size), a small and limited slide with the knee speed. Absent: nothing changes, hashes and results of every older dataset stay. (3) Datasets `skel_pop32_fitted_*` and `skel_pop32_fitted_hip_*`: the bodies, motions and tattoo spots of `skel_pop32_covered_*` and `skel_pop32_hip_*`. Priors trained again on them, the same experiments run again. The original stays MAIN_DATASET. (4) Two demo pages, each below 40 MB, with a switch that keeps the view, and a tab that compares both models. (5) Evidence and limits in `docs/SKIN_MODELS.md`. (6) Every test, `make regression`, then push the branch; no merge, no PR.

**What changed.** `sim/fitted_skin.py` (new), used by `sim/generate.py` and `sim/body_view.py` through `body_skin`; `skin_cover.py` got `slide`. Eleven dataset configs `skel_pop32_fitted_*`, four experiment configs (`e0_fitted`, `e0_fitted_sta_off`, `stress_fitted`, `placement_shift_fitted`). Page: `knee_viz explorer --skin-models` writes one page per entry of `SKIN_MODELS` (`commands/explorer.py`), `write_skin_models` checks that the legs are the same and adds the table of both; selector "Skin model" and tab "Skin models" (`app.js`, `results.js`), page colour per model (`explorer.css`). `make demo-skel` builds both pages. The findings tab names its file and takes the note on the numbers from it. `docs/SKIN_MODELS.md` (new).

**Corrected on the way.** The first version mixed thigh and shank with SKEL's own skin weights, so thigh skin at the tattoos was hardly scaled. Found by scoring the repo's code against the measured legs, fixed in `358a00d`, with a test that fails on the old version. All fitted datasets and results were made again after the fix; none of the wrong ones was pushed.

**No separate coverage run.** The coverage rows of `e0_covered` and `e0_covered_coverage` are equal, so the fitted page reads them from `e0_fitted`.

**Commands and results** (one Mac, on battery and in other use; synthetic, skin movement ASSUMED, TRACKING-ONLY)

| Command | Result |
|---|---|
| `generate`, the 11 fitted datasets | 895 s for all, with a local driver that keeps the SKEL exports between datasets and calls the same functions. Compared with plain `generate` on two bodies of the first version: all 10 files byte for byte the same. Plain, one dataset with 4 workers: 618 s |
| `experiment run configs/experiments/{e0_fitted,e0_fitted_sta_off,stress_fitted,placement_shift_fitted}.json` | 211, 356, 289, 552 s |
| `viewer-files --dataset skel_pop32_fitted_<p> --hip skel_pop32_fitted_hip_<p>` | 338 to 419 s each, two to four at a time; meshes for medium only |
| bone outside the skin, `skel_pop32_fitted_c00` | 0 of 12,832 frames, thinnest tissue 2.95 mm (original: the same two numbers) |
| `make demo-skel OPEN=` | 40 s, 40.0 and 39.2 MB. **The original page is at the 40 MB limit:** the next addition needs something else to go |
| both pages in headless Chrome | the switch keeps body, motion, placement, K, frame and scroll position, both ways; same true pose on both; no script errors; the fit in the page repeats the saved results (body skel_031: at most 0.0034 off) |
| hashes of the 33 older dataset configs | equal to `slim-down` |
| score of the repo's code against the measured legs (`skin_realism_check/scripts/repo_models.py`, outside the repo; 16 legs, mm, smaller is closer) | thigh 8.6 (original 12.7), shank 7.2 (original 9.7); better in all 11 recordings. Not a test on new people: the numbers were fitted to these |
| CI of `e8b3f34` | green, 1,962 passed, 11 skipped without SKEL. The fast parts took 58.1, 0.6 and 36.6 s, 95.3 s together, over the 90 s limit (`slim-down`: 90.1 s); after that the browser test of the switch went to the slow group, which CI runs on every push too |
| local, with SKEL: fast tests, slow tests, `make regression` | all passed |

RMSE, deg, flexion / varus / internal rotation, 32 bodies, every usual motion, medium placement:

| Method | Original | Fitted |
|---|---|---|
| Kabsch | 5.03 / 6.89 / 5.69 | 3.06 / 4.50 / 5.08 |
| prior, no extra hold | 2.42 / 3.79 / 4.65 | 2.86 / 4.09 / 5.30 |
| holds only, K = 1 | 0.97 / 1.47 / 2.23 | 0.88 / 1.04 / 2.32 |
| prior + holds, K = 1 | 0.92 / 1.47 / 2.20 | 0.82 / 1.04 / 2.31 |
| prior + holds, K = 2 | 0.86 / 1.39 / 1.94 | 0.61 / 0.87 / 1.70 |
| slides off: Kabsch | 4.29 / 4.34 / 2.65 | 0.72 / 0.62 / 0.37 |

**Reading.** Holds first, on both skins. The gain of the prior without holds comes from the skin movement of the SKEL model that all bodies share; with the fitted skin little of it is left.

**Open.** The factors come from a few people, two of them body donors. The scripts of the comparison with measured legs are outside the repo (`skin_realism_check/` next to it), and so are the measured files (no licence terms found). Not merged anywhere: the user decides.


### M15e Hip angle in the calibration and in the prior (2026-12-25, waiting for review)

**Plan** (user, 2026-12-25: the holds with a varied hip as an experiment to look at in the demo, the hip angle in the prior too, no major changes). (1) Second datasets `skel_pop32_hip_*`: the bodies and tattoos of `skel_pop32_covered_*`, with holds that vary the hip and one motion in which knee and hip bend on their own. Old datasets, hashes and results stay as they are. (2) Two more methods next to today's: `holds_hip`, a surface over knee and hip through the holds, and `prior_hip`, the prior as a function of both angles, trained with varied hip angles. (3) `viewer-files --hip <dataset>` saves them; without the option the files stay byte-identical, with it every array of today's methods must stay equal. (4) The page gets the motion, the two methods (off at first) and one result tab; `fit.js` learns the same steps and is checked against Python. (5) Not extended: `fit`, `estimate` and the stress tests. No push without the user's word.

**What changed.** `core/correction/hip.py` (new): hip angle, band, basis (flexion spline, and the same times hip / 90 deg: 84 instead of 42 coefficients per bone) and the surface through the holds. `experiments/methods/holds_hip.py`, `prior_hip.py` (new). `learning/folds.py`: `add_hip`. `learning/holds.py`: hold order (knee, hip) (90,45), (0,45), (90,90), (45,45) after the reference hold. Simulation: motions `hip_holds` and `knee_hip`, dataset key `layout_from`, five configs `skel_pop32_hip_*`. `viewer-files --hip`. Page: motion "Knee and hip", two methods (off at first), tab "Hip angle", hip angle in the values, address key `methods`. The skin on the page is stored to 0.5 instead of 0.1 mm to keep the file below 40 MB; no visible difference in a close-up.

**Corrected.** The page, `STORY.md` and `REVIEW_GUIDE.md` said the simulated slide does not grow towards the hip. It does: see "Placement" under the caveats of `STORY.md`.

**Commands and results** (one Mac, one BLAS thread per process; synthetic, ASSUMED amplitudes, TRACKING-ONLY; all placements but medium are outside the surgical sites, stress test only)

| Command | Result |
|---|---|
| `generate --config configs/datasets/skel_pop32_hip_{c00,very_high,close,high,spread}.json` | 1,010, 586, 795, 794 s (3 workers) and 1,204 s (2 workers), two at a time, Mac also in other use. 96 shards each |
| `viewer-files --dataset skel_pop32_covered_<p> --hip skel_pop32_hip_<p> --only predictions`, five at a time | 830 s for all. Against the files before: 48,160 arrays, 0 differ; rankings and priors of today's methods equal |
| `viewer-files ... --only hip-mesh` (medium) | bone outside the skin in 0 of 3,840 frames of the new motion, thinnest tissue 2.95 mm |
| `make demo-skel OPEN=` | 39.7 MB. The fit in the page against the saved Python errors, 32 bodies, 5 placements, every method and K: 51,520 RMSE values, largest difference 0.002 deg or mm |
| `pytest viz/tests/viewers/test_fit_browser.py` | page against Python frame by frame, five methods, both motions, also with tattoos off: within 0.01, status and flags equal |
| every test, slow ones too, in eight parallel parts; `ruff check`, `ruff format --check` | 1,970 passed, 0 failed, the regression tests included; both format checks clean |
| `pytest -m "not slow"` | the new fast tests take about 6 s. On this Mac, in use, the parts took 201 s (method), 115 s (viz), 4 s (tracking), over the 90 s; the last CI run (M15d) took 35, 20 and 0.5 s. The limit is for CI, to be read again after a push |
| `make demo OPEN=` | builds, 12 MB, without the hip: the stand-in demo has no companion dataset |

RMSE, deg, flexion / varus / internal rotation, 32 bodies, four extra holds each (K = 4), prior + holds:

| Placement | Knee and hip on their own: knee only | with the hip | Usual motions: knee only | with the hip |
|---|---|---|---|---|
| Near knee | 2.06 / 3.26 / 4.76 | 0.92 / 0.97 / 1.18 | 1.33 / 1.38 / 2.17 | 1.32 / 1.25 / 2.24 |
| Medium | 0.94 / 3.27 / 4.84 | 0.61 / 0.97 / 1.27 | 0.87 / 1.40 / 1.95 | 0.86 / 1.30 / 1.84 |
| High | 1.20 / 2.38 / 6.12 | 0.62 / 0.97 / 1.66 | 0.78 / 1.33 / 2.46 | 0.79 / 1.27 / 2.37 |
| Very high | 5.01 / 2.89 / 6.86 | 0.76 / 1.05 / 1.97 | 1.27 / 1.35 / 2.72 | 0.98 / 1.27 / 2.58 |
| Spread | 0.89 / 2.81 / 6.04 | 0.48 / 0.82 / 1.08 | 0.63 / 1.20 / 1.94 | 0.64 / 1.12 / 1.79 |

What it says:
- With all four extra holds the prior adds nothing over the surface through the holds (medium 0.62 / 0.96 / 1.27). With fewer it does: at K = 1, varus 3.52 deg for holds only, 1.70 deg for the prior with the hip; at K = 2, 2.14 and 1.42 deg.
- At K = 2 and 3 the usual motions pay a little for the hip, because fewer holds are left for the knee: flexion 0.91 against 0.86 deg (medium), 1.45 against 1.31 deg (near knee), K = 2.
- The 95 % band without the hip is wrong when the hip moves: varus inside in 60 % (medium), flexion in 38 % of the frames (very high). With the hip 97.6 and 96.2 % (K = 4).
- Medium, new motion, K = 4: flexion gets better in 23 of 32 bodies, varus in 32. Worst body, flexion 2.03 to 1.83 deg, varus 6.04 to 1.98 deg.
- One-off check, not a command in the repo: 49 still poses per leg over knee and hip 0 to 90 deg, not in the training. Medium, K = 4: 0.89 / 3.64 / 4.56 deg without the hip (K = 3, one hold less), 0.59 / 1.24 / 1.51 with it. So the prior did not just learn the one path of the new motion.

**Open.** The hip part of the slide is ASSUMED; the size of the effect on real legs is unknown. The hip angle is read from the thigh tattoos and assumes a still pelvis. The hip is one angle: no abduction, no rotation of the hip. Whether a fixed camera sees the tattoos at 90 deg of hip flexion is not checked. `fit`, `estimate` and the stress tests do not know the hip. No runner experiment: the numbers come from the viewer files.

### M15d Tattoo placements and tattoo switches on the demo page (2026-12-25, waiting for review)

**Plan** (user, 2026-12-25: presets for where the tattoos sit, and tattoos to switch on and off). (1) Four more placements as datasets that differ from `skel_pop32_covered_c00` in the distance bands only: close to the knee, high, very high, spread out. All four are outside the surgical sites: stress test only. (2) The training target depends on the tattoo spots, so each placement gets its own prior; one experiment measures how much that matters (own prior against the prior of the standard placement). (3) `viewer-files` also saves what a fit needs: tattoos at the holds, calibration positions, the prior of each fold. (4) The page picks a placement and switches single tattoos on and off. It then fits in the browser (Kabsch, holds only, prior + holds), the one exception to "figures compute nothing". It checks itself against the saved Python results, and a browser test compares it with Python, also with tattoos switched off. (5) A result tab compares the placements over all 32 bodies. No push without the user's word.

**What changed.** Four dataset configs and `placement_shift.json`. `experiments/splits.py`: split `placement_shift`. `experiments/viewer_predictions.py` (format 3): also the tattoos at the holds, the calibration positions and the priors. `viz/knee_viz/viewers/`: `placements.py` (new), `estimates.py` (moved out of `explorer.py`). `static/explorer/fit.js` (new): the fit in the page. Command options `--placements` and `--shift`.

**Commands and results** (one Mac, one BLAS thread; synthetic, ASSUMED amplitudes, TRACKING-ONLY; all placements but medium are outside the surgical sites, stress test only)

| Command | Result |
|---|---|
| `generate --config configs/datasets/skel_pop32_covered_{very_high,high,spread}.json --workers 3`, `..._close.json --workers 1` | 991 s, 712 s, 739 s, 1,671 s (Mac also in other use). 128 shards each, 8 tattoos per bone on every leg, knee poses equal to `skel_pop32_covered_c00` (difference at most 2e-16) |
| the first `close` band (shin 5 to 38 %) | stopped as designed: only 4 tattoos fit on one shin (`skel_019`). Every band tried on all 32 legs; 15 to 45 % holds 8 tattoos on each. The rule was not relaxed |
| `viewer-files --only predictions` for the five datasets | 228 s for `c00`: 9,408 saved arrays equal to those before (difference 0). Presets 127 to 261 s |
| `experiment run configs/experiments/placement_shift.json` | 384 s. Kabsch and holds only equal to the viewer files (difference 9e-16) |
| `make demo-skel OPEN=` | 27 MB. The fit in the page against the saved Python errors, 32 bodies, 5 placements, every K: 14,560 RMSE values, largest difference 0.002 deg or mm. With the first 6, 4 and 3 tattoos per bone against `stress_covered`: 1,344 values, largest difference 0.022 deg (one body with 4 tattoos almost on a line, RMSE 11.4 deg), all other bodies below 0.001 |
| `pytest viz/tests/viewers/test_fit_browser.py` | page against Python frame by frame, also with tattoos off: errors, bands and residual within 0.01, status and flags equal |
| `make check` steps, run side by side | ruff and format pass; core 1,558, marker_tracking 154, viz 202 tests passed; regression bit-identical |

Flexion RMSE, deg, 32 bodies, three motions:

| Placement | Kabsch | Prior, K = 0 | Prior of medium, K = 0 | Prior + 1 hold | Prior of medium + 1 hold |
|---|---|---|---|---|---|
| Near knee (thigh 20 to 90 mm, shin 15 to 45 %) | 5.36 | 3.72 | 8.26 | 1.52 | 1.54 |
| Medium (80 to 150 mm, 33 to 67 %) | 5.03 | 2.42 | | 0.92 | |
| High (150 to 220 mm, 50 to 83 %) | 3.68 | 2.08 | 2.26 | 0.85 | 0.88 |
| Very high (250 to 320 mm, 60 to 93 %) | 2.94 | 2.25 | 5.81 | 1.31 | 1.36 |
| Spread (40 to 290 mm, 15 to 90 %) | 4.25 | 1.34 | 1.52 | 0.70 | 0.69 |

**What it says.** The prior belongs to its placement: at K = 0 the wrong one can be worse than no correction. From one hold on it hardly matters (flexion at most 0.05 deg, varus 0.03, internal rotation 0.23). With one hold, spread beats medium on 30 of 32 bodies in flexion and near the knee loses on 28.

**Open.** The simulated slide does not grow towards the hip, so this is no advice where to put tattoos. The prior is not trained again for tattoos switched off. The sweeps of E12 are still to do. `fit.js` is a second version of the fit; a change to the Python fit must be made there too, and `test_fit_browser.py` fails if it is not.

### M15c Bone stays under the skin, also on the demo page (2026-12-25, waiting for review)

**Plan.** (1) `sim/skin_cover.py`, a dataset setting `skin_cover`, off by default: old datasets, hashes and results stay as they are. It moves skin only, never SKEL's files, bones or truth. (2) New datasets `skel_pop32_covered_*` with the tattoo spots of the strict ones; generation stops if a bone point is outside the skin (it did on the first c05 run: the last push looked at every third bone point only; it now looks at all of them, and all four datasets were generated again). (3) The runs behind every tab of the demo page again on them. (4) The demo page, the default dataset and the numbers in `STORY.md` move to the repaired legs; a tab compares before and after. (5) Checks. Local commits only, no push (user, 2026-12-24).

**Commands and results** (one Mac, one BLAS thread; synthetic, ASSUMED amplitudes and minimum thickness, TRACKING-ONLY)

| Command | Result |
|---|---|
| `generate --config configs/datasets/skel_pop32_covered_{c00,c05,c09,sta_off}.json --workers 3 --overwrite` | 128 shards each, no bone point outside the skin; true bone poses equal to the strict datasets (difference 0) |
| `viewer-files --dataset skel_pop32_covered_c00` | thinnest tissue over the bone 2.95 mm in 8,992 frames, 0 frames outside. The same measurement on `skel_pop32_strict_c00`: outside in 97.1 % of the frames, up to 60.5 mm, all 32 bodies |
| `experiment run configs/experiments/e0_covered.json` | 832 s. Its strict half equals the saved `e0_strict` (377,664 rows, difference 0). Prior + 1 hold, before to after: flexion 1.25 to 0.92 deg, varus 1.72 to 1.47, internal/external rotation 1.89 to 2.20 |
| `e0_covered_coverage.json`, `e0_covered_sta_off.json` | 363 s, 283 s. Prior + holds: 95 % band 94 to 96 %, 68 % band 73 to 79 % from one hold on. No skin slide: Kabsch 4.29 deg flexion, prior 0.43 |
| `stress_covered.json --workers 4` | 175 s. Flexion, prior + 1 hold: 0.92 deg undisturbed, 1.94 at 2 mm of extra noise (truth in the 95 % band in 64 %, before 75 %), 2.71 with 4 tattoos per segment, 1.10 with the 3 mm line check |
| `make demo-skel OPEN=` | 18 MB; 1,287 RMSE values on the page equal `errors.csv` to the 5 digits shown |
| `make check` steps, run side by side | ruff and format pass; core 1,550, marker_tracking 154, viz 184 tests passed |

**Open.** An ortho resident should look at the leg. `skel_031`: varus halves over all frames (4.22 to 2.12 deg) but is larger at the reported frame (random, 23: 6.8 to 8.7 deg), and its flexion gets worse (0.64 to 1.13 deg).

### M15b Slimmer code, robustness experiment, interactive demo (2026-12-24, waiting for review)

**Plan.** (1) Fix the CI hash test, remove dead code. (2) One evaluation loop. (3) One command line. (4) Dataset configs that extend each other. (5) Shared viewer code. (6) History out of the code, one architecture page. (7) Stress tests. (8) One interactive demo page. (9) Checks and a review guide, then stop: no push, tag or merge before the user has reviewed (user, 2026-12-24).

**Changed.** One commit per step, `git log --grep '^M15b'`. What moved, what was deleted, behaviour changes and line counts: `docs/REVIEW_GUIDE.md`.

**Commands and results** (one Mac, one BLAS thread unless noted)

| Command | Result |
|---|---|
| `make check` steps, run side by side | ruff and format pass; core 1,530, marker_tracking 154, viz 181 tests passed (20 of them for the browser) |
| Comparison with 75 reference files from `v0.2-xmas` | all equal; five consistency CSVs have the same lines in another order |
| `python -m calibrated_kabsch experiment run configs/experiments/demo.json` (default threads) | `errors.csv` and `summary.csv` byte-equal to the saved result |
| The same for `e0_strict_coverage.json` | byte-equal to the saved result |
| `python -m calibrated_kabsch experiment run configs/experiments/stress_strict.json --workers 4` | 180 s, commit `e1cd97b`; undisturbed level equals `e0_strict` (largest RMSE difference 2e-16) |
| `make demo-skel OPEN=` | `outputs/viz/demo_skel.html`, 18 MB; 2,592 shown values compared with the saved files, 0 differ |
| Fresh clone: `make setup`, the steps of `ci.yml` with `CI=true`, `make demo OPEN=` | all pass (11 tests skipped, they need the SKEL models or saved results) |
| `/code-review high` on the whole branch | 9 findings, all fixed in `6908075` |

**Stress results** (synthetic, ASSUMED amplitudes, TRACKING-ONLY; levels are test settings). Flexion RMSE of prior + holds at K = 1, undisturbed 1.25 deg: 2 mm extra noise 2.13; half of the sightings missing 2.43 with 31.4 % of the frames without an estimate; outliers in 25 % of the frames 2.48, robust fit 1.68; 4 tattoos per segment 4.62. The 95 % band becomes too narrow: 75 % at 2 mm of noise.

**Open issues**

- GitHub CI on Linux: not checkable without a push.
- Collinear tattoos: with few tattoos the plain fit can be far off without a flag. A limit of 3 mm instead of 1 mm brings 4 tattoos from 4.62 to 1.38 deg. It was chosen after seeing the results, so the default stays until the user decides.
- The line count did not fall (37,670 to 38,323 Python lines): the four side parts stay (user), stress tests and demo page are new.
- `/simplify` not run as a separate step.
- Headless Chrome hung or crashed in some browser tests between 15:36 and 16:00, on a different page each time; the same page took 1 to 18 s to start. Cause not found: Chrome options, frame count and processor speed are ruled out, a nearly empty battery is possible. The test helper now starts a hung or crashed Chrome again, up to 3 times; script errors are never tried again.

**Next step.** The user reviews. Then merge into `prototype/learned-correction` and push, only when told to. After that January week 1.
