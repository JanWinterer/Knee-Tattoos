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

Status values: TODO, IN PROGRESS, WAITING FOR REVIEW, DONE, BLOCKED (with reason).

## Log

Newest entry on top. Per milestone: plan, what changed (files), commands run with results, open issues, next step.
Entries M0 to M15: `docs/archive/PROGRESS_M0_M15.md`.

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
