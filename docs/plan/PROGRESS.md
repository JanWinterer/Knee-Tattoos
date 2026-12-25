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
| M15b Slimmer code, robustness experiment, interactive demo | WAITING FOR REVIEW (user), local branch `slim-down`, not pushed; `docs/REVIEW_GUIDE.md` | see `git log --grep '^M15b'` | 2026-12-24 |
| M15c Bone stays under the skin, also on the demo page | WAITING FOR REVIEW (user), local branch `slim-down`, not pushed; MAIN_DATASET = skel_pop32_covered_c00 | see `git log --grep '^M15c'` | 2026-12-25 |

Status values: TODO, IN PROGRESS, WAITING FOR REVIEW, DONE, BLOCKED (with reason).

## Log

Newest entry on top. Per milestone: plan, what changed (files), commands run with results, open issues, next step.
Entries M0 to M15: `docs/archive/PROGRESS_M0_M15.md`.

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
