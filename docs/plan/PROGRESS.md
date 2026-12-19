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

Status values: TODO, IN PROGRESS, DONE, BLOCKED (with reason).

## Baseline (filled in M0)

Recorded on the Mac (Python 3.12.16, `.venv/bin/python --version`) at `a32a3b8`, before any code change.

- Test run command: `.venv/bin/python -m pytest -q -rs calibrated_kabsch/tests` and `cd marker_tracking && ../.venv/bin/python -m pytest -q`
- Passed / failed / skipped: calibrated_kabsch 445 / 0 / 5 (27.97 s). marker_tracking 154 / 0 / 0 (3.27 s).
- Known failures: none. The 5 skips need SKEL exports in `output/` (`data/test_skel.py` x2, `sim/test_motion_table.py` x1, `sim/test_skel6dof_on_skel.py` x2), not the models themselves.
- SKEL models present: yes (`models/skel/skel_female.pkl`, `skel_male.pkl`, copied from the old checkout `Knee-Tattoos-Rigidbody-Branch/Knee-Tattoos`).
- Blender: not installed (user, 2026-12-16). The Blender render chain is skipped until it is installed.
- Environment: numpy 1.26.4, scipy 1.17.1, pandas 3.0.6, matplotlib 3.11.2, torch 2.15.0, skel 1.0, trimesh 5.2.1, pytest 9.2.0, ruff 0.17.7, hypothesis 6.177.0, opencv-python-headless 4.11.0.86 (`.venv/bin/python -m pip list`).

## Log

Newest entry on top. Per milestone: plan, what changed (files), commands run with results, open issues, next step.

Phase tags: `phase-0-done` on `8b89a8d` (M1). `phase-1-done` on the commit that adds the Phase 1 review entry below (the last commit, as the user asked). `phase-2-done` on the commit that adds the Phase 2 review entry below, the same way.

### M15 Demo and release (2026-12-19)

Decisions recorded first (user, 2026-12-19):
a. Phase 4 ends at M14: annotated tag `phase-4-done` on the `m14-done` commit `e203d9d`, pushed. `/code-review` ran at the M14 close (log below). `/simplify` is deferred to January week 1 by user decision (recorded in MASTER_PLAN 9: "M14 close runs `/code-review` only; `/simplify` stays in January week 1", next to the phase 3 `/simplify` already moved there). CLAUDE.md now says: "A phase end may defer /simplify if the user records the reason in PROGRESS.md."
b. In the demo the knee joint centre error is a diagnostic only (translations are WITHHOLD); the headline is flexion.

Plan: 1. `make demo-skel` = dashboard from the saved strict SKEL results, no recompute, under 1 min. 2. `make demo` = stand-in fallback, tiny generate, fit, estimate, dashboard under 3 min, labelled stand-in, missing panels "Not shown". 3. README "Demo" section. 4. `DEMO_SCRIPT.md` rewrite, 5 minutes after STORY.md. 5. `make check`, `make regression`, tag `v0.2-xmas`, push.

Step 1, `make demo-skel` (Makefile): `python -m knee_viz dashboard --out outputs/viz/demo_skel.html --open` from the saved strict SKEL results (learning `output/calibrated_kabsch/learning/skel_pop32_strict_c00`, newest `e0_strict`, `e0_strict_coverage`, `e0_strict_sta_off`), no recompute. A guard stops with exit 2 and points to `make demo` when the saved results are missing (checked with `make demo-skel SKEL_LEARNING=nope OPEN=`). `OPEN=` builds without opening the browser. The calls to the nonexistent `compare` subcommand and `--latest` flag are gone. Timed: `/usr/bin/time -p make demo-skel OPEN=` real 2.31 s.

Step 2, `make demo` (stand-in fallback, no SKEL licence or torch needed):
- New configs: `configs/datasets/standin_demo.json` (16 stand-in bodies, two families linear_rigid and hysteresis with nonuniform, press, D456 depth noise and dropout, exam motion only, six holds, consistency 0; label says STAND-IN DEMO, CI and no-licence fallback) and `configs/experiments/demo.json` (E0 on it: 4-fold split by body, K 0 to 2, Kabsch, holds only, row A, floor). The `smoke` dataset could not be used: `learning` refuses it ("mix 'hysteresis+depth_noise_d456+dropout' has 1 body; a split needs at least 2").
- Target: generate, `calibrated_kabsch learning --holds 0 1 2` (viewer files), `calibrated_kabsch.experiments run configs/experiments/demo.json`, `knee_viz dashboard --dataset standin_demo --e0 demo --coverage none --sta-off none --story none --note "STAND-IN DEMO: ..." --out outputs/viz/demo_standin.html`.
- `--story none` is new (`viz/knee_viz/dashboard.py`, `cli.py`): the summary panel then says "Not shown: the findings of STORY.md are results on the SKEL bodies (make demo-skel); this run does not reproduce them", because the stand-in page otherwise printed the SKEL numbers of STORY.md above stand-in figures. Test `viz/tests/test_dashboard.py::test_without_story_the_summary_says_not_shown`. Coverage, old against strict and STA-off panels say "Not shown: ..." (M14 code).
- Sizing: the first try (motions exam and random, learning K 0 to 3) took 4.8 + 59.8 + 117.0 + 1.2 s (generate, learning, runner, dashboard), over 3 min; cut to exam only and K 0 to 2: 50.4 s learning, 53.5 s runner.
- Timed: `/usr/bin/time -p make demo OPEN=` real 139.15 s (log `outputs/logs/m15_demo.log`), on this Mac (8 workers). Screenshot of the page checked by eye: STAND-IN DEMO note under the labels, viewer renders, six DOF and band figures from `standin_demo`, the four "Not shown" panels.
- `make check-fast` exit 0, 61.6 s wall (1392, 154, viz 147), log `outputs/logs/m15_step2_check_fast.log`.

Step 3, README: a "Demo" section before "Synthetic knee bend": results-are-synthetic box, the commands (`make setup`, `make demo-skel` about 2 s, `make demo` about 2.5 min, times of steps 1 and 2 on this Mac), what `demo-skel` needs, the output pages, `OPEN=`, one line per panel, the labels (SYNTHETIC, ASSUMED amplitudes, TRACKING-ONLY, STAND-IN DEMO, the four policy badges with flexion as the headline and the joint centre and translations as diagnostic only, CALIB_ORACLE).

Step 4, `docs/plan/DEMO_SCRIPT.md` rewritten: 5 minutes after STORY.md, seven steps, one line each of what to click and what to say (problem, limit, holds, prior and STA-off control, viewer with six DOFs and badges, coverage, January). Flexion is the headline; the joint centre and translations are marked diagnostic. Numbers only from records: 5.55 deg Kabsch, 1.25 deg prior plus one hold (row A K = 1), 1.29 deg holds only K = 1 (M14 step 5 table; the user's "one hold cuts 5.55 to 1.25" is the prior plus one hold, so the script names both); STA-off 4.4 and 0.43 deg, coverage 93 to 97 % and 80 to 85 % (STORY.md). Viewer controls named in the script checked against `learning.html` (Play, Worst body, ×10, Joint close-up).

Step 5, close:
- `make check` exit 0, 2:12 wall (calibrated_kabsch 1419, marker_tracking 154, viz 150), log `outputs/logs/m15_close_check.log`. `make regression` exit 0 (4 passed), log `outputs/logs/m15_close_regression.log`.
- Tag `v0.2-xmas` (annotated) on the M15 close commit, pushed.
- Demo commands and times on this Mac: `make demo-skel` 2.31 s, `make demo` 139.15 s (with `OPEN=`; both open the page in the browser without it).
- Open issues: (1) the MILESTONES acceptance "fresh clone, `make setup && make demo`" is not run here (this checkout has torch and SKEL installed; the stand-in path imports neither) and the human dry run is the user's; (2) M15 is a phase end in CLAUDE.md: `/code-review` and `/simplify` on the M15 diff and a `phase-5-done` tag were not part of the user's M15 steps and are not done, the user's call; (3) README CI badge and viewer screenshots (MILESTONES M15) not added; (4) the stand-in figures name `standin_demo` in their titles and the page note says STAND-IN DEMO, but the figure PNGs carry no STAND-IN DEMO line of their own.
- Next: January week 1 (MASTER_PLAN 9): tibia placement fix and E12, then E10 and E7; `/simplify` of phases 3 and 4.

#### Hand-off note (before the start)

Hand-off after the M14 close (context past half, stopped as the user asked). Plan per the user (2026-12-19): 1. `make demo-skel` builds the dashboard from the saved strict SKEL results and opens it, no recompute, under 1 min (`python -m knee_viz dashboard --open` already takes 2.5 s with the defaults). 2. `make demo`: stand-in fallback, tiny end-to-end run (generate, fit, estimate, dashboard) under 3 min, labelled stand-in (`--note`, and `--coverage none --sta-off none` or tiny runs of both). 3. README "Demo" section. 4. `docs/plan/DEMO_SCRIPT.md` rewrite, 5 minutes, after STORY.md. 5. `make check`, `make regression`, tag `v0.2-xmas`, push, print both demo commands.
Found at the hand-off: the Makefile targets `demo` and `demo-skel` call `python -m calibrated_kabsch compare` and `knee_viz dashboard --latest`, neither exists (subcommands: run, list, artefacts, generate, preview, consistency, learning, estimate; the runner is `python -m calibrated_kabsch.experiments run <config>`), and `configs/experiments/demo.json` does not exist. Both targets need rewriting.

### M14 Comparison figures and dashboard, cut for the demo (2026-12-19)

Decisions recorded before any new number (user, 2026-12-19; also in MASTER_PLAN 9 "M14 for the demo"):
a. Placement tightening, decided now, applied after the demo: femur lowest tattoo at least 50 mm above the lateral femoral epicondyle; tibia highest tattoo at least 50 mm below the tibial tuberosity (skin over the condyles excluded, the incision ends at the tubercle). Landmarks from the SKEL bone meshes per body. This milestone measures only, no regeneration.
b. The viewer shows all six DOF errors and the knee joint centre position error, each with its council badge (flexion REPORT, varus QUALIFY, IE CHANGE ONLY, translations WITHHOLD). Diagnostic display, not a result.

Plan:
1. Learning viewer bug: switching bodies leaves the old knee in the scene; remove and dispose meshes, materials and geometries on every switch; headless Chrome test (median, worst, median: mesh count constant); rebuild `outputs/viz/learning_strict_c00.html`.
2. Placement measurement (report only): per body, lowest femur tattoo to the lateral femoral epicondyle and highest tibia tattoo to the tibial tuberosity, along the bone long axis at pose 0; min / median / max and bodies failing the 50 mm rule.
3. Viewer panels: six DOF error time series and the knee joint centre error (x, y, z, distance) for Kabsch, holds only, prior plus holds, each with its badge.
4. Viewer polish: camera presets, method toggles, PNG export, shading.
5. `python -m knee_viz dashboard`: one offline page, viewer plus figures from saved results only, summary panel with STORY.md points and labels.
6. Dashboard smoke test. 7. Close: `/code-review` medium on the M14 diff, must-fix only, `make check`, tag `m14-done`, push.

Decisions after step 2 (user, 2026-12-19; also in MASTER_PLAN 9 "M14 for the demo" and "E12"):
- Femur placement passes the landmark rule on all 32 bodies (77.6 to 81.0 mm above the lateral epicondyle): no change.
- Tibia, applied after the demo: tuberosity = most anterior point relative to the shaft (T1, the strictest definition). Rule "highest tibia tattoo at least 50 mm below this point" on top of the middle-third rule; re-place the failing bodies (8 of 32), stop rule unchanged, regenerate the strict datasets.
- New experiment E12, placement stress test (count sweep 3 to 16 tattoos, distance sweep femur 50 to 600 mm and tibia band 0.2-0.4 to 0.6-0.9), recorded only; runs right after the demo in the same session as the tibia fix (January week 1).

Hand-off (context past half, stopped after step 4 as the user asked): steps 1 to 4 done and pushed. Next: step 5 `python -m knee_viz dashboard` (offline page: the learning viewer plus figures from saved results only; inputs: `outputs/experiments/e0_strict/b9c6340e…` (old vs strict, error vs K), `e0_strict_coverage/d3b23213…` (coverage per K), `e0_strict_sta_off/06e300ad…` (STA-off control), the M13 summary.csv per-band rows; STORY.md points; labels), step 6 its smoke test, step 7 close (`/code-review` medium on the M14 diff, `make check`, tag `m14-done`, push). Headless Chrome helper for tests: `viz/tests/viewers/browser.py`.

Step 1, body switch bug (learning viewer):
- Cause: `buildBody` removed `G[k]` only when it had a parent, but `G.bones` is a plain object, so the eight bone meshes of the previous body stayed in the scene on every switch (skin and markers were removed, nothing was disposed).
- Fix (`viz/knee_viz/templates/learning.html`): everything a body adds sits under one group `G.root`; a switch removes it and disposes every geometry and material under it (`disposeBody`). Tattoo spheres share two materials instead of one each. `#selftest` in the address switches median, worst, median and writes the scene's mesh count and the renderer's live geometries after each switch into a `pre#selftest` (no render loop in that mode, so headless Chrome's virtual time ends).
- Test `viz/tests/viewers/test_learning_browser.py` (helper `viz/tests/viewers/browser.py`: headless Chrome `--dump-dom`, software WebGL; skips without Chrome): hand-made payload with 4 and 6 tattoos, meshes 13 / 15 / 13 and live geometries 4 / 4 / 4. Run on a copy of the strict page with the old removal put back: meshes 33 / 41 / 49, geometries 6 / 10 / 14 (bug reproduced); with the fix 25 / 25 / 25 and 4 / 4 / 4.
- Rebuilt: `.venv/bin/python -m knee_viz learning --saved --out outputs/viz/learning_strict_c00.html` (files of M13b step 6, median skel_029, worst skel_001). Self test on it: `"Google Chrome" --headless=new --disable-gpu --use-angle=swiftshader --enable-unsafe-swiftshader --virtual-time-budget=8000 --dump-dom "file://.../learning_strict_c00.html#selftest"`: meshes 25 / 25 / 25, geometries 4 / 4 / 4 (log `outputs/logs/m14_step1_selftest.log`).
- `make check-fast` exit 0, 60.1 s wall (calibrated_kabsch 1391 passed, marker_tracking 154, viz 132), log `outputs/logs/m14_step1_check_fast.log`.

Step 2, placement measurement against decision a (report only, no regeneration):
- Command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python outputs/logs/m14_placement_landmarks.py configs/datasets/skel_pop32_strict_c00.json output/calibrated_kabsch/datasets/skel_pop32_strict_c00 outputs/logs/m14_placement_landmarks.csv` at `90c00df` (script, per-body CSV and log `outputs/logs/m14_placement_landmarks.{py,csv,log}`, not committed). Per body the holds motion exported with SKEL; pose 0 = its frame 0, the frame the strict layout was chosen on (skin against the saved `layout/<body>.npz`: 0.0 m on all 32 bodies). Tattoos: the saved placed tattoos (8 femur; 8 tibia, 7 on skel_017). The same 32 bodies and tattoos in every strict dataset (c00, c05, c09 share the population).
- How the landmarks are found (mine, recorded with the numbers): long axes from the SKEL joints at pose 0, femur = knee centre to hip centre, tibia = ankle centre to knee centre (tilted 2.8 to 4.4 and 6.8 to 10.3 deg from SKEL up). Lateral femoral epicondyle: among the femur-label vertices of the SKEL bone mesh between -30 and +60 mm along the femur axis from the knee centre, the one farthest along the lateral direction made orthogonal to the femur axis. Tibial tuberosity, two picks among the tibia-label vertices (SKEL label 'tibia + fibula') between -100 and -10 mm along the tibia axis: (T1) farthest along anterior made orthogonal to the tibia axis (anterior relative to the shaft), (T2) farthest along SKEL world anterior. T2 was added after looking: the SKEL tibia mesh (845 vertices) has no distinct tuberosity; on skel_029 its anterior edge relative to the shaft rises to 23.2 to 24.5 mm and stays flat within 1.3 mm from -50 to -130 mm (`outputs/logs/m14_tibia_profile.py`, log `m14_tibia_profile_skel_029.log`), so T1 lands on the start of the anterior crest. Distance: femur = (lowest femur tattoo - epicondyle) along the femur axis; tibia = (tuberosity - highest tibia tattoo) along the tibia axis; lowest and highest along the same axis.
- Min / median / max over the 32 bodies (mm; rule: both at least 50 mm):

  | quantity | min | median | max | bodies below 50 mm |
  |---|---|---|---|---|
  | femur: lowest tattoo above the lateral epicondyle, femur axis | 77.6 | 78.9 | 81.0 | 0 of 32 |
  | tibia: highest tattoo below the tuberosity T1 (anterior vs shaft), tibia axis | 43.0 | 55.2 | 68.7 | 8 of 32 (skel_005, 009, 013, 017, 021, 023, 027, 029; 42.9 to 49.8) |
  | tibia: highest tattoo below the tuberosity T2 (anterior in world), tibia axis | 64.8 | 74.6 | 108.4 | 0 of 32 |
  | check, along SKEL up instead: femur / tibia T1 / tibia T2 | 78.5 / 38.6 / 60.9 | 79.3 / 51.0 / 72.4 | 80.2 / 66.3 / 101.5 | 0 / 16 / 0 of 32 |
  | landmark heights along the axis from the knee centre: epicondyle / T1 / T2 / tibial plateau top | -1.1 / -95.1 / -75.6 / -21.7 | -1.0 / -81.4 / -65.5 / -19.1 | -0.9 / -71.1 / -34.1 / -16.1 | |
  | lowest femur tattoo / highest tibia tattoo, height along the axis | 76.6 / -157.5 | 77.9 / -139.5 | 80.0 / -119.7 | |

- Figure for a check by eye: `docs/plan/figures/m14_landmarks_skel_029.png` (`.venv/bin/python outputs/logs/m14_landmark_figure.py configs/datasets/skel_pop32_strict_c00.json output/calibrated_kabsch/datasets/skel_pop32_strict_c00 skel_029 docs/plan/figures/m14_landmarks_skel_029.png`): side and front view of the pose-0 SKEL bone vertices, both tattoo sets, the epicondyle and both tuberosity picks. Synthetic SKEL body.
- Reading: the femur rule holds on every body with about 28 mm to spare (the SKEL knee centre sits at epicondyle height, -1 mm, and the strict band starts 80 mm above it). The tibia result depends on the tuberosity definition, because the SKEL mesh has no distinct tuberosity: T1 fails 8 bodies by up to 7.1 mm, T2 fails none. Definition-free bound: the highest tibia tattoo of every body is at least 119.7 mm below the knee centre, so the tibia rule holds on all 32 bodies for any tuberosity at most 69.7 mm below the knee centre (the plateau top is 16 to 22 mm below it). Which definition counts, or a hand-placed landmark, is the user's call before the regeneration after the demo.

Step 3, six DOF and joint centre panels (decision b; diagnostic display, not a result):
- `viz/knee_viz/viewers/learning.py`: `dof_errors` (knee_angles.decompose of the estimated minus the true knee pose inv(F) @ T, from the saved camera-frame bone poses; the recomputed flexion and varus errors must equal the learning run's saved ones within 1e-6 deg, else ValueError; they do on the strict c00 files) and `joint_centre_error` (knee centre = femur anatomical frame origin, the SKEL knee joint at pose 0 carried by the femur; error = translation of inv(B_true_femur) @ B_est_femur in mm, true femur axes X right, Y anterior, Z proximal). Payload gains ie, ml, ap, pd, jc (x, y, z), jc_dist per method, `policy` (evaluation.policy per DOF) and `joint_centre_policy` = WITHHOLD (mine: a translation, as ml, ap, pd).
- Template: ten panels (six DOF, joint centre x, y, z, distance) for Kabsch, holds only and prior plus holds, each with its badge (REPORT, QUALIFY, CHANGE ONLY, WITHHOLD; hover gives the policy's meaning), a "Diagnostic display, not a result" notice above them; the side table now rows = six DOF plus joint centre distance, columns = the three methods. Fixed on the way: the page opened at K = 0 instead of 2 (a missing `k` in the address read as `Number(null)` = 0).
- Tests: `viz/tests/viewers/test_learning.py::test_six_dof_errors_and_joint_centre_error_on_hand_made_poses` (a 2 mm shift along e1 gives a 2 mm lateral shift error only; a femur shift moves the joint centre by it; NaN stays NaN); `test_learning_browser.py` (badges per panel, 3 lines each, 7 table rows, default K = 2).
- Rebuilt `outputs/viz/learning_strict_c00.html` (`--saved`); self test on it: meshes 25 / 25 / 25, ten panels with the badges above, 3 lines each (log `outputs/logs/m14_step3_selftest.log`). Screenshot checked by eye (headless Chrome, `#frame=60`).
- `make check-fast` exit 0, 61.6 s wall (1391, 154, viz 135), log `outputs/logs/m14_step3_check_fast.log`; `pytest viz/tests/viewers/test_learning.py` with the slow tests: 4 passed.

Step 4, viewer polish (`viz/knee_viz/templates/learning.html`; what worked is kept, the oblique view stays the default):
- Camera presets Oblique, Front, Side (lateral of the leg), Joint close-up (anterolateral, 0.59 m), on the true knee at the current frame, kept across body switches; `#view=close` etc. in the address. Show buttons for Kabsch, holds only, prior plus holds, in step with the legend checkboxes (scene and panels). Save PNG: the current view as `learning_<body>_K<k>_x<mag>_frame<i>_<view>.png` (renderer keeps its drawing buffer). Shading: standard materials, hemisphere fill plus key, fill and rim lights that move with the camera.
- Caught on the way: an inline comment swallowed `setPixelRatio` and `setClearColor` (black scene); found from a screenshot pixel, fixed before commit.
- Test `test_learning_browser.py::test_camera_presets_method_toggles_and_png_export` (preset distances, a Show button hides the method's bone and panel line and unchecks its checkbox, PNG data URL). Self test on the rebuilt strict page: distances 1.849 / 1.906 / 1.906 / 0.588 m, toggle as expected, PNG 49 kB (log `outputs/logs/m14_step4_selftest.log`). Screenshots checked by eye (`#frame=60`, `#frame=60&view=close&mag=10`).
- `make check-fast` exit 0, 69.8 s wall (1391, 154, viz 136), log `outputs/logs/m14_step4_check_fast.log`.

Step 5, `python -m knee_viz dashboard` (one offline page from saved results only):
- `viz/knee_viz/dashboard.py` (page: header with the labels SYNTHETIC, ASSUMED amplitudes, TRACKING-ONLY; summary panel = the limit and the four findings of `docs/plan/STORY.md`, read at build time; the learning viewer inlined as an iframe `srcdoc`; five figures as inline PNG) and `viz/knee_viz/plots/compare.py` (figures and exact pooling over families: RMSE = sqrt(sum n rmse^2 / sum n), coverage n-weighted). CLI: `python -m knee_viz dashboard [--dataset] [--learning] [--e0] [--coverage] [--sta-off] [--story] [--out] [--open]`; runner inputs by experiment name take the newest `<hash>/` under `outputs/experiments/<name>`. Every runner folder must have split `body_kfold` (else ValueError); learning files must carry a fold per body.
- Panels: (1) summary; (2) learning viewer; (3) error vs K for the six DOFs and the joint centre distance from the learning files (held-out bone poses, every test motion, K 0 to 3) with each council badge and the angle-space floor from e0_strict where the summary has it (flexion, varus; no IE band rows exist); (4) flexion and varus RMSE per knee-angle band (Kabsch, holds only K = 1, row A K = 0 and 1, floor) from e0_strict summary.csv; (5) coverage of the 68 and 95 % predictive bands per K, strict c00 and c09, targets shaded, from e0_strict_coverage; (6) old layout against strict, flexion RMSE vs K, exam and random only, from e0_strict errors.csv; (7) STA-off control from e0_strict_sta_off. Colours as in the viewer (Kabsch orange, holds only blue, prior + holds green).
- Command: `.venv/bin/python -m knee_viz dashboard` -> `outputs/viz/dashboard.html` (4.7 MB, 2.5 s wall). Inputs: learning `output/calibrated_kabsch/learning/skel_pop32_strict_c00` (f9cff2f69b1a), e0_strict b9c6340ecefc, e0_strict_coverage d3b23213c2e3, e0_strict_sta_off 06e300ad9f5d. Screenshot in headless Chrome checked by eye: summary, viewer (renders inside the iframe), five figures.
- Numbers on the page (RMSE, skel_pop32_strict_c00, 32 test bodies, every test motion, 8992 frames per cell; printed by `compare.six_dof_table` on the learning files above):

  | method | K | flexion deg | varus deg | IE deg | ML mm | AP mm | PD mm | joint centre mm |
  |---|---|---|---|---|---|---|---|---|
  | Kabsch | - | 5.55 | 5.95 | 5.93 | 11.82 | 9.72 | 20.39 | 24.06 |
  | holds only | 1 | 1.29 | 1.73 | 1.91 | 2.72 | 2.91 | 4.22 | 4.49 |
  | row A | 0 | 3.62 | 3.90 | 4.86 | 7.76 | 7.82 | 6.47 | 8.56 |
  | row A | 1 | 1.25 | 1.72 | 1.89 | 2.54 | 2.65 | 2.53 | 3.76 |
  | row A | 3 | 1.18 | 1.68 | 1.82 | 2.45 | 2.52 | 2.32 | 3.59 |

  Checks against earlier records: STA-off pooled Kabsch 4.40 and row A K = 0 0.43 deg flexion (STORY.md: 4.4, 0.43); old against strict pooled over families lies inside the per-family M13b values (`M13B_OLD_VS_STRICT.md`). Synthetic, ASSUMED amplitudes, TRACKING-ONLY; translations and the joint centre are WITHHOLD (diagnostic display, not a result).

Step 6, smoke test `viz/tests/test_dashboard.py` (no golden; hand-made learning predictions and three runner folders): page builds with all seven panels, five figures, the three labels and the STORY points, the viewer inlined (no `vendor/` fetch); `six_dof_table` reads all six DOFs and the joint centre (a femur shift of 4 / 2 / 1 mm gives that joint centre RMSE); pooling exact; a split that is not by body is refused; the CLI takes the newest runner folder by name. `make check-fast` exit 0, 59.3 s wall (1391, 154, viz 145), log `outputs/logs/m14_step6_check_fast.log`.

Step 7, M14 close:
- `/code-review` at medium on `m13b-done..HEAD`, two findings, both fixed (must-fix): (1) the six DOF panel showed IE (CHANGE ONLY) and the translations and joint centre (WITHHOLD) as absolute RMSE without the diagnostic label: figure title and section heading now say "IE, translations and joint centre: diagnostic display, not a result"; (2) the old against strict panel failed the whole page when a run had no `skel_pop32_cXX` / `_strict` pair (the stand-in demo): pairs are now any dataset `X_strict_Y` with its `X_Y` twin, and a missing pair, coverage run or STA-off run gives a panel that says "Not shown: ..." (`--coverage none`, `--sta-off none`; test `test_a_run_without_old_strict_pairs_coverage_or_sta_off_still_builds`). `/simplify` stays in January week 1 (MASTER_PLAN 9).
- `make check` exit 0, 2:11 wall (calibrated_kabsch 1418, marker_tracking 154, viz 149), log `outputs/logs/m14_close_check.log`. Dashboard rebuilt after the fixes: `.venv/bin/python -m knee_viz dashboard`.
- Open issues: IE has no angle-space floor in the summary (band rows exist for flexion and varus only); the six DOF panel reaches K = 3 (the learning files), the E0 panels K = 5.
- Next: M15 (demo and release).

### M13b Strict placement and coverage fix, before M14 (2026-12-19)

Decisions recorded before any new number (user, 2026-12-19; also in MASTER_PLAN 9 "Strict tattoo placement"):

a. Placement follows the council's strictest site rules (report 02, section A2.7), decided from surgical constraints, not from error results. Conservative: when in doubt, exclude.
- Femur: distal lateral thigh over the iliotibial band, 80 to 150 mm above the joint line (knee joint centre height at pose 0), skin normals in the lateral to anterolateral sector only. Excluded: medial and anterior thigh (incision from the tibial tubercle to two fingers above the patella, Harris and Oni 2024; quadriceps skin motion), proximal thigh (tourniquet), skin over the condyles, posterior thigh.
- Tibia: anteromedial tibial face, middle third only (one third to two thirds of the tibia length below the joint line, per body), skin normals in the anteromedial sector only. Excluded: upper shank near the tuberosity (incision, largest shank motion), distal third (stockinette and foot wrap), malleoli, calf, lateral shank.
- Cameras: two, one lateral for the thigh, one anteromedial for the shank. Every tattoo faces its camera within 60 deg in every pose.
- If any body has fewer than 6 admissible sites on a segment: stop and report. Never relax the rules to fit.
- How the words become numbers (mine, conservative reading, recorded before any count): the sector is the azimuth of the outward skin normal at pose 0 in the horizontal plane (SKEL world y up), 0 deg anterior, 90 deg lateral or medial. Femur 45 to 90 deg toward lateral (from anterolateral to lateral, nothing posterior of lateral, nothing anterior of anterolateral). Tibia 22.5 to 67.5 deg toward medial (the 45 deg compass sector around anteromedial). A normal more than 45 deg from the horizontal has no clear sector and is excluded. Heights along SKEL world y from the knee joint centre at pose 0; tibia length = knee joint centre to ankle joint centre at pose 0. A vertex belongs to the bone of its largest SKEL skin weight (as today). "Every pose": every frame of every motion of the body, holds included.
- Camera numbers (mine): lateral camera 0.60 m lateral of the femur band centre (knee centre + 115 mm up), at its height, looking at it; anteromedial camera 0.60 m along the horizontal anteromedial bisector from the tibia band centre (half the tibia length below the knee centre), looking at it. Markers and truth in the lateral camera's frame; the anteromedial camera's pose in it is known exactly (ASSUMED perfect rig calibration). Depth noise runs along each tattoo's own camera ray.
- Anthropometrics (tissue thickness) stay measured on the old patch region, so the same bodies keep the same artefact amplitudes and only the placement changes.

b. Uncertainty: predictive sd = sqrt(posterior variance + noise variance). Noise variance per DOF, K and knee-angle band, from the error spread of holds only on the training bodies by inner cross-validation. Target coverage on test bodies: 68 % band 60 to 76 %, 95 % band 90 to 98 %.

c. Change errors pair frames by first-pass flexion (approved). M14 close runs `/code-review` only; `/simplify` stays in January week 1.

Plan:
1. Placement as a dataset setting (`placement`: sectors, distance limits, femur absolute in mm, tibia as fractions of the tibia length, camera setup); absent = today's layout, old configs byte-identical (test).
2. Strict layout; per body and segment: admissible vertices, tattoos placed, patch extent (mm); one PNG per segment of 3 bodies (admissible region and tattoos on the SKEL mesh).
3. `_strict` configs for skel_pop32 c00, c05, c09, both E10 controls and sta_off, generated in the background; skinning check on the shared-slide control.
4. E0 on the three `_strict` datasets; one table old against strict; do the M8c conclusions hold?
5. Coverage fix (b): refit on skel_pop32_strict_c00, coverage per K before and after on c00 and c09.
6. Only if the M8c conclusions hold: MAIN_DATASET to `_strict`, STORY.md numbers, learning viewer rebuilt.

Site count before step 1 (stop rule a fired, report only, no code or data change):
- Command: `OMP_NUM_THREADS=1 .venv/bin/python outputs/logs/strict_site_count.py outputs/logs/strict_site_count.csv` at `d45dd77` (clean); script, per-body CSV and printout `outputs/logs/strict_site_count.{py,csv,log}` (not committed). The 32 bodies of skel_pop32 (population seed 0, the same bodies in c00, c05, c09), holds motion exported with SKEL. Rules exactly as recorded above. Facing checked on every frame of the holds motion only (deepest hold hip 55, knee 110 deg); the other motions can only remove sites, so these counts are upper bounds.
- Per segment, min / median / max over the 32 bodies:

  | segment | vertices of the bone in the distance band | of those in the sector | of those facing their camera in every holds frame (admissible, upper bound) | bodies with fewer than 6 | median edge length in the band (mm) |
  |---|---|---|---|---|---|
  | FEMUR (80 to 150 mm, 45 to 90 deg lateral) | 37 / 40.5 / 50 | 3 / 5 / 8 | 2 / 3 / 6 | 29 of 32 | 29.7 |
  | TIBIA (1/3 to 2/3 of the tibia, 22.5 to 67.5 deg medial) | 52 / 54.5 / 57 | 8 / 8 / 11 | 8 / 8 / 11 | 0 of 32 | 37.3 |

  Femur admissible counts: 2 sites on 9 bodies, 3 on 14, 4 on 3, 5 on 3, 6 on 3. No body has 8.
- Reading: the femur region (70 mm high, a 45 deg arc of the thigh, about 60 mm wide) holds about two rings of the SKEL leg mesh (691 skin vertices on the leg, edges about 30 mm in the band), so 3 to 8 vertices fall in it and the lateral camera check removes about two more. The tibia region passes on every body. Physically, a 70 x 60 mm patch also holds only about four 30 mm tattoos side by side.
- Stopped here as rule a says; rules not relaxed. Step 1 (the placement setting) not started, because its form depends on the decision. Options for the user: (1) sites at surface points inside the mesh triangles (barycentric, carried by the same skinning) instead of vertices, rules unchanged; caveat: points inside one triangle move by linear interpolation, so close sites add little independent skin information; (2) fewer femur tattoos per body (3 is the rigid-fit minimum), which changes the 6-site rule; (3) different site rules; any of these is the user's call.

User decision (2026-12-19), recorded before any new number (also MASTER_PLAN 9 and E10):
a. Femur and tibia tattoos sit at surface points inside mesh triangles (barycentric, moving with the skin by interpolation of the triangle's vertices). The site rules stay exactly as recorded in `d45dd77` (sectors, distance bands, camera facing in every frame, tilt limit), evaluated per surface point with interpolated normals.
b. 8 tattoos per segment by farthest-point sampling over the admissible surface, minimum spacing 15 mm. Stop rule: at least 6 points with 15 mm spacing must fit in the admissible region on every body; if any body fails, stop and report. Never relax the site rules. Fallback only on the user's decision: fewer femur tattoos.
c. Caveat in MASTER_PLAN E10: points inside one triangle move by linear interpolation, so the simulator shows no skin deformation finer than the mesh edge length (about 30 mm on the thigh). An E10 null result on SKEL means no information at that scale, not none in the skin.
- Camera facing is checked on every frame of every motion of the body (holds, exam, screw_home, random), not only the holds.
- How the words become numbers (mine): candidate points are the centroids of an 8 x 8 subdivision of every skin triangle whose three vertices belong to the segment's bone (each stands for 1/64 of its triangle's area, which gives the admissible area); a point's normal is the normalised barycentric mix of the vertex normals. "Points that fit at 15 mm": greedy farthest-point sampling over the admissible points at pose 0 from the most distal one, stopped when the next point would be closer than 15 mm to a chosen one (a maximal 15 mm set). The tattoos are its first 8.

Plan (replaces steps 1 and 2 above): 1. `placement` dataset setting (sectors, distances, cameras, surface points, spacing), absent = today, committed config hashes unchanged (test). 2. Strict layout in generation (all motions exported before the layout; depth noise along each tattoo's own camera), per-body report and three PNG per segment. Steps 3 to 6 as above; step 5 as decision b above.

Step 1, placement setting (done, `ac62f0f`): `sim/placement.py` (`SegmentRule`: sector_deg, toward, distance, distance_unit 'mm' or 'tibia_length'; `Placement`: both rules, max_tilt_deg, max_view_deg, cameras 'lateral_thigh_anteromedial_shank', camera_distance_m, sites 'surface', subdivision, min_spacing_mm, min_tattoos), dataset key `placement`, out of `to_dict` when absent, `PLACEMENT_LABEL` added to the shard label when set. Test `tests/sim/test_placement.py`: the config hashes of all 13 dataset configs committed before M13b are pinned and unchanged; placement round-trips, enters the hash and label; bad values refused.

Step 2, strict layout (code done, `018b802`; data stopped by rule b):
- Code: `sim/strict_layout.py` (candidates, rules, cameras, farthest-point sampling with spacing, `StrictLayoutError`, `layout_record`), `shards.strict_body_layout`, `BodyLayout` gains `triangles`, `weights`, `T_world_cams` (absent for old layouts) and `points()`; shard extras gain `tattoo_triangles`, `tattoo_weights`, `T_world_cams` for strict layouts only; `MarkerContext.T_markers_cam_of` and `depth_noise_d456.ray_noise` (each tattoo's noise along its own camera's ray, same draws); `generate.body_shards` exports every motion before a strict layout and writes `layout/<body_id>.npz`. Default path unchanged: smoke generated from a worktree at `ac62f0f` (module path checked) and from the working tree, `git_commit='x'`: 0 of 26 files differ (`cmp`). Tests `tests/sim/test_strict_layout.py` (7, stand-in body with a wider test-only placement: every placed point within band, sector and spacing and facing its camera in every frame; stop rule; shard markers are the interpolated points in the femur camera frame; depth noise along the own camera's ray). `make check-fast` exit 0 (1364 passed, 41.8 s; marker_tracking 154; viz 125), log `outputs/logs/m13b_check_fast.log`.
- Config `configs/datasets/skel_pop32_strict_c00.json` (c00 plus the placement of decision a, numbers as recorded). Not generated.
- Count: `OMP_NUM_THREADS=1 .venv/bin/python outputs/logs/strict_layout_count.py configs/datasets/skel_pop32_strict_c00.json outputs/strict_layout` at `018b802` (code as committed), every motion (holds, exam, screw_home, random) exported with SKEL per body; per-body CSV `outputs/strict_layout/report.csv`, printout `outputs/logs/strict_layout_count.log` (not committed). Min / median / max over the 32 bodies:

  | segment | admissible area (cm2) | points that fit at 15 mm | tattoos placed | patch extent (mm) | bodies failing |
  |---|---|---|---|---|---|
  | FEMUR | 22.4 / 30.2 / 40.0 | 9 / 12 / 17 | 8 on every body | 73 to 87 (heights 80.0 to 150.0 mm) | 0 of 32 |
  | TIBIA | 0.0 / 2.2 / 5.7 | 0 / 2 / 3 (9 bodies no admissible point) | none | none | 32 of 32 |

- Which motion removes the tibia: `OMP_NUM_THREADS=1 .venv/bin/python outputs/logs/strict_facing_by_motion.py configs/datasets/skel_pop32_strict_c00.json outputs/logs/strict_facing_by_motion.csv` (same code; log `outputs/logs/strict_facing_by_motion.log`). Admissible area with the camera check on one motion alone, min / median / max cm2:

  | segment | band and sector only | holds | exam | screw_home | random | all motions |
  |---|---|---|---|---|---|---|
  | FEMUR | 35.0 / 46.0 / 60.0 | 22.4 / 30.2 / 40.0 | 25.2 / 34.3 / 44.1 | 35.0 / 46.0 / 60.0 | 29.7 / 39.5 / 49.6 | 22.4 / 30.2 / 40.0 |
  | TIBIA | 49.0 / 69.2 / 84.2 | 49.0 / 69.2 / 84.2 | 49.0 / 69.2 / 84.2 | 0.0 / 2.2 / 5.8 | 9.6 / 44.2 / 63.7 | 0.0 / 2.2 / 5.7 |

- Reading: `screw_home` flexes the knee to 90 deg with the hip at 0, so the shank swings back towards horizontal and its anteromedial face turns down, away from a fixed horizontal anteromedial camera (worst frame at knee 90 deg on the median body). Holds and exam flex the hip with the knee and keep the whole tibia region; `random` also removes part of it. The femur passes on every body with 9 to 17 points.
- Stopped as rule b says; no rule relaxed, no strict dataset generated, no PNG drawn (step 2's figure waits for a layout that passes). Options for the user: (1) leave screw_home out of the camera check, or out of the strict datasets' motions (the old-against-strict table would then compare on exam and random only); (2) make screw_home flex the hip with the knee, as exam does (changes the motion for the strict datasets only); (3) a different camera setup for the shank (e.g. tilted down, or one per motion); (4) fewer tibia tattoos. Any of these is the user's call.

User decision (2026-12-19), recorded before any new number (also MASTER_PLAN 9):
a. `screw_home` with the hip at 0 and the knee at 90 deg is unrealistic for supine knee replacement: the foot stays on the table (flexion pad at 90 deg, bar at 20 deg, Harris and Oni 2024), so the hip flexes with the knee. New motion preset `screw_home_supine`: the same knee path as `screw_home`, hip flexion coupled to knee flexion as in `exam` (0.5 deg per deg). The `_strict` datasets use it in place of `screw_home`; the old preset and the old datasets stay unchanged (test). Site rules unchanged, stop rule unchanged.
b. Old-against-strict comparisons use `exam` and `random` only (both unchanged). `screw_home_supine` is reported on its own.
c. Demo fallback: if steps 4 and 5 are not done by Monday evening (2026-12-21), the demo uses the old datasets plus a slide on strict placement in progress.

Plan (continues step 2): 1. `screw_home_supine` preset; recount admissible area and points at 15 mm per body and segment, camera check on holds, exam, screw_home_supine and random; stop if any body fails. 2. One PNG per segment for 3 bodies (admissible region and placed tattoos on the SKEL mesh) under `docs/plan/figures/`. 3. `_strict` datasets (c00, c05, c09, both E10 controls, sta_off) in the background; skinning check on the shared-slide control. 4. E0 on the three `_strict` datasets, one table old against strict (exam and random only). 5. Coverage fix. 6. Only if the M8c conclusions hold: MAIN_DATASET, STORY.md, learning viewer.

Step 1 with screw_home_supine (passes the stop rule on every body):
- Code: `sim/motion_presets.screw_home_supine` (`screw_home`'s table with `hip_flex_deg` = 0.5 x `flexion_deg`), registered in `PRESETS`. Tests (`tests/sim/test_motion_table.py`): `screw_home`'s table is pinned by its sha256 (unchanged); `screw_home_supine` equals `screw_home` in every column but `hip_flex_deg`. The 13 old dataset configs keep their pinned hashes (`tests/sim/test_placement.py`). `configs/datasets/skel_pop32_strict_c00.json`: motions exam, screw_home_supine, random (never generated before, so no hash to keep).
- Count: `OMP_NUM_THREADS=1 .venv/bin/python outputs/logs/strict_layout_count.py configs/datasets/skel_pop32_strict_c00.json outputs/strict_layout_supine` and `OMP_NUM_THREADS=1 .venv/bin/python outputs/logs/strict_facing_by_motion.py configs/datasets/skel_pop32_strict_c00.json outputs/logs/strict_facing_by_motion_supine.csv` at `30acf97` plus the preset and the config change (the same scripts as the stopped count); every motion of the body exported with SKEL (holds, exam, screw_home_supine, random), camera check on every frame of all four. Logs `outputs/logs/strict_layout_count_supine.log`, `strict_facing_by_motion_supine.log`, summary `strict_supine_reading.log`; per-body CSV and layout files `outputs/strict_layout_supine/` (not committed). Min / median / max over the 32 bodies:

  | segment | admissible area (cm2) | points that fit at 15 mm | tattoos placed | patch extent (mm) | heights of the tattoos (mm) | bodies failing |
  |---|---|---|---|---|---|---|
  | FEMUR | 22.4 / 30.2 / 40.0 | 9 / 12 / 17 | 8 on every body | 72.8 / 78.0 / 87.0 | +80.0 to +150.0 | 0 of 32 |
  | TIBIA | 9.6 / 44.2 / 63.7 | 7 / 18 / 26 | 8 on 31 bodies, 7 on skel_017 | 119.9 / 144.1 / 160.5 | -314.6 to -117.1 | 0 of 32 |

  Admissible area with the camera check on one motion alone, min / median / max cm2:

  | segment | band and sector only | holds | exam | screw_home_supine | random | all motions |
  |---|---|---|---|---|---|---|
  | FEMUR | 35.0 / 46.0 / 60.0 | 22.4 / 30.2 / 40.0 | 25.2 / 34.3 / 44.1 | 25.3 / 34.5 / 44.1 | 29.7 / 39.5 / 49.6 | 22.4 / 30.2 / 40.0 |
  | TIBIA | 49.0 / 69.2 / 84.2 | 49.0 / 69.2 / 84.2 | 49.0 / 69.2 / 84.2 | 49.0 / 69.2 / 84.2 | 9.6 / 44.2 / 63.7 | 9.6 / 44.2 / 63.7 |

- Reading: with the hip flexing, screw_home_supine keeps the whole tibia region in view (as exam does). The tibia is now limited by `random` alone (its random hip and knee curves), worst on skel_017 (9.6 cm2, 7 points at 15 mm, so 7 tibia tattoos there: the stop rule needs 6, the layout places up to 8). The femur is limited by the holds (hip 55, knee 110 deg), unchanged from the stopped count. Old datasets and the old `screw_home` unchanged.

Step 2 figure (for a check by eye):
- Code: `knee_viz/plots/placement.py` and `python -m knee_viz placement <layout folder> --out <folder>`: per segment one PNG, three bodies (smallest, median and largest admissible area of that segment), the pose-0 SKEL skin seen from the segment's own camera (orthographic, painter's order, back faces culled; vertical axis = height above the knee centre, mm), admissible surface points, placed tattoos with their index, the distance band. `strict_layout.layout_record` gains `<segment>_band_m` (signed band heights above the knee centre). Tests `viz/tests/plots/test_placement.py` (hand-made cylinder layouts: view axes, culling, body pick, one PNG per segment, old files refused), `tests/sim/test_strict_layout.py::test_layout_record_holds_the_band_as_signed_heights`. `make check-fast` exit 0 (1368 passed, 38.8 s; marker_tracking 154; viz 131), log `outputs/logs/m13b_step2_check_fast.log`.
- Command: `.venv/bin/python outputs/logs/add_band_to_layouts.py configs/datasets/skel_pop32_strict_c00.json outputs/strict_layout_supine` (the step 1 layout files were written before the band key; it adds the band from the same config), then `.venv/bin/python -m knee_viz placement outputs/strict_layout_supine --out docs/plan/figures`.
- Figures: `docs/plan/figures/placement_femur.png` (skel_000 22.4 cm2, skel_020 30.5, skel_017 40.0), `docs/plan/figures/placement_tibia.png` (skel_017 9.6 cm2, skel_024 44.6, skel_010 63.7). Synthetic SKEL bodies at pose 0.
- What they show: the femur region is a slanted parallelogram between 80 and 150 mm, about 40 to 60 mm wide; the tibia region is a strip about 30 to 60 mm wide in the middle third. On skel_017 the tibia region is two islands (upper 3, lower 4 tattoos): `random` removes its middle.

Step 3, `_strict` datasets (`6a569e8` configs; each = its old config + the placement + screw_home_supine for screw_home + a label suffix; the E10 control and sta_off keys unchanged):
- Command per dataset: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch generate --config configs/datasets/<name>.json` at `6a569e8` (clean), three chains of two side by side (`outputs/logs/gen_strict.sh`, logs `outputs/logs/gen_<name>.log`, summary `gen_strict_summary.log`). All exit 0, 128 shards of 32 bodies each, 2 workers: strict_c00 11.8 MB 535.0 s, strict_c05 11.8 MB 531.8 s, strict_c09 11.8 MB 536.0 s, strict_e10_bone_fixed 11.5 MB 542.7 s, strict_e10_shared_slide 11.8 MB 541.7 s, strict_sta_off 10.3 MB 546.7 s. Every body passed the stop rule in generation (no StrictLayoutError).
- Skinning check on the shared-slide control: `.venv/bin/python outputs/logs/skinning_check.py output/calibrated_kabsch/datasets/skel_pop32_strict_e10_shared_slide outputs/logs/skinning_check_strict_shared_slide_pairs.csv` (same script as the old check; log `outputs/logs/skinning_check_strict_shared_slide.log`). Largest change of a true tattoo distance against pose 0, over every pair, frame and motion:

  | segment | pairs (32 bodies x 4 motions) | largest change, strict (mm) | old layout (mm) | per pair worst over motions, median / p90 / p99 (mm), strict | worst case |
  |---|---|---|---|---|---|
  | FEMUR (tattoos +80 to +150 mm) | 3584 | 13.6 | 56.5 | 3.5 / 7.2 / 10.2 | skel_007, the 80 and 150 mm tattoos, holds hip 55 knee 110 deg |
  | TIBIA (tattoos -315 to -117 mm) | 3556 (skel_017 has 7) | 17.1 | 36.0 | 3.9 / 10.0 / 15.8 | skel_010, the -315 and -158 mm tattoos, holds hip 55 knee 110 deg |

  By motion (largest, FEMUR / TIBIA): holds 13.6 / 17.1, exam 12.8 / 14.1, screw_home_supine 12.5 / 14.1, random 11.4 / 13.8. Reading: the strict bands keep the femur tattoos out of the hip and knee-crease skin, so the largest femur change falls from 56.5 to 13.6 mm and the tibia from 36.0 to 17.1 mm; the extremes are still the pair spanning the whole band at the deepest hold. Tibia pairs with both tattoos within 150 mm of the knee (240 pairs): 6.7 mm.

Step 4, E0 old against strict:
- Run: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch.experiments run configs/experiments/e0_strict.json` at `7666445` (clean; old and strict c00, c05, c09; Kabsch, holds only, row A, oracle_angle; K 0 to 5), 871 s, exit 0, log `outputs/logs/m13b_e0_strict.log`, output `outputs/experiments/e0_strict/b9c6340ecefcd3a10ffbbda9755f129d4c09eedd/`. Check: the old c00 and c09 rows of its table.csv equal `e0_m13`'s (224 rows, largest difference 0.0).
- Table (per family; flexion and varus median and RMSE, old / strict; exam and random only; Kabsch, holds only K = 1, row A K = 0 and 1, angle floor): `docs/plan/M13B_OLD_VS_STRICT.md`, made by `.venv/bin/python outputs/logs/m13b_old_vs_strict.py <run>/errors.csv outputs/logs/m13b_old_vs_strict.md`. Synthetic, ASSUMED amplitudes and consistency, TRACKING-ONLY; the floor is CALIB_ORACLE.
- Kabsch RMSE on strict: flexion 2.91 to 6.40 deg (old 1.47 to 3.55), varus 1.64 to 6.54 deg (old 2.27 to 5.83), over datasets and families: the small strict patches roughly double the flexion error.
- M8c checks, RMSE differences (deg), range over the four families, exam and random:


  | layout | dataset | dof | row A K=0 - Kabsch | row A K=1 - holds K=1 | row A K=2 - holds K=2 | holds K=1 - floor | holds K=2 - floor |
  |---|---|---|---|---|---|---|---|
  | old | c00 | flexion | -0.73 to +0.36 | -0.04 to +0.00 | -0.01 to +0.02 | -0.05 to +0.29 | -0.08 to +0.06 |
  | old | c00 | varus | -0.09 to +0.11 | -0.00 to +0.01 | -0.00 to +0.00 | -0.38 to -0.04 | -0.39 to -0.04 |
  | old | c05 | flexion | -0.72 to +0.07 | -0.01 to +0.01 | -0.02 to +0.02 | -0.05 to +0.11 | -0.05 to +0.02 |
  | old | c05 | varus | -1.05 to +1.45 | -0.01 to +0.00 | -0.00 to +0.00 | -0.40 to +0.60 | -0.40 to -0.02 |
  | old | c09 | flexion | -1.04 to -0.04 | -0.00 to +0.00 | -0.00 to +0.00 | -0.06 to +0.04 | -0.06 to -0.00 |
  | old | c09 | varus | +0.02 to +0.28 | -0.01 to +0.00 | -0.00 to +0.00 | -0.44 to +0.96 | -0.43 to +0.02 |
  | strict | c00 | flexion | -2.75 to -1.47 | -0.07 to -0.03 | -0.03 to -0.03 | +0.06 to +0.54 | +0.05 to +0.14 |
  | strict | c00 | varus | -2.71 to -1.45 | -0.02 to +0.00 | -0.00 to +0.00 | +0.07 to +0.32 | +0.06 to +0.07 |
  | strict | c05 | flexion | -3.79 to -1.53 | -0.05 to -0.03 | -0.04 to -0.02 | +0.06 to +0.31 | +0.05 to +0.13 |
  | strict | c05 | varus | -1.09 to +0.31 | -0.26 to +0.02 | -0.03 to -0.00 | +0.09 to +1.11 | +0.06 to +0.11 |
  | strict | c09 | flexion | -4.24 to -0.92 | -0.07 to -0.03 | -0.04 to -0.02 | +0.07 to +0.17 | +0.06 to +0.14 |
  | strict | c09 | varus | -0.04 to +0.30 | -0.31 to +0.03 | -0.07 to +0.01 | +0.10 to +1.54 | +0.05 to +0.16 |

- Reading (3 lines):
  1. Prior helps at K = 0 only: holds, and more clearly than on the old layout. Row A at K = 0 lowers the strict flexion RMSE by 0.9 to 4.2 deg against Kabsch at every consistency, c00 included (old c00: -0.73 to +0.36); varus gains at c00 (1.5 to 2.7), mixed at c05 and none at c09 (-0.04 to +0.30). From K = 1 row A is within 0.07 deg of holds only in flexion everywhere; in varus within 0.02 at c00, but up to 0.26 / 0.31 deg better at K = 1 on c05 / c09, within 0.07 from K = 2.
  2. Holds only near the floor from K = 1: holds in flexion (K = 1: +0.06 to +0.54 deg, K = 2: +0.05 to +0.14) and in varus for three families; nonlinear_flexion varus needs K = 2 (K = 1: up to +1.11 / +1.54 deg at c05 / c09, as on the old layout's +0.60 / +0.96; K = 2: within +0.16 everywhere). On strict, holds only never undercuts the angle floor (the old layout had values down to -0.44).
  3. So the M8c conclusions hold on the strict placement, with one qualifier: on strict the K = 0 prior also helps at consistency 0 (likely a layout-driven Kabsch error shared by all bodies, not slide; not tested). screw_home_supine on its own (strict, RMSE flexion / varus): Kabsch 3.3 to 7.1 / 1.7 to 7.1, holds only K = 1 0.42 to 1.92 / 0.77 to 2.45, floor 0.45 to 1.86 / 0.73 to 2.43 deg (full lines at the end of the table document).

User decisions for steps 5 to 6 (2026-12-19), recorded before any new number (replace decision b above):
a. Coverage noise comes from row A's own errors, not from holds only (holds-only error contains the between-holds curve error that the posterior sd already covers, so it would count it twice at every K). Inner cross-validation over the training bodies: fit row A on the inner training bodies, predict the inner held-out bodies; per DOF, K and knee-angle band (binned by first-pass flexion): noise variance = mean squared row A error minus mean posterior variance, floored at 0. Predictive sd = sqrt(posterior variance + noise variance).
b. Holds only gets its own band: its mean squared error per DOF, K and band, same binning. Coverage is reported for holds only too.
c. If the 95 % band falls below target from heavy tails, report it, do not tune. Quantile intervals per band are the January fix.
d. skel_017 with 7 tibia tattoos in two islands is accepted, recorded as a known case.
Steps: 5. coverage fix as in a and b, deployed model refit on skel_pop32_strict_c00, coverage per K (68 and 95 %, flexion and varus, before and after, row A and holds only) on strict c00 and c09; target 68 % band 60 to 76 %, 95 % band 90 to 98 %. 5b. shared-error check: e0 on strict sta_off through the runner (Kabsch, holds only K = 1, row A K = 0 and 1, flexion and varus median and RMSE) next to strict c00, two lines on whether SKEL skinning at the strict sites explains the doubled Kabsch error and the K = 0 prior gain at consistency 0. 6. If the M8c conclusions hold (step 4: they do): MAIN_DATASET to `_strict`, STORY.md numbers (5b as a caveat to the K = 0 claim), learning viewer rebuilt, `make check`, tag `m13b-done`, push.

Step 5, coverage fix (code `6cbd222`):
- Code: `core/correction/noise.py` (`PredictiveNoise`: noise variance per K, DOF and knee-angle band of the first-pass flexion, `EDGES_DEG` = the M13 bands; a flexion outside them takes the nearest band; JSON round trip; no truth). `learning/noise.py`: `row_a_noise` (decision a: inner cross-validation over the train bodies, the split of the tau tuning; noise variance = mean squared row A error - mean posterior variance, floored at 0; a band without frames takes its K and DOF's pooled value) and `holds_only_noise` (decision b: mean squared holds-only error on the train bodies). Mine, recorded here: the inner fits reuse the outer fit's tau and noise scale per K (the tuning already ran over this inner split; retuning it in every inner fold would repeat it four times). Rows gain `psd_flexion_deg`, `psd_varus_deg` (predictive sd; row A and holds only; row B, Kabsch and the oracles NaN); `sd_*` unchanged (the "before"). `summary.csv` coverage rows gain `sd_kind` (posterior, predictive); `table.md` shows both. Deployed model: `fit_model` adds the row A noise; model format 3 stores it (formats 1 and 2 refused with "Refit"); `CorrectionCalibration.describe` reports the predictive sd when the model has a noise, otherwise the posterior sd as before. `table.csv` rows unchanged (registry and runner tests: M8c rows bit for bit).
- Tests: `tests/core/correction/test_noise_table.py` (band lookup, clamping, predictive sd, round trip, refusals, edges equal `angle_bands.EDGES_DEG`), `tests/learning/test_noise_estimate.py` (hand-made table: subtraction, floor, pooled empty band; slow: row A and holds-only noise on the tiny dataset), store round trip with noise, calibration predictive sd = sqrt(post^2 + var of its K and band), summary per sd kind, runner and registry updated.
- Runs at `6cbd222` (clean), `outputs/logs/m13b_step5_runs.sh` (three jobs side by side, `OMP_NUM_THREADS=1`), all exit 0:
  - `.venv/bin/python -m calibrated_kabsch.experiments run configs/experiments/e0_strict_coverage.json` (strict c00 and c09; kabsch, holds only, row A; K 0 to 5), 213 s, log `outputs/logs/m13b_e0_strict_coverage.log`, output `outputs/experiments/e0_strict_coverage/d3b23213c2e3823df5c85cf2e7eeaa9c11d60c62/`.
  - `.venv/bin/python -m calibrated_kabsch.learning fit --dataset skel_pop32_strict_c00`, 35 s, config_hash `fa1e19c5026aec03f9c8d669788349d5125ad019`, `outputs/models/skel_pop32_strict_c00` (32 train bodies, K 0 to 5, with noise; noise sd per band in `outputs/logs/m13b_deployed_noise.log`: K = 0 flexion 1.18 deg at -5..15 up to 5.68 deg at 90..105; K = 1 flexion 0.95 to 1.88, varus 1.14 to 2.81 deg).
- Reading: `.venv/bin/python outputs/logs/m13b_step5_reading.py <coverage run> <sta_off run>`, log `outputs/logs/m13b_step5_reading.log`. Coverage pooled over the four families and every test motion (exam, screw_home_supine, random), 8992 frames per row; synthetic, ASSUMED amplitudes, TRACKING-ONLY. Flexion 68 / 95, varus 68 / 95:

  | dataset | method | K | before (posterior sd) | after (predictive sd) |
  |---|---|---|---|---|
  | strict c00 | row A | 0 | 0.282 / 0.608, 0.398 / 0.641 | 0.736 / 0.932, 0.725 / 0.945 |
  | strict c00 | row A | 1 | 0.349 / 0.568, 0.205 / 0.378 | 0.841 / 0.955, 0.802 / 0.944 |
  | strict c00 | row A | 2 to 5 | 0.031 to 0.221 / 0.061 to 0.406, 0.026 to 0.087 / 0.051 to 0.172 | 0.846 to 0.851 / 0.961 to 0.963, 0.816 to 0.817 / 0.943 |
  | strict c00 | holds only | 0 | no band | 0.681 / 0.946, 0.698 / 0.959 |
  | strict c00 | holds only | 1 to 5 | no band (sd 0) | 0.838 to 0.850 / 0.953 to 0.963, 0.800 to 0.817 / 0.943 to 0.945 |
  | strict c09 | row A | 0 | 0.360 / 0.611, 0.172 / 0.313 | 0.725 / 0.945, 0.725 / 0.934 |
  | strict c09 | row A | 1 to 5 | 0.019 to 0.321 / 0.041 to 0.536, 0.017 to 0.138 / 0.033 to 0.269 | 0.770 to 0.775 / 0.945 to 0.948, 0.749 to 0.775 / 0.942 to 0.950 |
  | strict c09 | holds only | 0 | no band | 0.663 / 0.966, 0.733 / 0.931 |
  | strict c09 | holds only | 1 to 5 | no band (sd 0) | 0.756 to 0.768 / 0.946 to 0.947, 0.744 to 0.774 / 0.940 to 0.949 |

- Against the target (68 % band 60 to 76 %, 95 % band 90 to 98 %): the 95 % band is in target in every row (0.931 to 0.966). The 68 % band is in target at K = 0 everywhere and on c09 for holds only and row A varus; it is too wide on c00 from K = 1 (0.80 to 0.85) and just above on c09 row A flexion from K = 1 (0.770 to 0.775). Cause, heavy tails: frames beyond 3 predictive sd are 1.3 to 1.9 % (a Gaussian has 0.27 %), so the tail frames inflate the mean squared error and the Gaussian band is too wide in the middle while the 95 % band lands on target. Not tuned (decision c); quantile intervals per band are the January fix. Per family the bands are not calibrated (the noise pools the four families): predictive 68 % coverage ranges over families and K from 0.27 to 0.93 (c09 varus, holds only and row A), 95 % from 0.77 to 1.00.
- Before against after: the posterior sd alone shrinks with K (median flexion sd 1.09 deg at K = 0 down to 0.02 at K = 5 on c00) while the errors stay near 1 deg, so its coverage falls to 3 to 6 % at K = 5; with the noise the median sd stays at 1.0 to 1.2 deg (c00) and 0.7 deg (c09) from K = 1, the size of the errors.
- Known case (decision d): skel_017 has 7 tibia tattoos in two islands (step 2); accepted, in every strict dataset.

Step 5b, shared-error check (same commit and script):
- `.venv/bin/python -m calibrated_kabsch.experiments run configs/experiments/e0_strict_sta_off.json` (strict sta_off and strict c00; kabsch, holds only, row A, oracle_angle; K 0 to 5), 215 s, exit 0, log `outputs/logs/m13b_e0_strict_sta_off.log`, output `outputs/experiments/e0_strict_sta_off/06e300ad9f5d16caba4e8e4fb9c36f1635596cd8/`. Pooled over bodies, families and every test motion (so not the per-family exam and random numbers of step 4), deg, median / RMSE of |error|; synthetic, TRACKING-ONLY, the oracle row CALIB_ORACLE:

  | method | K | flexion, strict sta_off | flexion, strict c00 | varus, strict sta_off | varus, strict c00 |
  |---|---|---|---|---|---|
  | Kabsch | 0 | 2.00 / 4.40 | 2.07 / 5.55 | 1.38 / 4.34 | 2.42 / 5.95 |
  | holds only | 1 | 0.12 / 0.31 | 0.48 / 1.29 | 0.19 / 0.62 | 0.71 / 1.73 |
  | row A | 0 | 0.21 / 0.43 | 1.57 / 3.62 | 0.25 / 0.84 | 1.55 / 3.90 |
  | row A | 1 | 0.12 / 0.26 | 0.44 / 1.25 | 0.16 / 0.61 | 0.69 / 1.72 |
  | angle floor | 0 | 0.12 / 0.22 | 0.36 / 1.15 | 0.25 / 0.55 | 0.63 / 1.63 |

- Reading (2 lines):
  1. Yes for Kabsch: with every skin artefact off, strict Kabsch already has 4.40 deg flexion and 4.34 deg varus RMSE (c00: 5.55 / 5.95; old layout c00 per family 1.47 to 3.55 flexion, step 4), so most of the strict Kabsch error is SKEL skinning at the strict sites (linear blend skinning moves the small patches with the knee), not skin artefact.
  2. Yes for the K = 0 gain: that skinning error is nearly the same curve on every body, so row A at K = 0 removes it on sta_off (flexion RMSE 4.40 to 0.43, varus 4.34 to 0.84 deg) and that shared part is what it removes at consistency 0 on c00 (5.55 to 3.62, 5.95 to 3.90). The K = 0 prior gain at consistency 0 is a simulator effect (body-independent skinning), not evidence that a prior learns skin slide.

User decisions after step 5b (2026-12-19), recorded before step 6 (also MASTER_PLAN 9 and E10, STORY.md):
a. 5b result accepted: on the strict layout most simulated error comes from SKEL's skin deformation, not the skin-slide models (strict sta_off Kabsch 4.40 deg flexion RMSE against 5.55 with all artefacts, step 5b table). The K = 0 prior gain is the prior learning this shared skinning pattern. STORY.md's K = 0 claim replaced by the user's wording; added: a SKEL skin vertex is a point on a fitted surface, not a material point of skin like a tattoo.
b. E10 in January: SKEL skin is confounded by skinning, so the main E10 dataset becomes `bone_fixed` skin plus the slide families (control 1 style with the families on).
c. Coverage accepted for the demo: the 95 % band in target; the 68 % band too wide on c00 from heavy tails; not calibrated per family. Reusing the outer tau in the inner fits (step 5) is approved.

Step 6, MAIN_DATASET, STORY.md, learning viewer (the M8c conclusions hold on strict, step 4):
- `paths.MAIN_DATASET` = `output/calibrated_kabsch/datasets/skel_pop32_strict_c00` (the strict analogue of `skel_pop32`, which is c00); `tests/learning/test_preview.py` and `calibrated_kabsch/README.md` follow.
- `sim/body_view.py`: a dataset with a placement re-chooses the strict layout from every motion, as `generate.body_shards` does (`strict_view`), checks the placed tattoos against the saved `layout/<body_id>.npz`, and takes the tattoo centres by barycentric interpolation (`BodyLayout.points`). Before, the strict datasets failed the mesh check (`skel_029 exam: re-made tattoo centres differ from the shard by 0.369 m`). The old path is unchanged (`points` = vertex indexing without triangles). Test `tests/sim/test_body_view.py::test_strict_layout_mesh_matches_the_shard` (stand-in body, the wide test placement).
- Learning viewer: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m knee_viz learning --out outputs/viz/learning_strict_c00.html` (default dataset, so strict c00; every body predicted by the fold model of its own fold), 165 s, exit 0, log `outputs/logs/m13b_step6_learning.log`. Median body skel_029, worst skel_001 (both nonlinear_flexion; ranked at K = 2, median |flexion error| holds only 0.43 / row A 0.39 deg and 0.52 / 0.60 deg). Mesh check 0.0 m on both; 433 leg skin vertices. Page 4.0 MB.
- STORY.md: findings 1 and 3 now from strict c00 (step 4 table, exam and random, per family: Kabsch 4.77 to 5.99 deg flexion RMSE, holds only K = 1 0.67 to 1.14 deg, hysteresis 4.83 to 2.17 deg; angle floor 0.57 to 2.11 deg, holds only above it by +0.06 to +0.54 at K = 1, +0.05 to +0.14 at K = 2); finding 2 the user's wording (decision a); caveats: SKEL skin is not skin, coverage (95 % band 0.931 to 0.966, 68 % band 0.800 to 0.851 on c00 from K = 1, step 5); E10 main dataset line (decision b).
- `make check-fast` exit 0, 62.3 s wall (calibrated_kabsch 1391 passed in 44.0 s, marker_tracking 154, viz 131; under the 90 s rule), log `outputs/logs/m13b_step6_check_fast.log`.
- `make check` exit 0, 153.7 s wall (calibrated_kabsch 1418 passed in 127.8 s, marker_tracking 154, viz 134), log `outputs/logs/m13b_step6_check.log`. `make regression` exit 0 (4 passed), log `outputs/logs/m13b_step6_regression.log`. Goldens unchanged (in `make check`).
- M13b DONE. Tag `m13b-done`.

### M13 Metrics and policy (2026-12-19)

Plan:
1. `evaluation/`: `policy.py` (council per-DOF policy: which DOF gets absolute and which change errors), `uncertainty.py` (coverage of the 68 and 95 % bands), `change.py` (change errors e_j - e_i over frame pairs of one trial whose first-pass flexions differ by at most 2 deg), `angle_bands.py` (the seven knee-angle bands); unit tests on hand-made inputs. `core/correction/calibration.dof_sd`: the M11 delta-method sd batched over frames (equals `posterior_sd`, test).
2. Method rows gain `ie_deg`, `true_flexion_deg` and, for row A and row B, `sd_flexion_deg`, `sd_varus_deg` (posterior sd at the first-pass pose). `table.csv` pools flexion and varus as before, so E0 stays equal to M8c.
3. `learning/angle_oracle.py` and method `oracle_angle` (CALIB_ORACLE): per body, a ridge spline over first-pass flexion fitted to Kabsch's own flexion, varus and IE errors on its test motions, subtracted in-sample.
4. Runner: `summary.csv` (per method and K: errors per knee-angle band by true flexion, matched-flexion change errors for varus and IE, coverage where an sd exists) and the same in `table.md`.
5. `configs/experiments/e0_m13.json` (skel_pop32_c00 and c09) run in the background; five-line reading here.

What changed (`ff01b92`):
- `evaluation/policy.py`, `uncertainty.py`, `change.py` (2 deg match on the first-pass flexion, pairs within one body and motion), `angle_bands.py`; `core/correction/calibration.dof_sd` (batched; `posterior_sd` untouched, so estimator outputs keep their bits).
- `learning/angle_oracle.py`, method `oracle_angle` (CALIB_ORACLE, in-sample, a reference, never a result).
- `experiments/methods/base.py`: rows gain `ie_deg`, `true_flexion_deg`, `sd_flexion_deg`, `sd_varus_deg` (sd for row A and row B only). `experiments/summary.py`; runner writes `summary.csv` and appends the M13 sections to `table.md`. `table.csv` unchanged.
- Tests: hand-made metric tests (`tests/evaluation/test_m13_metrics.py`, `tests/experiments/test_summary.py`), `dof_sd` equals `posterior_sd` per frame, angle oracle satisfies the ridge normal equations, registry rows keep the M8c bits, runner's band "all" equals table.csv's RMSE. `make check-fast` exit 0 (1327 passed, 39.7 s; marker_tracking 154; viz 125).

Run: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch.experiments run configs/experiments/e0_m13.json` at `ff01b92` (clean), 316 s wall, exit 0, log `outputs/logs/m13_e0_m13.log`, output `outputs/experiments/e0_m13/090b4e42988a746012985f63d577afc842f94b89/`. Numbers below read from its `summary.csv` with pandas (`outputs/logs/m13_reading.log`); ranges are over the four skin families. Synthetic, ASSUMED amplitudes, TRACKING-ONLY; the oracle rows are CALIB_ORACLE.

Reading (5 lines):
1. Coverage: the row A bands are far too narrow. At K = 0 the 68 / 95 % bands cover 0.34 to 0.67 / 0.62 to 0.79 (flexion) and 0.36 to 0.44 / 0.60 to 0.66 (varus) at c00; from K = 1 on the median sd drops to 0.01 to 0.39 deg against errors of 0.6 to 2.5 deg, and coverage falls to 0.01 to 0.56 (68 %) and 0.02 to 0.74 (95 %), both datasets. The sd holds only the between-body curve uncertainty, no frame-level noise or hysteresis: not honest as a per-frame band (MASTER_PLAN risk "inflate noise by a held-out factor").
2. Change errors at matched flexion are the same for every method and K: varus median 0.25 to 0.33, p95 0.91 to 2.09 deg; IE median 0.51 to 0.61, p95 1.70 to 2.21 deg (both datasets). Any correction that is a function of flexion cancels in a matched pair, so what is left is what flexion does not explain (hysteresis, hip, noise); no method helps there.
3. By knee-angle band (true flexion; RMSE, the largest over the four families): Kabsch's error grows with flexion (c00 flexion RMSE 1.66 at -5..15 up to 6.75 deg at 90..105; varus up to 13.07 deg). With one hold the deep bands drop to 0.89 deg (flexion, 90..105) and 1.80 deg (varus), and the largest errors move to 30..75 deg (flexion 2.9 to 3.7, varus 3.5 to 4.1 deg at c00), where the angle-space floor is also high (3.0 to 3.5, 3.4 to 4.0). That is the error a flexion curve cannot reach. These bands hold the fewest frames (1350, 1082, 960 of 17984 per method and dataset).
4. Holds only against the angle-space floor (pooled RMSE, K = 5 minus oracle_angle): flexion +0.04 to +0.06 deg at c00 and -0.01 to +0.14 deg at c09; varus +0.10 to +0.34 deg at c00 and +0.20 to +0.35 deg at c09. Holds only nearly reaches the flexion floor from K = 1 or 2, and sits a few tenths of a degree above it in varus.
5. The angle floor and the pose floor (oracle_floor) agree within 0.06 deg; neither is a strict lower bound for holds only (c09 hysteresis flexion: holds only 1.36, oracle_angle 1.37), since holds only corrects the bone poses, not the angles. Row A adds nothing over holds only from K = 1 on (as in M8c).

Open issues: coverage needs a noise term before E4 (January); the change match uses the first-pass flexion, a true-flexion match not tried; two tests still `from conftest import ROW_A_KS` (M12 note).

### Skinning check on skel_pop32_e10_shared_slide (2026-12-19, report only)

User (2026-12-19): where does the 56.5 mm cluster shape change of E10 control 2 come from? No data or code change; the band stays as it is (user decides).

- Command: `.venv/bin/python outputs/logs/skinning_check.py output/calibrated_kabsch/datasets/skel_pop32_e10_shared_slide outputs/logs/skinning_check_shared_slide_pairs.csv` at `d085caf` (script and full per-pair CSV, 7168 rows = 32 bodies x 4 motions x 2 segments x 28 pairs, under `outputs/logs/`, not committed; printout `outputs/logs/skinning_check_shared_slide.log`).
- Measure: per shard and pair within a segment, the largest |d(frame) - d(frame 0)| of the true tattoo distance; frame 0 is pose 0 (knee 0, hip 0 in every shard). Max minus min over the frames gives the same maxima. Height: pose-0 height above the knee along the femur anatomical Z (origin at the knee centre), as `band_masks` measures it. "Within X mm": both tattoos of the pair at |height| <= X.
- Reproduces the step 5 numbers: FEMUR 56.5 mm, TIBIA 36.0 mm.

Worst pairs (the ten largest per segment all sit at the same frame):

| segment | kept | pairs | largest change (mm) | body, pair | heights at pose 0 (mm) | motion, frame | hip flexion, knee flexion (deg) |
|---|---|---|---|---|---|---|---|
| FEMUR | all (100 to 319 mm) | 3584 | 56.5 | skel_014, 0-5 | +300.3, +142.2 | calibration_holds, 125 | 55, 110 |
| FEMUR | both within 200 mm | 412 | 22.1 | skel_027, 1-3 | +106.1, +196.6 | calibration_holds, 127 | 55, 110 |
| FEMUR | both within 150 mm | 104 | 10.7 | skel_010, 1-7 | +103.2, +141.5 | calibration_holds, 125 | 55, 110 |
| TIBIA | all (50 to 320 mm) | 3584 | 36.0 | skel_026, 9-13 | -316.9, -53.3 | calibration_holds, 125 | 55, 110 |
| TIBIA | both within 200 mm | 1076 | 30.7 | skel_026, 10-13 | -191.2, -53.3 | calibration_holds, 125 | 55, 110 |
| TIBIA | both within 150 mm | 424 | 20.9 | skel_010, 12-13 | -55.9, -120.1 | exam, 48 | 45, 90 |

Largest change by the farther tattoo's distance from the knee (mm; median over pair-shards in brackets): FEMUR 100-150 10.7 (5.3), 150-200 22.1 (6.3), 200-250 29.2 (6.2), 250-320 56.5 (7.2); TIBIA 50-150 20.9 (6.2), 150-200 30.7 (7.2), 200-250 31.5 (4.5), 250-320 36.0 (4.1). By motion (largest, FEMUR / TIBIA): calibration_holds 56.5 / 36.0, exam 45.4 / 32.9 (knee 90, hip 45), random 33.4 / 32.1, screw_home 19.6 / 31.2. Per body and pair, the worst change over the motions: FEMUR median 9.7, p90 24.8, p99 52.6; TIBIA median 6.1, p90 20.4, p99 33.5.

Reading: the femur extremes come from the top of the thigh band (tattoo 0, about 300 mm above the knee) at the deepest hold, hip 55 and knee 110 deg, where SKEL's skin near the hip and the knee crease both deform. Keeping only femur tattoos within 150 mm drops the largest change to 10.7 mm (200 mm: 22.1). The tibia changes less with distance: the worst within 150 mm is still 20.9 mm, from the tattoo just below the knee (about 50 mm) at knee 90 deg. Typical pairs change 6 to 10 mm. Band unchanged; the user decides.

### M12 Methods, experiments, runner (2026-12-19)

Steps as rewritten by the user (2026-12-19, MILESTONES M12): registry, experiment config, runner, M8c port as `e0_consistency`, E7 configs and the E10 rigid-slide dataset config written and dry-run checked (not run), tag `m12-done`.

Plan:
1. `ck/experiments/methods/`: one file per method (`kabsch`, `holds_only`, `row_A`, `row_B`, `oracle_floor`), one dict, each a thin wrapper of the M8c code (`preview_body`, `consistency.row_a_prior`, the row B residual fit, `consistency.oracle_rows`); `features.py` with `knee_angle` built, `deformation` and `deformation_motion` named and refused ("E10, not built").
2. `config.py`: `ExperimentConfig` (name, datasets, train and test datasets for the cross splits, split, n_folds, K list, methods, feature set, seed), read from JSON, config_hash = sha1 of the sorted-key JSON (the dataset convention). Validation refuses row_B under `leave_family_out` and `cross_body_model` (no same-family train bodies). `splits.py`: `body_kfold` (`consistency.fold_split`, bit for bit), `leave_family_out` (each skin family in turn), `cross_body_model` (all bodies of one dataset to all bodies of the other), `amplitude_shift` (folds of the train dataset; each test body read from the shifted dataset, same body ids required, so only the amplitude changes).
3. `runner.py` and `__main__.py`: `run` and `dry-run` (config checks, datasets resolved or named as missing, folds listed, nothing fitted). Output `outputs/experiments/<name>/<config_hash>/`: `table.csv` (`consistency.table_rows`), `table.md` (median, p95, RMSE for flexion and varus; flags: OUT_OF_FLEX_BAND count, CALIB_ORACLE on the oracle row, policy flexion REPORT, varus QUALIFY), `run.json`. Bodies that cannot reach an asked K are listed (phase 3 review, findings 1 and 2).
4. `configs/experiments/e0_consistency.json`; a slow test that the table equals the M8c `skel_pop32_c00` rows of `consistency_dof/table.csv` exactly (skips without the dataset); fast tests on a tiny stand-in dataset. Row A-spline is not in the registry (user's method list), so its M8c rows are not compared.
5. E7 configs (leave one family out on c09 and c05; stand-in to SKEL and back at c09; amplitude shift x1.5 with a new `configs/artefacts_amp15/` folder, the STA families x1.5, depth noise and dropout unchanged) and the E10 dataset config, each through `dry-run` in a fast test.
6. `test_architecture.py` extended for `experiments/`; `make check`, `make regression`; tag `m12-done`.

Finding before any code (E10 control, needs a user decision): "fade band off" does not make a rigid-slide dataset. Tattoos sit only on thigh skin more than 100 mm above the knee and shank skin more than 50 mm below it (`sim/tattoo_layout.py` `band_masks`, `BAND_ABOVE_MM, BAND_BELOW_MM = 100, 50`), and the knee-band fade is exactly 1 from those same distances on (`sim/sta_field.py` `knee_band_fade`, `sim/artefacts/base.py` `KNEE_BAND = STAConfig()`, 100 and 50 mm). Turning the fade off would leave every tattoo track byte-identical. The non-rigid parts the tattoos do see: the `nonuniform` field, the `press` dent, any spread of the SKEL skin weights across the tattoo sites (not measured), and SKEL's own skinning with flexion and hip angle (in `skin_verts_no_sta`, not an artefact family). Proposal for the control: the four slide families with depth noise and dropout, no `nonuniform` and no `press`, and a slide weight of exactly 1 on every tattoo site of its segment (a new slide-family switch, left out of the records when off, so today's bytes stay). Caveat to record either way: SKEL skinning still deforms the skin with the joint angles, so deformation can carry hip information even in this control.

Stopped after the plan (context near half, user rule). Next: the user's decision on the E10 control, then plan step 1.

User decision on the E10 control (2026-12-19), recorded here and in MASTER_PLAN 9 E10:
- Control 1, strict: new skin source `bone_fixed`. Each tattoo's pose-0 position in its bone frame moves with the true bone, then gets the segment's slide, identical for every tattoo on the segment. No SKEL skinning, no `nonuniform`, no `press`. Depth noise and dropout on. Deformation inputs must give zero gain here; a gain means a leak: stop and fix first.
- Control 2 (the proposal above): SKEL skin, the four slide families, depth noise and dropout, no `nonuniform` and no `press`, plus a new slide-family switch giving every tattoo site on a segment exactly the same slide. Off by default and absent from the records when off, so existing data stays byte-identical (test). Label: a gain here reflects joint information from SKEL skinning, not slide.
- `STORY.md`: one line that the oracle floor is fitted in pose space, so it can sit above holds only in angle error; M13's angle-space floor replaces it.
- Step 5 now: E7 configs written and dry-run checked (not run); the two E10 control dataset configs written, with the `bone_fixed` source and the shared-slide switch implemented and tested, and both datasets generated at 32 bodies (sizes and times reported).
- Context rule: commit after each step; past half context, finish the step, commit, push, stop.

Step 1, method registry (done, `c4e3957`):
- `experiments/methods/`: `base.py` (`Fold`, `EvalBody`, `Method`, `model_rows`: the per-method calls of `preview_body`), one file per method (`kabsch`, `holds_only`, `row_a`, `row_b`, `oracle_floor`), `METHODS` in `methods/__init__.py`. Row A: `consistency.row_a_prior`; row B: the M8c per-family calls of `dataset_errors`; oracle: `consistency.oracle_rows`. A body short of a K leaves that K out (listed by the runner).
- `experiments/features.py`: `knee_angle` built; `deformation`, `deformation_motion` named and refused ("not built").
- `test_architecture.py`: layer `experiments` (core, data, evaluation, experiments, learning, paths); `experiments/__main__.py` may print.
- Test (slow, tiny stand-in dataset, 6 bodies): every registry method's rows equal `preview_body` / `oracle_rows` bit for bit.

Step 2, config and splits (done, `68d7361`): `experiments/config.py` (`ExperimentConfig`, `from_dict`, `load`: unknown keys, split type, n_folds >= 2, sorted unique K, known methods, row_B under leave_family_out, unbuilt feature sets all refused; name = file stem; `config_hash` = `json_hash` of the config with defaults filled in). `experiments/splits.py`: `body_kfold` (`consistency.fold_split`), `leave_family_out`, `cross_body_model`, `amplitude_shift` (same body ids and skin families required). The outer seed is the config's; the inner tuning splits keep the M8c seed 0.

Step 3, runner (done, `775f6a9`): `python -m calibrated_kabsch.experiments run|dry-run <config>`; `outputs/experiments/<name>/<config_hash>/` with `errors.csv`, `table.csv` (`consistency.table_rows` per train dataset, plus `n_bodies`, `feature_set`, `config_hash`), `table.md` (median / p95 / RMSE flexion and varus, OUT_OF_FLEX_BAND count, CALIB_ORACLE, policy flexion REPORT and varus QUALIFY, bodies short of a K), `run.json` (config, hash, labels, datasets, folds with every fit and tuning record, bodies short of a K, git, wall time). Tests (slow, tiny dataset): the runner's table equals `consistency.dataset_errors` -> `table_rows` for the five methods exactly; leave_family_out, cross_body_model and amplitude_shift run; a K beyond the holds lists every body. Note: read the CSVs with `float_precision='round_trip'`; pandas' default parser can be one bit off.

Step 4, E0 = M8c ported (done, `c8c60af`, `c160e81`):
- `configs/experiments/e0_consistency.json`: skel_pop32_c00, c05, c09; body_kfold, 4 folds, seed 0; K 0 to 5; the five methods; knee_angle.
- Command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch.experiments run configs/experiments/e0_consistency.json` at `c8c60af` (clean), 1527 s wall (the fast suite and other tests ran beside it part of the time), log `outputs/logs/m12_e0_consistency.log`, output `outputs/experiments/e0_consistency/f1c012c8848ac59d52c681424d788c2a868f24d3/`. No body short of a K.
- Result: `tests/experiments/test_e0_consistency.py` passes: for each of the three datasets the 160 rows (4 families x 2 DOFs x (kabsch + 6 holds_only + 6 row_A + 6 row_B + oracle)) equal the M8c rows of `output/calibrated_kabsch/consistency_dof/table.csv` in every statistic, `check_exact`. The test reads the saved outputs and skips without them.

Step 5, E7 and E10 configs (done, `d50aabb`):
- E10 control 2 switch: `shared_slide` on the four slide families (`base.slide_weights`: weight 1 for its own segment and 0 for the other at every tattoo site, `SkinMotion.sites` from the layout; other vertices keep their skin weights). Dataset key `shared_slide: true` sets it in every slide family; labels say it. Off: out of `params_record`, so records and hashes stay.
- E10 control 1 source: `sim/skin_source.py`, `skin_source: bone_fixed` (dataset key; out of `to_dict` at `skel`). Each vertex keeps its rest position (holds frame 0) in its bone's anatomical frame: tattoo sites by their layout segment, the rest by the larger SKEL skin weight. The control config sets `shared_slide` too.
- Byte identity: smoke generated from a worktree at `c160e81` (before the change) and from the working tree, both with `git_commit='x'`: 0 of 26 files differ (`dataset.json`, `manifest.csv`, 24 shards; `cmp`). The saved `output/.../smoke` itself differs from both: it was made at `e9de0a4` with a dirty tree (M7), so it is no baseline.
- Tests: shared slide off is out of the records and the sites change nothing (bit for bit); on, every site of a segment moves by one rigid motion in the bone frame (Kabsch residual < 1e-9, off > 1e-6, so the test can fail) for all four families; on without sites refused. bone_fixed: sites constant in their bone frame (< 1e-12; the skinned stand-in moves > 1e-4 there); with a shared slide each cluster's pair distances constant (< 1e-12); generated (slow) tiny dataset: true clusters rigid in every shard (< 1e-9). Config keys, labels and refusals; no committed config records either key.
- E7 configs (dry-run ok, not run): `e7_leave_family_out_c09`, `e7_leave_family_out_c05` (kabsch, holds_only, row_A, oracle; row B undefined), `e7_standin_to_skel_c09`, `e7_skel_to_standin_c09` (cross_body_model, 64 and 32 bodies), `e7_amplitude_shift_x15` (folds of skel_pop32_c00, test bodies from `skel_pop32_amp15`: `configs/artefacts_amp15/`, every skin amplitude x1.5, depth noise and dropout unchanged; dataset not generated: the dry run names its generate command). Test: every committed experiment config passes the dry run.
- E10 dataset configs: `skel_pop32_e10_bone_fixed` (control 1) and `skel_pop32_e10_shared_slide` (control 2): 32 SKEL bodies, the four slide families each with depth_noise_d456 and dropout, no nonuniform, no press, consistency 0, six holds, exam, screw_home, random. Control 2's label: "A gain here reflects joint information from SKEL skinning, not slide".
- `make check-fast` exit 0 (calibrated_kabsch 1293 passed, 40.5 s; marker_tracking 154; viz 125); `make regression` 4 passed.
- E10 datasets generated at `d50aabb` (clean), one after the other, default 2 workers:

  | dataset | command | shards (bodies) | MB (CLI) | on disk (`du -sk`) | wall time |
  |---|---|---|---|---|---|
  | skel_pop32_e10_bone_fixed | `.venv/bin/python -m calibrated_kabsch generate --config configs/datasets/skel_pop32_e10_bone_fixed.json` | 128 (32) | 11.3 | 11356 kB | 182.0 s |
  | skel_pop32_e10_shared_slide | `... generate --config configs/datasets/skel_pop32_e10_shared_slide.json` | 128 (32) | 11.7 | 11664 kB | 175.7 s |

  Logs `outputs/logs/m12_generate_<name>.log`. Synthetic, ASSUMED amplitudes, TRACKING-ONLY when used.
- Check on the generated data (scratch script over every shard's true tattoo points, largest change of a pair distance within a segment over the frames, mm): bone_fixed FEMUR 5e-13, TIBIA 1.0e-12 (rigid, as designed); shared_slide FEMUR 56.5, TIBIA 36.0; skel_pop32_c00 (for scale) FEMUR 61.6, TIBIA 48.3.
- Finding for E10 (not investigated): in control 2 the true clusters still change shape by up to 56.5 mm (femur) from SKEL skinning alone, close to the full c00 mix. So control 2 is far from rigid: most of the cluster deformation in the SKEL datasets comes from the skinning, not the artefact families. This supports the label of control 2 (a gain there is joint information from SKEL skinning) and makes control 1 the only rigid negative control. Worth a look in January (which frames: deep flexion or hip angles?).

Stopped after step 5 (context past half, user rule). Next: step 6, `make check` (goldens), tag `m12-done`, status board DONE. Then M13.

Step 6, close (done):
- First `make check` (log `outputs/logs/m12_make_check.log`, overwritten by the rerun): 1317 passed, 1 error. `tests/experiments/test_runner.py` fixture `tiny_twin` did `from conftest import TINY_EXP`, which in a full run resolves to `tests/sim/artefacts/conftest.py` (the first conftest module imported). Fix: a session fixture `tiny_exp_config` in `tests/conftest.py`. Two older tests (`learning/test_fit_model.py`, `data/test_holds.py`) still do `from conftest import ROW_A_KS`; they pass in the full run, left as they are (same latent risk, noted).
- Rerun `make check` exit 0, 123.6 s wall: ruff clean; calibrated_kabsch 1318 passed (100.2 s); marker_tracking 154 passed; viz 128 passed (goldens unchanged, no `golden-record`). `make regression` 4 passed. Both in `outputs/logs/m12_make_check.log`.
- Architecture: `experiments` layer was added to `test_architecture.py` in step 1.
- Tag `m12-done`. Next: the skinning check (report only), then M13.

### Phase 3 review (2026-12-19)

`/code-review` at medium on `git diff phase-2-done..m11-done` (user, 2026-12-19: must-fix only; `/simplify` moves to January week 1). Three findings, each marked important by the reviewer, each checked against the code and the M8c table:
1. `learning/preview.py` `preview_body` caps K for a body with fewer extra holds (`min(k, extra)`), so that body is missing from the higher-K pooled rows. Checked: no row is mislabelled (a capped K folds into a K the body really has), and `verdict_rows` counts the bodies per K (`n_bodies = len(mine)`), so the verdict table shows the smaller count. No recorded result is touched: in `output/calibrated_kabsch/consistency_dof/table.csv` every family, method and dataset has one `n_frames` for every K (pandas check), so no body was capped. Not must-fix. Carried into M12: the runner reports bodies that cannot reach an asked K.
2. `learning/predictions.py` `body_ranking` raises KeyError when a body has fewer extra holds than `--rank-k`. A loud crash, only with hold dropout, which no dataset has. Not must-fix; same M12 note.
3. `viz/knee_viz/plots/consistency.py` `draw`: two datasets with the same generator and consistency level (e.g. `skel_pop32_c00` and `skel_pop32_sta_off`) merge into one zigzag line, silently. Must-fix: `draw` now refuses such a table and names the datasets; test `test_refused_when_two_datasets_share_a_generator_and_level`. The figures drawn so far used c00, c05, c09 per generator, so none was affected.
- After the fix: `make check` exit 0, 99 s wall (ruff clean, 293 files formatted; calibrated_kabsch 1218 passed, 75.45 s; marker_tracking 154; viz 128 passed, goldens unchanged). `make regression` 4 passed.
- `/simplify`: moved to January week 1 (user, 2026-12-19).
- Tag `phase-3-done` on the commit that adds this entry.

### Plan update at the phase 3 close (2026-12-19)

User (2026-12-19): record only, no code. Three parts: (1) this plan update, (2) the phase 3 close (`/code-review` at medium on `phase-2-done..m11-done`, must-fix only, tag `phase-3-done`; `/simplify` moves to January week 1), (3) M12 rebuilt for E7 and E10.

Recorded:
- Project goal for the grade: "what does the skin tell us about the bone, and what beats it?", with the four findings so far (MASTER_PLAN section 9, `docs/plan/STORY.md`).
- E10 (skin deformation: inputs, four arms, negative, shuffle and positive controls, measures, generator caveat) and E11 (real-leg pilot, 1 to 3 volunteers, D456, pointer touches at six angles) in MASTER_PLAN section 9.
- M13 additions: error per knee-angle band (seven bands, -5 to 105 deg) and the angle-space oracle floor (CALIB_ORACLE), in MASTER_PLAN 9 and MILESTONES M13.
- January in four weeks (replaces the old week table) and the cut list with one reason each (M18 bone-fixed targets, M21, hip proxy only if week 1 ends early, multi-patch estimator, skin-shape fitting, OSSO), in MASTER_PLAN 9 and MILESTONES January.
- M12 steps and acceptance rewritten (MILESTONES M12).
- `docs/plan/STORY.md`: one page. Its numbers come from `output/calibrated_kabsch/consistency_dof/table.csv` (M8c command in `M8C_RESULT.md`), read with pandas: flexion RMSE at c00, Kabsch 2.45 to 3.46 deg, holds only K = 1 0.73 to 1.10 deg (hysteresis 2.98 to 2.06), oracle floor 0.62 to 1.98 deg.

### M11 Holds and estimator integration (2026-12-19)

User decisions (2026-12-19, at the M11 start):
- a. CI: the 60 s goal is retired. New rule: the fast tests run under 90 s in CI, checked at milestone close only. No more CI work before the demo. (`CLAUDE.md` and MASTER_PLAN 6 updated to say the same.)
- b. Model label: it states the dataset's own consistency value from its config, e.g. "population consistency 0 (skel_pop32)". The learning viewer reads the same field.
- c. Flags computed in M11: `OUT_OF_FLEX_BAND`, `CALIB_ORACLE`, `SUBSET_CHANGE` (the visible tattoo set differs from the calibration set: yes or no, no share threshold) and `HIGH_RESIDUAL` (Kabsch fit residual above the 99th percentile of the training bodies' residuals, stored in the model at fit time, labelled ASSUMED rule; format_version bumped). Not computed in M11: `OUT_OF_HIP_BAND`, `DEFORM_OOD`, `STAGE_DRIFT`. If `HIGH_RESIDUAL` takes more than one small step, it is recorded as not computed too.

Plan:
1. Label from the dataset's consistency value (`population_consistency` in the fit config, `predictions.json` and the viewer payload); the `HIGH_RESIDUAL` threshold (99th percentile of the training bodies' per-segment Kabsch rms) in the model, format_version 2. Refit `skel_pop32`, report the threshold.
2. `core/correction/holds.py` (`Hold`), `data/holds.py` (`HoldSource`, `SimulatorHoldSource`), `core/correction/calibration.py` (`CorrectionCalibration`: line through the holds plus the residual under the prior; per frame corrected poses, angles, flexion and varus posterior sd, per-DOF policy columns, flags).
3. CLI `python -m calibrated_kabsch estimate --trial --model --holds --out`.
4. Tests: row A predictions to 1e-12, tau = 0 gives holds only, defaults unchanged (`make regression`, goldens).
5. Reviewer subagent, fixes, `make check`, `make regression`. 6. Tag `m11-done`, push.

Step 1, label and HIGH_RESIDUAL gate (done):
- Label (b): `consistency.consistency_text` and `run_label` state each dataset's own value, e.g. "ASSUMED population consistency 0 (skel_pop32)"; the value is `manifest_consistency` (the dataset's family params, checked against `configs/datasets/<name>.json`, as M8c did). `dataset_record(manifest)` feeds `fit_model`, `predictions` and the consistency run. `predictions.json` gets `population_consistency`; the learning viewer payload reads it (`None` for older files) and the page lede shows it. The fit config records `population_consistency` and `high_residual_percentile`.
- Gate (c): `Targets.rms_mm` (per segment and frame, the Kabsch fit rms in mm, NaN where the fit failed); `fit_model.residual_gate`: per segment the 99th percentile over every finite frame of the train bodies, every motion. `FittedCorrection.residual_gate_mm`; `model.json` `high_residual` (rule text "ASSUMED rule: ...", percentile, rms_mm). `store.FORMAT_VERSION` 2; format 1 files are refused with "Refit".
- Tests: store round trip of the gate, format 1 refused; fold model label and gate equal to `np.percentile` of the train bodies' rms (slow); `residual_gate` on hand-made values; run label with three consistency values; viewer payload and page.
- Command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch.learning fit --dataset skel_pop32 --out outputs/models/skel_pop32` (step 1 changes staged, not yet committed), 23.5 s wall, log `outputs/logs/m11_fit_skel_pop32.log`. format_version 2, config_hash `116b6db89e378d0611bd0d37595249904a732470`, population consistency 0. HIGH_RESIDUAL gate: FEMUR 22.79 mm, TIBIA 12.38 mm (99th percentile of 32 bodies, every motion). Label: "synthetic: SKEL bodies (skel_pop32); ASSUMED artefact amplitudes and ASSUMED population consistency 0 (skel_pop32), not measured; ...". Synthetic, ASSUMED amplitudes, TRACKING-ONLY.
- `make check-fast`: ruff clean; calibrated_kabsch 1180 passed, 15 deselected (36.06 s); marker_tracking 154; viz 124 passed, 3 deselected. Slow: `test_fit_model.py` 4 passed, `viz/tests/viewers/test_learning.py` 3 passed.

Step 2, holds and CorrectionCalibration (done):
- `core/correction/holds.py`: `Hold` (index, frames, nominal flexion, markers per frame, measured bone pose per segment and frame, source, `oracle`, noise sd (6,) or None); `order_holds` (reference hold first, then per angle of the model's order the hold within 2.5 deg by nominal flexion, as `preview.hold_order`).
- `data/holds.py`: `HoldSource` protocol (side, segment_map, `calibration()`, `holds()`); `SimulatorHoldSource` (holds shard: calib_poses, true bone poses, nominal = mean true flexion; oracle). `reference_calibration` and `point_set` moved here from `learning/targets.py` unchanged (targets imports them), so data does not import learning.
- `core/correction/calibration.py`: `hold_twists` (per hold: `estimate_frame` with the base calibration on each frame, fitted frames only, mean `se3_log(inv(K) @ bone)` and mean first-pass flexion); `calibrate_correction(base, fitted, holds, segment_map, k=None)` (line through the reference hold and K extra holds plus the residual posterior, `ResidualPrior.posterior`, which now takes an optional `meas_cov`; noise sd None or 0 passes none); `CorrectionCalibration(Calibration)`: `depends_on_pose`; `reference(seg, knee_pose)` = `B0 @ se3_exp(c(first-pass flexion))`; `describe_frame`: `sd_flexion_deg`, `sd_varus_deg` (delta method, central differences on the 12 twist components, residual posterior covariance; holds only 0), `policy_flexion` REPORT, `policy_varus` QUALIFY, `policy_ie` CHANGE_ONLY, `policy_ml/ap/pd` WITHHOLD, `flags` (`;`-joined: OUT_OF_FLEX_BAND, SUBSET_CHANGE = a calibration tattoo not seen in this frame (n_used < len(P0)), HIGH_RESIDUAL = a segment's rms above the model gate, CALIB_ORACLE); `to_dict` adds the correction record, flags computed and not computed (OUT_OF_HIP_BAND, DEFORM_OOD, STAGE_DRIFT).
- Estimator: `Calibration.describe` (empty) and `describe_frame(result)` (default: `describe` of the first-pass pose) in `core/calibration/base.py`; `second_pass` calls `describe_frame`; `results_table` takes the calibration_info keys from the results in first-seen order (multi-pose gives its same three columns). Defaults unchanged: `make regression` 4 passed.
- Tests: `tests/data/test_holds.py` (slow): on `row_a_tiny` fold 1, `estimate_frame` with `calibrate_correction` gives the `prior_A_<k>` bone poses of `learning/predictions.py` within 1e-12 on every OK frame, K = 0 to 3, every test body, with the same holds in the same order and the same OK frames; the table has the new columns. `tests/core/correction/test_calibration.py` (fast, hand-made knee): hold order; tau = 0 in every DOF is holds only (no residual, the line, sd 0, the measured bone pose at each hold); columns, policy, SUBSET_CHANGE, failed frame; OUT_OF_FLEX_BAND and HIGH_RESIDUAL; delta-method sd within 10 % of 4000 posterior draws; refusals.
- `make check-fast`: ruff clean; calibrated_kabsch 1196 passed, 16 deselected (35.45 s); marker_tracking 154; viz 124 passed, 3 deselected. `make regression`: 4 passed.

Stopped after step 2 (`1280091`): the context passed half. Next: step 3, CLI `python -m calibrated_kabsch estimate --trial --model --holds --out` (writes the results table with the new columns, corrected bone poses, and a JSON with labels, model config_hash, K, holds used, flags computed and not computed). Then step 4: the tests asked for are mostly in (row A to 1e-12, tau = 0, regression); still to do: goldens unchanged (`make check` runs them) and a CLI test. Then steps 5 and 6.

User (2026-12-19): steps 1 and 2 approved. Then: the estimate CLI with `--k` (default 2) and a one-line summary; a CLI test and `make check`; a report on the HIGH_RESIDUAL residual for `skel_pop32` (no code change; the threshold rule is decided in M13); the reviewer on every estimator change since the M10 close (`6dc32ee`); tag `m11-done`.

Step 3, estimate CLI (done):
- `correction_run.py` (new top-level module, in `test_architecture.py`: imports core, data, paths): `run_estimate(trial, model, holds, out, k=2)` reads a shard (.npz) or a saved trial folder, the holds shard (the same body: refused otherwise, also on another side or tattoo map) and the model (`store.load`), builds the `CorrectionCalibration` from `SimulatorHoldSource`, runs `estimate_frame` on every frame and writes `estimates.csv` (the results table with the M11 columns), `bones.npz` (frames, corrected `B_FEMUR`, `B_TIBIA`, `T_FT_first_pass`; NaN on failed frames), `errors.csv` (with truth: estimate minus truth per DOF), `calibration.json` (`CorrectionCalibration.to_dict`) and `estimate.json` (inputs, model config_hash and label, K, holds used, labels with CALIB_ORACLE, flags computed and not computed, summary). `summary_line`: median |flexion| and |varus| error over the OK frames (with truth) and the share of OK frames with each flag.
- CLI `python -m calibrated_kabsch estimate --trial --model --holds --out [--k 2]` prints `Wrote <out>` and the summary line.
- Example: `.venv/bin/python -m calibrated_kabsch estimate --trial <skel_pop32>/shards/skel_000__exam__linear_rigid+...__seed1588421053.npz --model outputs/models/skel_pop32 --holds <skel_pop32>/shards/skel_000__calibration_holds__...__seed2306808698.npz --out outputs/estimate/skel_000_exam` (0.9 s): "K = 2; median |error| flexion 0.18 deg, varus 0.23 deg; flags (share of 160 OK frames of 160): OUT_OF_FLEX_BAND 0.0 %, SUBSET_CHANGE 25.6 %, HIGH_RESIDUAL 0.0 %, CALIB_ORACLE 100.0 %". In-sample: the deploy model was fitted on every body, skel_000 included. A smoke check, not a result. Synthetic, ASSUMED amplitudes, TRACKING-ONLY, CALIB_ORACLE.

Step 4, tests (done):
- `tests/test_correction_run.py`: (slow) on `row_a_tiny`, a fold-1 model (K = 0 to 3) and a test body of that fold: the CLI writes the five files, prints the two lines, `estimate.json` has K = 2 and three holds, the median in the summary equals the one of `errors.csv`, the bone poses are finite on OK frames; a holds shard of another body and `--k 9` are refused. (Fast) flag shares and the summary line without truth.
- `make check` (exit 0, 102 s wall): ruff clean; calibrated_kabsch 1217 passed (77.17 s); marker_tracking 154; viz 127 passed (goldens included: `viz/tests/viewers/test_golden.py` 5 passed, unchanged). `make regression`: 4 passed.

HIGH_RESIDUAL residual, report only (no code change; the threshold rule is decided in M13):
- Definition as built: per frame and segment, the rms over the cluster, not the largest single tattoo. `core/segment_fit.py` `fit_segment_with_info`: `rms_mm = sqrt(mean_i |M p_i - q_i|^2) * 1000` over the n_used tattoos (calibration tattoos seen in this frame) under the fitted motion M, before any robust rejection (the robust fit is off here). `Targets.rms_mm` stores it; the gate is the 99th percentile per segment over every fitted frame of the training bodies, every motion (holds shard, exam, screw_home, random). A frame is flagged when either segment is above its gate. The largest single-tattoo residual is not stored anywhere today.
- `skel_pop32`, Kabsch rms (mm) per skin family and segment, every body and motion (366 frames per body), oracle reference-hold calibration on tracked points, as the training targets. Command: a scratch script (`load_fold_data(skel_pop32)`, then per family and segment `np.percentile` of the finite `t.rms_mm[seg]` over the family's bodies and every motion's `Targets`), `OMP_NUM_THREADS=1 .venv/bin/python <scratch>/residual_report.py output/calibrated_kabsch/datasets/skel_pop32` at `f24612b`. The "all" row's p99 is the stored gate (22.79, 12.38 mm). Synthetic, ASSUMED amplitudes, TRACKING-ONLY.

| family | segment | bodies | frames | median | p90 | p99 |
|---|---|---|---|---|---|---|
| hip_driven | FEMUR | 8 | 2928 (0 failed) | 5.28 | 16.94 | 21.58 |
| hip_driven | TIBIA | 8 | 2928 (0 failed) | 3.07 | 9.77 | 13.63 |
| hysteresis | FEMUR | 8 | 2928 (0 failed) | 4.06 | 11.38 | 12.62 |
| hysteresis | TIBIA | 8 | 2928 (0 failed) | 2.51 | 7.40 | 10.20 |
| linear_rigid | FEMUR | 8 | 2928 (0 failed) | 5.64 | 18.75 | 24.41 |
| linear_rigid | TIBIA | 8 | 2928 (0 failed) | 3.01 | 8.89 | 12.43 |
| nonlinear_flexion | FEMUR | 8 | 2928 (0 failed) | 4.00 | 11.25 | 14.00 |
| nonlinear_flexion | TIBIA | 8 | 2928 (0 failed) | 2.55 | 7.70 | 8.85 |
| all | FEMUR | 32 | 11712 (0 failed) | 4.77 | 12.60 | 22.79 |
| all | TIBIA | 32 | 11712 (0 failed) | 2.80 | 8.25 | 12.38 |

- Reading: the femur rms is about twice the tibia rms in every family; linear_rigid and hip_driven have the heaviest tails (femur p99 24.4 and 21.6 mm). One pooled gate per segment therefore flags mostly linear_rigid and hip_driven frames: about 1 % of the pooled frames by construction, unevenly across the families. M13 decides the rule (pooled or per family, cluster rms or largest tattoo, which percentile).

Step 5, review (done): reviewer subagent on `git diff 6dc32ee..HEAD` (it ran the fast suite, 1200 passed, and `make regression`, 4 passed). No must-fix. Should-fix and what was done:
1. `results_table` takes the calibration_info keys from the results; the reviewer feared the multi-pose columns vanish when every frame fails. Checked: that block only runs when a frame reached the second pass, and every such frame carries the same keys, so the output is as before M11 in every case. Comment added; test `test_every_frame_failing_gives_the_plain_columns`.
2. `describe` and `describe_frame`: `base.py` now says `describe_frame` is the estimator's only hook.
3. and 4. The HIGH_RESIDUAL gate: documented (`fit_model.residual_gate`, `store.py`, `calibration.py`) that it pools per segment every frame whose fit of that segment worked, for the plain Kabsch fit (default `EstimatorConfig`); comparing it with another fitter's rms is not meaningful. The estimate command runs the default config.
5. `explicit_consistency` read twice in `dataset_errors`: kept (one small JSON file).
6. Test gaps: the gate round trip and the format 1 refusal are in `test_store.py`, SUBSET_CHANGE in `test_prior_plus_holds_and_its_columns`, the body mismatch in `test_correction_run.py` (already there); the all-frames-failing table added.
7. `measurement_covariance`: documented that noise_sd is the sd of the hold's twist as the source reports it (no division by the frame count). Unused by the simulator.
Nice-to-have 8 to 11: not changed (10 is not dead: `order_holds` orders the HoldTwists by `nominal_flexion_deg`; 11, the lede repeats the label's consistency, kept as the user asked the viewer to read the field).
- After the fixes: `make check` exit 0 (ruff clean; calibrated_kabsch 1218 passed, 76.29 s; marker_tracking 154; viz 127 passed, goldens unchanged); `make regression` 4 passed.

Close (M11, compressed path): acceptance as asked by the user on 2026-12-19: row A reproduced to 1e-12 through the estimator, tau = 0 holds only, defaults and goldens unchanged, CLI with test. The MILESTONES M11 preview command and the 64-sample DOF uncertainty are not built (the delta-method sd stands in for the latter; the preview PNGs exist since M8b as `knee_viz preview`). Open issues: HIGH_RESIDUAL rule to decide in M13 (table above); OUT_OF_HIP_BAND, DEFORM_OOD, STAGE_DRIFT not computed; the estimate command reads simulator holds only (no landmark hold source yet). CI time at close (rule a), run 50473196438 on `6c85137`, both jobs success: fast job 81 s; its fast test steps 56 s (calibrated_kabsch 36 s, marker_tracking 2 s, viz 18 s), under 90 s. Slow job 154 s (calibrated_kabsch slow tests 92 s, viz slow 28 s). Phase 3 ends with M11: the phase review (`/code-review`, `/simplify`, tag `phase-3-done`) of CLAUDE.md is left for the user to start (not in the user's M11 steps). Next: M12.

### M10 Save and load the fitted correction (2026-12-19)

User (2026-12-19): the M8c close is approved (corrected oracle and varus numbers kept, pytest-xdist stays). Small CI fix first: pip caching in both CI jobs, report the new job times. Then M10 and M11 (compressed path).

Plan:
1. CI: `cache: pip` in `actions/setup-python`, keyed on the requirements files, both `pyproject.toml` and `ci.yml`; job times of the first run with a warm cache.
2. `core/correction/store.py`: `FittedCorrection` (the residual prior per K with tau and noise scale per DOF and K, the basis, the band per K, the hold order, and a record: format_version, config_hash, training datasets, families, fold, labels SYNTHETIC, ASSUMED amplitudes, TRACKING-ONLY). `save` writes `model.npz` (arrays) and `model.json` (the rest), as the shards; `load` refuses an unknown format_version and a config_hash that is not the hash of the stored fit config (or not the one the caller expects), with a clear message. Core only: no data or learning import.
3. `learning/fit_model.py`: row A of M8c (`consistency.row_a_prior`) on one dataset, all bodies or the train bodies of one fold, into a `FittedCorrection`. CLI `python -m calibrated_kabsch.learning fit --dataset <name> --out outputs/models/<name> [--fold f]`.
4. Tests: save then load gives bit-identical predictions (prior and prior + holds on a test body); wrong format_version and config_hash refused; the CLI on a tiny dataset (slow), whose fold model equals the M8c row A prior.

Step 1, CI pip cache (done, `7c0cf20`): `actions/setup-python` with `cache: pip`, keyed on `requirements.txt`, `marker_tracking/requirements.txt`, both `pyproject.toml` and `ci.yml` (the pins are there). Times from the GitHub job records:
- Cold run 50467579029 (`7c0cf20`, the cache saved there, about 152 MB): fast job 100 s, slow job 100 s; pip install step 23 s and 22 s.
- Warm run 50468155942 (`b5e38ff`, "Cache hit occurred on the primary key" in both jobs): fast job 85 s (pip install 19 s; calibrated_kabsch pytest step 37 s, viz 19 s), slow job 101 s (pip install 18 s; calibrated_kabsch slow tests 14 passed, 1 skipped in 55.3 s, viz 3 passed in 18.3 s).
- Reading: the cache saves about 4 s per job (pip still resolves and installs; only the downloads are cached). Tests dominate both jobs. The slow job grew by the two new slow M10 tests (12 to 14), and the cold run's slow tests already took 50.5 s against 32.4 s at `a0462c4` (run 50369813006), so the runners are slower today than on 2026-12-18; the fast job is above the 60 s goal of M8c step 8 again (pytest steps 56 s, job 85 s with setup).

Step 2 to 4, save and load (done, `b5e38ff`):
- `core/correction/store.py`: `FittedCorrection` (a `ResidualPrior` with a tau and noise scale for every K, each one value or one per twist component; `hold_order_deg`; `fit`, the hashed fit config; `families`, `labels`, `label`). `save` writes `model.npz` (`format_version`, per K and segment the coefficient mean (6p,), covariance (6p, 6p), residual noise (6, 6)) and `model.json` (format_version, config_hash, fit, basis knots, hold order, families, labels, label, per K the model label, its band (training flexion range, deg), tau, noise scale and fit summary). `config_hash` = sha1 of the fit config as JSON with sorted keys (the dataset config convention; core cannot import `data.dataset.json_hash`). `load` refuses an unknown format_version (JSON or npz), a config_hash that is not the hash of the stored fit config (hand-edited), and a config_hash other than `expected_config_hash`, each with a message that says to refit.
- `learning/fit_model.py`: `fit_model(folder, fold=None, ks=consistency.HOLDS)` runs `consistency.row_a_prior` on every body (fold None, the model to deploy) or the train bodies of one M8c fold. Row A fits every K up to the largest and tunes the asked K plus the preview's curve K (3); the model keeps the tuned ones (an untuned K has no tau and cannot be used). Fit config: dataset name and config hash, fold, n_folds, split seed, train and test bodies, basis, ridge, K, tuned K, hold order (90, 30, 60, 110, 15 deg), tuning grids.
- CLI `python -m calibrated_kabsch.learning fit --dataset <folder or name> [--out] [--fold] [--holds] [--n-folds]` (`learning/__main__.py`, allowed to print in `test_architecture.py`); default out `outputs/models/<name>` (`paths.MODELS`; `outputs/` is in `.gitignore`).
- Tests: `tests/core/correction/test_store.py` (7, fast): a round trip predicts bit for bit (prior and prior + holds on a test body, mean, covariance and corrected bone poses, beyond the band at both ends, tau per DOF and scalar); wrong format_version (JSON and npz) refused; hand-edited fit and wrong expected hash refused; record contents; a K without a strength refused. `tests/learning/test_fit_model.py`: (slow) fold 1 model of a 6-body stand-in dataset, saved and loaded, gives exactly (`np.array_equal`) the `prior_A_<k>` bone poses of `learning/predictions.py` on that fold's test bodies at K = 0 to 3, with the same tau per K; (slow) the CLI writes a loadable model; (fast) an unknown dataset is refused. Shared fixture `row_a_tiny` in `tests/conftest.py` (for M11 too).
- Command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch.learning fit --dataset skel_pop32 --out outputs/models/skel_pop32` at `b5e38ff` (clean), 23.3 s wall (log `outputs/logs/m10_fit_skel_pop32.log`). 32 bodies (hip_driven, hysteresis, linear_rigid, nonlinear_flexion), K = 0 to 5, config_hash `33b8bf5e076cfb6a987171a3ff68522691a60a4d`, band -7.2 to 101.3 deg at every K; `model.npz` 186,554 bytes, `model.json` 8,394 bytes. Four tuning choices at a grid edge (logged warnings). Loaded again with the expected hash: same K, basis and hold order. Synthetic, ASSUMED amplitudes, TRACKING-ONLY.
- `make check-fast` before the commit: exit 0; ruff all checks passed, 285 files formatted; calibrated_kabsch 1179 passed, 15 deselected (36.30 s); marker_tracking 154; viz 124 passed, 3 deselected (14.42 s).
- Acceptance (compressed path): save and load round trip passes, bit for bit, also against the M8c row A predictions. The recovery test on linear-Gaussian bodies is in `test_fit_population.py` since M8b. `make regression` not affected (no estimator change).
- Open issues: the model label comes from `consistency.run_label` and says "ASSUMED population consistency" also for `skel_pop32`, whose consistency is 0 (not set). Not changed: the M8c label text is shared with the viewer.

Notes for M11 (design from reading the code, nothing built yet):
- `CorrectionCalibration(Calibration)` in `core/correction/calibration.py`: P0, B0 of the base calibration (the oracle reference-hold calibration of the holds shard, `learning.targets.reference_calibration`, as row A); `depends_on_pose` True; `reference(seg)` gives the base B0 (first pass = plain Kabsch), `reference(seg, knee_pose)` gives `B0 @ se3_exp(correction.predict(seg, first-pass flexion))`. Then `M @ (B0 @ E)` equals row A's `(M @ B0) @ E` up to rounding, so 1e-12 holds.
- Holds: `core/correction/holds.py` `Hold` (index, frames, nominal flexion for the hold order, markers per frame, measured bone pose per segment and frame, source, noise sd (6,)); `data/holds.py` `HoldSource` protocol and `SimulatorHoldSource` (holds shard: `calib_poses`, truth bone poses). The calibration runs `estimate_frame` with the base calibration on each hold frame, keeps OK frames, y = mean `se3_log(inv(K) @ bone)`, flexion = mean first-pass flexion (as `preview.hold_observations`), orders the holds by `hold_order_deg` within 2.5 deg, then `prior.posterior`. Noise sd 0 passes no measurement covariance (bit-identical).
- `describe(knee_pose)`: first-pass flexion, flexion and varus posterior sd (delta method on the residual posterior covariance; T = inv(E_F) T1 E_T depends only on the first-pass pose), policy columns, flags (OUT_OF_FLEX_BAND, CALIB_ORACLE; the other MASTER_PLAN 4.7 flags have no threshold or input yet). `results_table` takes the calibration_info keys from the results (multi-pose gives the same three columns, so its output stays identical).
- Key test on `row_a_tiny`: `estimate_frame` with the calibration reproduces `prior_A_<k>` of `predictions` to 1e-12 on OK frames.

Stopped after M10: the context passed half. Next: M11.

### M8c Population consistency, SKEL default (2026-12-18)

Reasoning from M8b (user, 2026-12-18): the holds fixed most of the error, but the population prior added nothing and its mean alone was worse than plain Kabsch. Cause: the M6 families draw each body's slide direction at random, so the population mean is about zero by construction and pretraining has nothing to learn. Real tissue tends to share a sliding pattern across people, differing mainly in amount. Hysteresis is a known limit of static holds: recorded, no change.

Plan (8 steps in `MILESTONES.md`, one commit each):
1. SKEL default where code exists today (previews, the step 6 results command); the M12 results configs and the M15 demos follow it (recorded in their milestones: `compare`, `dashboard` and `configs/experiments/` do not exist yet). Stand-in dataset labels say "CI and no-licence fallback".
2. `population_consistency` on the skin families: a shared population pattern from a fixed population stream, blended with the body's own draw; 0 skips the shared draw entirely, so today's bytes stay.
3. Holds config: a list of hold angles (default today's 0, 30, 60, 90), 6 holds for the variants; only holds shards regenerate.
4. to 8. as listed. The council blueprint is not in the repo. The user gave its flag table and the exact `OUT_OF_FLEX_BAND` rule on 2026-12-18. They are now in MASTER_PLAN 4.7 and in the step 5 text of `MILESTONES.md`: the band per method; flagged when the first-pass flexion is outside it, no margin; the edge value held; the flag per frame in the results; the step 6 table counts the flagged frames and reports errors with them included and excluded.

Step 1, SKEL as main dataset (done, 2026-12-18):
- `paths.MAIN_DATASET` = `output/calibrated_kabsch/datasets/skel_pop32`. `python -m knee_viz preview [<dataset>] --body <id>` and `python -m calibrated_kabsch preview [--dataset <folder>] --body <id>` default to it.
- `configs/datasets/smoke.json` and `standin_pop64.json` labels now say "stand-in bodies (not SKEL), the CI and no-licence fallback", so every figure and table drawn from a stand-in dataset says it. The datasets on disk keep the old label until step 4 regenerates them.
- Not doable yet, recorded instead: `make demo` and `make demo-skel` call `calibrated_kabsch compare` and `knee_viz dashboard`, which do not exist (M12, M14), and there is no `configs/experiments/`. MILESTONES M12 says every results config defaults to `skel_pop32`; M15 says `make demo-skel` is the main demo and `make demo` labels itself the fallback on every figure (its run labels come from the scenario trial notes, which the viewer goldens check, so that is a deliberate golden change there). MASTER_PLAN 5.5 and 6 carry the M8c reasoning.
- Tests: `test_dataset_config.py::test_stand_in_configs_call_themselves_the_fallback` (every committed stand-in config says it, the SKEL one does not), `test_preview.py::test_cli_defaults_to_the_main_dataset`, the viz `--saved` test without a dataset argument.
- `make check-fast`: exit 0, 45.6 s wall; calibrated_kabsch 987 passed, 3 deselected (31.90 s); marker_tracking 154 (0.26 s); viz 109 passed, 1 deselected (12.77 s). `make regression`: 4 passed. Goldens: 5 passed.

Stopped after step 1: the context passed half (the M8b work ran in the same context). Next: step 2, population consistency.

Step 2, population consistency (done, 2026-12-18):
- `sim/artefacts/base.py`: with `population_consistency` c > 0, a slide family gives a body `sqrt(1 - c) * own + sqrt(c) * a * shared`. `own` is today's draw from the body's tissue stream. `shared` is the same family's draw from a fixed population stream (`pattern_rng`), the same in every dataset, so `skel_pop32` and `standin_pop64` variants share one pattern. `a` (`body_amount`) is one per body, log-normal from the tissue stream, E[a^2] = 1, ASSUMED spread 0.3 (about 0.5 to 1.7). The population mean is `sqrt(c) E[a] shared` (0 at c = 0). Over bodies, a coefficient's mean square is `(1 - c) sd^2 + c shared^2`, which equals the configured sd^2 on average over pattern draws. At c = 0 nothing more is drawn.
- Families with it: `linear_rigid`, `hip_driven` (all draws blend), `nonlinear_flexion`, `hysteresis` (the saturation angle and time constant stay the body's own: they are not slide directions), `nonuniform` (the shared pattern is a whole random field; `blend` joins both feature sets, so the field is `w_own f_own + w_shared f_shared` exactly). `press` draws nothing and has none.
- Records: `registry.params_record` leaves `population_consistency` out at 0, so shard records and dataset hashes stay as before M8c. Above 0 it is in the record and the hash, and the family label and the shard label get `; ASSUMED population consistency <c>`. The five family configs list it at 0.0 with an ASSUMED note.
- Dataset configs: the optional key `population_consistency` sets it in every family of the mixes that has one (step 4 uses this for the variants). It is refused if no family has one, or if it is outside [0, 1].
- Bytes check at c = 0 (one-off, scratch folder): before editing, at `f50b21a`, I generated `configs/datasets/smoke.json` and a 6-body scratch config with every slide family (each mixed with `nonuniform`, plus `press`, `dropout` and `depth_noise_d456`) through `sim.generate.generate(..., git_commit=None)`. After the change I generated both again. `diff -r` (without `generate.json`) found no difference. Config hashes unchanged: smoke `ff7b3e7a…`, scratch `6e4e70e7…`. The sha256 of every family's default coefficients for body seeds 0 to 9 is pinned in the tests.
- Tests: `tests/sim/artefacts/test_artefact_consistency.py` (40): c = 0 gives today's coefficient hashes and leaves the record without the key; above 0 the key is recorded and labelled; out-of-range values refused; at c = 1 every body's slide directions are `a * shared` (`nonuniform`: its field); the saturation angle and time constant are unchanged; the `nonuniform` blend is the blended field; `body_amount` has E[a^2] = 1; mean and mean square over 2000 bodies at c = 0, 0.5, 0.9, 1; the record carries it into `apply_skin`. `test_dataset_config.py` +4: the key sets every slide family, labels it and changes the hash; explicit 0 equals the config without the key; refusals.
- `make check-fast`: exit 0. ruff: all checks passed, 255 files formatted. calibrated_kabsch 1031 passed, 3 deselected (33.12 s). marker_tracking 154 (0.29 s). viz 109 passed, 1 deselected (12.91 s). `make regression`: 4 passed. Goldens: 5 passed.

Step 3, holds config (done, 2026-12-18):
- New dataset config key: `hold_flexions_deg`, the flexion of each hold of the holds shard in the order visited, starting at 0. The default is today's (0, 30, 60, 90). Step 4's variants use (0, 15, 30, 60, 90, 110). `sim/generate.motion_table` builds the holds motion with `calibration_holds` and `calibration_hold_frames` at those angles. `shards.make_shard` and `shard_trial` take the hold frames (`calib_poses`; None keeps the preset's). The refusals reuse `calibration_hold_phases` (first hold at 0, at least one hold) and add a check for duplicates. No cap at 6: the milestone's "up to 6" is the variants' setting.
- Only the holds shards change. The motion shards' arrays do not depend on the holds: the layout and the SKEL measurement come from frame 0, the rest pose, the same for any holds. Their meta changes only through the config hash. Regenerating a dataset (2 min for `skel_pop32`, M7) replaces this "holds shards only" machinery.
- `DatasetConfig.to_dict` leaves `hold_flexions_deg` out at its default (`HASHED_IF_SET`), so today's configs keep their hash and bytes. Rechecked as in step 2: the smoke and all-slide-family scratch datasets are byte-identical to `f50b21a` (`diff -r` without `generate.json`), with the same hashes.
- SKEL with six holds (one-off: `<scratchpad>/skel_six.py`, 1 body of `skel_pop32`, screw_home plus holds, 4.4 s): the holds shard has 135 frames, and the true knee flexion at the six holds is 0.0, 15.0, 30.0, 60.0, 90.0, 110.0 deg.
- Tests: `test_generate.py::test_hold_flexions_change_only_the_holds_shards` (tiny dataset with six holds: 135 frames, six holds at the asked flexions; every array of the motion shards equal to the 4-hold tiny dataset, meta equal apart from the hash and the git commit). `test_dataset_config.py` +4: the default stays out of `to_dict` and the hash, six holds change both; refusals (first hold not 0, empty, duplicate).
- `make check-fast`: exit 0. ruff: all checks passed, 255 files formatted. calibrated_kabsch 1036 passed, 3 deselected (35.81 s). marker_tracking 154 (0.31 s). viz 109 passed, 1 deselected (14.31 s). `make regression`: 4 passed. Goldens: 5 passed.

Next: step 4, generate the consistency variants (0, 0.5, 0.9) of `skel_pop32` and `standin_pop64`, with six holds.

User (2026-12-18, after step 3): the four choices of steps 2 and 3 are approved: one fixed shared pattern for every dataset, one amount per body for all families, the saturation angle and time constant per body, full regeneration instead of a holds-only tool. Step 6 gets a sanity row (consistency 0: the prior adds nothing over holds only, as in M8b; otherwise stop and report) and the reading names the first consistency and K at which the prior beats holds only by a clear margin, with numbers (MILESTONES step 6).

Step 4, consistency variants (done, 2026-12-18):
- Configs `configs/datasets/{skel_pop32,standin_pop64}_{c00,c05,c09}.json`: each its base dataset (same bodies, motions, mixes, seeds, split) with `hold_flexions_deg` [0, 15, 30, 60, 90, 110] and `population_consistency` 0, 0.5 or 0.9. Labels say "six calibration holds"; above 0 `config_from_dict` adds "ASSUMED population consistency c" to the dataset label once (so `dataset.json`, which the preview reads, says it too); c00 says "population consistency 0 (each body its own slide direction)" by hand. `make data-consistency` generates all six. Test: `test_dataset_config.py::test_consistency_variants` (6).
- Generated with `make data-consistency` at `515c795` (17 min 37 s for the six, `time`). From each `generate.json`:

  | dataset | shards (bodies) | shard bytes | on disk | wall time | workers | git_dirty |
  |---|---|---|---|---|---|---|
  | standin_pop64_c00 | 256 (64) | 22,872,288 | 22,876 KB | 33.2 s | 8 | false |
  | skel_pop32_c00 | 128 (32) | 11,640,977 | 11,684 KB | 361.0 s | 2 | false |
  | standin_pop64_c05 | 256 (64) | 22,864,969 | 22,864 KB | 71.3 s | 8 | true |
  | skel_pop32_c05 | 128 (32) | 11,639,264 | 11,684 KB | 311.8 s | 2 | true |
  | standin_pop64_c09 | 256 (64) | 22,862,789 | 22,868 KB | 42.3 s | 8 | true |
  | skel_pop32_c09 | 128 (32) | 11,636,419 | 11,680 KB | 230.7 s | 2 | true |

  The wall times are not clean: I ran the step 5 tests at the same time for all but the last one or two datasets. `skel_pop32_c09` (230.7 s) ran on an almost idle machine; M7 measured 128 s for `skel_pop32` with 4 holds (85 frames, now 135). `git_dirty` true: the step 5 files (`core/correction`, `learning`, viz) were uncommitted in the tree; generation uses none of them. The shards are about 12% larger than M7's (22.9 vs 20.4 MB, 11.6 vs 10.4 MB): the longer holds shard.
- Check (one-off, in the session): every dataset has 6 holds per holds shard (135 frames). The record of a `linear_rigid` shard has no `population_consistency` key at c00, and 0.5 or 0.9 above. Mean pairwise cosine of the femur and tibia rotation coefficients across the `linear_rigid` bodies (exam shards): skel 0.02 (c00), 0.59 (c05), 0.91 (c09); stand-in 0.00 (c00), 0.89 (c09). So the bodies share the slide direction as designed.
- `make check-fast` before generating (the commit above): exit 0; calibrated_kabsch 1042 passed, 3 deselected (53.25 s, the machine was busy); marker_tracking 154; viz 109 passed, 1 deselected.

Next: step 5, extrapolation and `OUT_OF_FLEX_BAND`.

Step 5, extrapolation and `OUT_OF_FLEX_BAND` (done, 2026-12-18):
- `core/correction/band.py`: `FlexionBand`, a union of closed flexion intervals (deg) with `of` (the range of some flexions), `union`, `contains` (edges inside, no margin), `out_of_band` (finite and outside; a NaN flexion is a failed frame, its status says it), `clamp` (nearest edge), `to_dict`; `OUT_OF_FLEX_BAND` and `flags`. Rule as in MASTER_PLAN 4.7.
- `CorrectionModel.band` (default None: no clamping, as before). `predict` clamps the flexion to the band, so the curve and its between-body spread hold the edge value outside it. Bands are set where a model is fitted: `fit_population` gives the prior the flexion range of its training rows. `fine_tune` gives the posterior the prior's band joined with the range of the holds. `flat_prior` has none, so holds only gets the range of the holds used. Prior plus holds is the union.
- `learning/preview.py`: `errors.csv` gets `flags` ('' or `OUT_OF_FLEX_BAND`, per frame and method; plain Kabsch never) and `first_pass_flexion_deg` (the column `flexion_deg` stays the flexion error). `summary.csv` adds `median_abs_in_band`, `p95_abs_in_band`, `n_in_band` (flagged frames excluded) and `n_flagged`; `median_abs`, `p95_abs`, `n_frames` keep all frames. `preview.json` gets `bands` per method.
- Behaviour change, as the milestone asks: the prior used to fall back towards 0 above its training range (the ridge), and now holds its edge value. `holds_only_1` now gives one constant correction (a one-point band), and every frame not exactly at its hold is flagged. The estimator does not use the correction yet, so `make regression` is untouched.
- Figures (`viz/knee_viz/plots/preview.py`): `correction.png` shades the flexion outside the band of prior + K holds, where every curve holds its edge value, and states the band. `flexion_error.png` shades the time spans where the prior + K frames are flagged. Preview folders written before this step have no bands, so the figures fall back to the training range.
- Tests: `tests/core/correction/test_band.py` (10): range, union with overlap, touching intervals and a gap, edges and NaN, clamp to the nearest edge across a gap, refusals, a model holding its edge value (mean and covariance), the band of each fit (prior + holds: the union; holds only: the holds; one hold: a point; no holds: the prior's). `test_fit_population.py` +1 (the prior's band is the training range). `test_preview.py` +1 (the flags are exactly the frames outside each method's band; the summary counts add up; the in-band median). viz `test_preview.py` +2 and an updated label check (band from `preview.json`; `outside`, `flagged_spans`).
- `make check-fast`: exit 0. ruff: all checks passed, 257 files formatted. calibrated_kabsch 1058 passed, 3 deselected (82.01 s); marker_tracking 154 (1.10 s); viz 111 passed, 1 deselected (37.76 s). `make regression`: 4 passed. Goldens: 5 passed. The times are not the suite's: other applications kept the CPU busy (load average about 4 to 5, `sysctl vm.loadavg`). Step 8 measures on an idle machine or CI.

Next: step 6, the results table (with the sanity row at consistency 0).

Notes for step 6 (from reading the code; nothing decided by the user yet):
- The family-stratified split is not in the manifest. The M7 `body:test` tags come from a plain random split over all bodies (`generate.body_split`). Step 6 needs its own split: per family, `round(0.25 n)` test bodies from a seeded permutation. That gives `linear_rigid` 2 test bodies of 8 on `skel_pop32_*` and 4 of 16 on `standin_pop64_*`; the indices, and so the bodies, are the same in all three consistency variants. `run_preview` takes its train bodies from the tags and refuses tagged train bodies, so it needs a `train` argument.
- Training set: "stratified" means the prior trains on all other bodies of all four families (as in M8b). Each slide family has its own shared pattern, so that prior averages four patterns, which may hide the consistency effect for `linear_rigid`. Run the spec first; if the prior never wins, a same-family prior is the one-line follow-up, to be reported as an extra row and not as the spec.
- K = 1, 2, 3, 5 with six holds, `hold_order`: 60, then 30 and 90, then 15, then 110 deg, and the reference hold (0) last. So K = 5 is every non-reference hold.
- "Clear margin" is not defined yet. Proposal: prior + K median |error| at most 0.8 times holds only K, flexion and varus both, pooled over the test bodies and motions. State it with the table.
- Report every error twice, with flagged frames included and excluded (`summary.csv` columns from step 5), plus the flagged-frame count per method.

User decisions (2026-12-18, before step 6):
1. Training set: both prior rows are always reported, decided now and not depending on the results. Row A "prior, all families" (the main, realistic row): trained on the train bodies of all four families. Row B "prior, same family" (an upper bound, labelled so): trained on the `linear_rigid` train bodies only. The same two rows for prior plus K holds.
2. Clear margin: the prior (row A or B) beats holds only at a given consistency and K only when all three hold, for flexion and for varus: (a) median |error| at most 0.8 x holds only; (b) 95th percentile |error| not larger than holds only; (c) paired per-body comparison: the prior wins in at least 75 % of the test bodies, reported as "w of n bodies".
3. The sanity row stays: at consistency 0 the prior adds nothing over holds only; if it does, stop and report.
4. The 5-line reading states the first consistency and K where row A clearly wins, the same for row B, and whether SKEL and stand-in agree.

Step 6 plan:
1. `learning/consistency.py`: the family-stratified split (per mix, `round(0.25 n)` test bodies from a permutation with seed 0); priors A and B fitted once per dataset; each `linear_rigid` test body through `preview_body` with each prior (holds only from the row A call, whose residual noise it uses); flexion and varus error per frame with its flag.
2. Tables: median and p95 |error| pooled over the test bodies and motions, flagged frames included and excluded, the flagged count; per-body medians; a verdict per dataset, consistency, row and K with conditions (a) to (c). The verdict uses all frames (flagged included): flagged frames are still output, and holds only with one hold flags almost every frame.
3. `python -m calibrated_kabsch consistency` writes `output/calibrated_kabsch/consistency/` (CSV, Markdown, JSON); `python -m knee_viz consistency` draws error vs K, one line per consistency level.
4. Sanity: at consistency 0, no row and no K may clearly win, on either dataset; otherwise stop and report.

Step 6, STOPPED at the sanity row (2026-12-18): at consistency 0 the prior clearly beats holds only on the stand-in. Steps 7 and 8 not started; the c05 and c09 variants were not run and the knee_viz figure is not written.
- Code (`5283740`): `learning/consistency.py` (split, rows A and B, table, per-body medians, verdicts, sanity, first clear win, Markdown), `python -m calibrated_kabsch consistency [--dataset ...] [--out] [--holds 1 2 3 5]`, `paths.CONSISTENCY`. Tests: `tests/learning/test_consistency.py` (7: the split is per mix, seeded and order-free; rows A and B; each condition (a) to (c) alone fails the verdict, 3 of 4 bodies passes (c), 2 of 4 does not; flexion and varus both needed; first clear win and sanity; a tiny 6-body dataset end to end with labels, methods and counts; the CLI). The tiny test found a bug before any result was recorded: the consistency is in the family params of `dataset.json`, not at the top; fixed.
- Split (seed 0): `skel_pop32_c00` test bodies skel_008, skel_012; row A 24 train bodies (first-pass flexion -7.2 to 123.5 deg), row B 6. `standin_pop64_c00` standin_008, standin_032, standin_052, standin_060; row A 48 (-3.8 to 119.7 deg), row B 12.
- Command: `.venv/bin/python -m calibrated_kabsch consistency --dataset output/calibrated_kabsch/datasets/skel_pop32_c00 --dataset output/calibrated_kabsch/datasets/standin_pop64_c00` at `5283740` (clean), 6.9 s. Output `output/calibrated_kabsch/consistency/` (`table.md`, `verdicts.csv`, ...). It prints `Sanity (consistency 0, no clear win): FAILED`.
- Verdicts at consistency 0, prior + K against holds only K, all frames; ratio = median / holds only median; p95 prior / holds only (deg). Synthetic, ASSUMED amplitudes, TRACKING-ONLY:

  | dataset | row | K | flexion ratio | flexion p95 | flexion wins | varus ratio | varus p95 | varus wins | clear |
  |---|---|---|---|---|---|---|---|---|---|
  | standin c00 | A | 1 | 0.42 | 1.48 / 2.58 | 4 of 4 | 0.26 | 2.55 / 6.34 | 4 of 4 | yes |
  | standin c00 | A | 2 | 0.40 | 1.24 / 2.59 | 4 of 4 | 0.25 | 1.65 / 6.34 | 4 of 4 | yes |
  | standin c00 | A | 3 | 0.76 | 1.22 / 1.56 | 3 of 4 | 0.62 | 1.57 / 3.29 | 4 of 4 | yes |
  | standin c00 | A | 5 | 0.80 | 1.28 / 1.28 | 4 of 4 | 0.86 | 1.66 / 1.97 | 4 of 4 | no |
  | standin c00 | B | 1, 2, 3 | 0.42, 0.40, 0.73 | | 4 of 4 each | 0.30, 0.24, 0.54 | | 4 of 4 each | yes |
  | skel c00 | A | 1 | 0.41 | 2.11 / 1.98 | 2 of 2 | 0.24 | 2.97 / 4.46 | 2 of 2 | no (p95) |
  | skel c00 | A | 2 | 0.62 | 1.18 / 1.53 | 1 of 2 | 0.35 | 3.20 / 3.93 | 2 of 2 | no (wins) |
  | skel c00 | A | 3, 5 | 0.86, 0.94 | | 1 of 2 | 0.49, 0.92 | | 2, 1 of 2 | no |
  | skel c00 | B | 1, 2, 3, 5 | 0.90, 1.23, 1.35, 1.37 | | 1 of 2 each | 0.26, 0.43, 0.52, 1.08 | | 2, 2, 1, 1 of 2 | no |

  SKEL passes only on p95 and the per-body count of 2 test bodies. Its medians show the same effect at K = 1 and 2 (row A flexion 0.41, varus 0.24).
- Cause (my reading, checked once): holds only does not know the reference hold. `hold_order` puts the 0 deg hold last, so K = 1 to 5 of six holds never include it. Since step 5 holds only also holds its edge value outside its holds: one hold gives one constant correction for every frame, and below 30 deg it keeps the 30 deg value where the true correction goes to 0 (the calibration is made at 0 deg). The prior learned from every train body that the correction is about 0 at the reference pose and how smooth it is. That is shared by construction and has nothing to do with population consistency. Two checks:
  - Flagged frames excluded (`table.md`), holds only is as good as the prior inside its band: K = 2 flexion median 0.38 vs 0.30 (stand-in), 0.21 vs 0.29 deg (SKEL).
  - One-off, `<scratchpad>/diag/anchor.py`: holds only on its K holds plus the reference hold, against prior A + K, consistency 0. The holds-only residual noise here is 1e-8, the run's comes from the prior; noted, it barely matters next to the flat prior. No clear win at any K on either dataset. Stand-in flexion ratio 1.07, 0.85, 1.00, 0.92 and varus 0.84, 0.80, 1.19, 1.10 for K = 1, 2, 3, 5 (prior A wins 2, 3, 1, 3 of 4 bodies in flexion). SKEL flexion 0.99, 1.04, 1.08, 1.05 and varus 0.74, 1.20, 1.54, 1.31.
- For the user to decide before step 6 continues:
  1. Comparison: give every method the reference hold (free: the calibration is made there), so that K counts the extra holds and holds only gets the 0 deg anchor (the check above), or keep the M8b hold order and change the sanity row's expectation.
  2. SKEL has 2 `linear_rigid` test bodies, so condition (c) means 2 of 2 and one body decides. A 4-fold split over its 8 bodies would give 8 test bodies (stand-in 16), with 4 prior fits per row instead of 1.

User decisions on the sanity failure (2026-12-18), recorded here and in MASTER_PLAN 5.5 and 7 before any new number:
1. Every method gets the 0 deg reference hold for free. K counts extra holds only; K = 0 means the reference hold only. The extra holds are added in this fixed order, decided now: 90, 30, 60, 110, 15 deg. The reference hold is part of every method's flexion band.
2. A 4-fold split by body, stratified by family, so every body is tested once. Per row, the prior is fitted once per fold. The 75 % win rule applies to all test bodies pooled over the folds.
Then step 6 reruns from the start: K = 0, 1, 2, 3, 5; consistency 0, 0.5, 0.9; SKEL and stand-in. Sanity row first (consistency 0: the prior must not clearly beat holds only; if it still does, stop and report). Main table `linear_rigid`; a secondary table in the same format, without a reading, for the other three families (`nonlinear_flexion`, `hip_driven`, `hysteresis`). Then the error-vs-K figure and the 5-line reading, then steps 7 and 8, a commit after each step. The run above (`5283740`, `496ef2d`) stays as the record of the failure; its numbers are superseded.

Step 6 rerun plan:
1. `learning/preview.py`: `hold_order` puts the reference hold first (rank 0), then the extra holds in the fixed order 90, 30, 60, 110, 15 deg, each found by its true flexion (learning sees truth; the nominal angles live in the dataset config, which `learning` may not import from `sim`). Every fit uses the reference hold plus K extra holds; the no-hold prior method goes, `prior_0` is the prior plus the reference hold. knee_viz preview follows (K = extra holds).
2. `learning/consistency.py`: 4-fold split per mix (seed 0, a permutation per mix, fold = position mod 4); per fold, row A on the train bodies of every mix, row B per test family on that family's train bodies; every body of every family tested once. Verdicts per test family; `linear_rigid` main, the other three secondary.
3. Run the consistency 0 datasets first (sanity), then all six; then `python -m knee_viz consistency` for the figure, then the reading.

Step 6 rerun, code (done, `02bb130`):
- `learning/preview.py`: `EXTRA_HOLD_ORDER_DEG` = (90, 30, 60, 110, 15). `hold_order` returns the reference hold (rank 0), then the extra holds in that order, each matched by its true flexion within 2.5 deg (`HoldObservation.true_flexion_deg`); a hold at no named angle is left out with a warning; no reference hold, or two holds near one angle, is refused. `prior_K` and `holds_only_K` fit the reference hold plus K extra holds; `prior_0` replaces the no-hold `prior` method (curves.csv keeps `prior_mean`/`prior_sd`, the population prior itself). `holds.csv` and `preview.json` carry rank and true flexion; `preview.json` the order. Default K (preview CLI) 0, 1, 3, 5.
- `learning/consistency.py`: `fold_split` (per mix a permutation with seed 0, fold = position mod 4; a mix needs 2 bodies). Per fold: row A on the train bodies of every mix, row B per test family on its train bodies; every body of every family is tested once. Tables, verdicts and sanity per family; the sanity row and the first clear wins are for `linear_rigid`, clear wins of the other families at consistency 0 are listed, not deciding. `table.md`: main table, then the secondary table (same format). Default K 0, 1, 2, 3, 5.
- knee_viz preview: K is the extra holds; folders written before this step are refused with a message.
- Tests: `test_preview.py` (hold order: six and four holds, input order, an unnamed hold, refusals; ranks and true flexions of the tiny run; bands: `holds_only_0` a point, `holds_only_1` reference to 90 deg, `prior_0` the training range joined with the reference), `test_consistency.py` (folds: every body once, a quarter of each mix per fold, seeded and order-free, fewer bodies than folds; consistency from the family params; sanity per family; tiny run: 3 folds, fits per fold, every body tested, 24 verdict rows of 3 bodies), viz `test_preview.py` (+1: old folders refused).
- `make check-fast`: exit 0. ruff: all checks passed. calibrated_kabsch 1067 passed, 3 deselected (36.00 s); marker_tracking 154 (0.28 s); viz 112 passed, 1 deselected (13.21 s). `make regression`: 4 passed. Goldens: 5 passed.

Step 6 rerun, STOPPED again at the sanity row (2026-12-18):
- Command: `.venv/bin/python -m calibrated_kabsch consistency --dataset output/calibrated_kabsch/datasets/skel_pop32_c00 --dataset output/calibrated_kabsch/datasets/standin_pop64_c00 --out output/calibrated_kabsch/consistency_sanity` at `02bb130` (clean), 35.7 s wall. It prints `Sanity (linear_rigid, consistency 0, no clear win): FAILED`. The c05 and c09 variants were not run; no figure, no reading; steps 7 and 8 not started.
- One cell fails: stand-in, row A, K = 1 (the reference and the 90 deg hold). Flexion: median ratio 0.73, p95 1.64 vs 2.19 deg, 13 of 16 bodies. Varus: ratio 0.75, p95 1.89 vs 2.88 deg, 13 of 16 bodies. Every other `linear_rigid` cell at consistency 0 is not clear, on both datasets:

  | dataset, row | K = 0 | K = 1 | K = 2 | K = 3 | K = 5 |
  |---|---|---|---|---|---|
  | skel c00, A: flexion / varus ratio | 0.79 / 1.09 | 1.01 / 1.00 | 1.08 / 1.34 | 1.09 / 1.21 | 1.06 / 1.15 |
  | skel c00, B | 0.96 / 1.22 | 1.05 / 1.11 | 1.12 / 1.27 | 1.15 / 1.27 | 1.11 / 1.37 |
  | standin c00, A | 0.95 / 1.03 | **0.73 / 0.75** | 0.90 / 1.12 | 0.97 / 1.11 | 0.91 / 1.06 |
  | standin c00, B | 1.06 / 1.17 | 0.79 / 0.82 | 0.82 / 0.99 | 0.88 / 0.99 | 0.92 / 1.03 |

  Ratio = median |error| of prior + K over holds only with K, all frames; wins, p95 and the flagged-excluded tables are in `output/calibrated_kabsch/consistency_sanity/table.md`. Synthetic, ASSUMED amplitudes, TRACKING-ONLY.
- Secondary (not deciding): `skel_pop32_c00` `hysteresis` row B, K = 0 is a clear win too.
- Cause (my reading, checked once): with two holds the holds-only fit is not a line. Holds only has a flat prior over 7 B-spline coefficients; two holds pin two values and the rest of the curve stays near 0. One-off `<scratchpad>/diag/two_holds.py` (stand-in c00 body `standin_000`, its fold's row A prior, tibia rx at 0, 15, 30, 45, 60, 75, 90 deg): holds only 0.00, 0.03, 0.27, 0.89, 2.01, 3.47, 4.13 deg; the line through the two holds 0.00, 0.69, 1.38, 2.07, 2.76, 3.45, 4.14; prior A + 1 0.05, 0.47, 0.95, 1.53, 2.23, 2.98, 3.50. So the prior wins at K = 1 by knowing that the curve is smooth between holds, which every body shares at any consistency. With 3 or more holds holds only fills the gaps itself, and the win is gone (K = 2: ratio 0.90 / 1.12).
- For the user to decide before step 6 continues:
  1. Holds only as a fair non-learned baseline: piecewise-linear interpolation through its holds (edge value outside), or a flat prior with a smoothness penalty, instead of the flat prior on the B-spline coefficients. Either needs no population.
  2. Or keep holds only as it is and change the sanity row (for example, ignore K = 1, where holds only has only two points).

User decisions on the K = 1 sanity cell (2026-12-18), recorded here and in MASTER_PLAN 5.5 before any new number:
1. Holds only becomes piecewise linear between its holds (the reference hold included) in se(3) log coordinates, per component, holding the edge value outside its holds. No flat-prior spline any more. Cross-check: on one test body, compare it with the existing `multi_pose` interp mode on the same holds and report the largest difference in flexion and varus.
2. The sanity row stays unchanged, K = 1 included.
3. Diagnostic, not blocking: on `skel_pop32` with every artefact amplitude set to 0 (STA off, a small extra dataset), check whether `prior_0` (rows A and B) beats plain Kabsch. If yes, SKEL's own skinning gives a shared pattern at every consistency. Record the result and state it in the reading.
Then the consistency 0 sanity row again. If it passes: step 6 for 0.5 and 0.9, the error-vs-K figure, the 5-line reading, then steps 7 and 8. If it fails: stop and report.

Holds only, piecewise linear (done, 2026-12-18):
- `core/correction/piecewise.py`: `PiecewiseLinearCorrection.from_holds(flexion, y, label)`: per segment and component `np.interp` over the holds' first-pass flexions (sorted; equal flexions averaged), so the edge value holds outside; a zero covariance; band = the holds' range. It predicts and corrects like `CorrectionModel`. `learning/preview.holds_only` builds it from the reference hold and K extra holds; `holds_only_<K>` no longer uses `flat_prior` (which stays in `posterior.py`, M8b).
- Cross-check against the `multi_pose` interp mode (one-off `<scratchpad>/diag/interp_check.py skel_pop32_c00 skel_008`: `pipeline.run` with `multi_pose_oracle`, mode `interp`, the holds shard's `calib_poses` cut to the same holds, against holds only on the same holds; every motion shard of the body, 281 frames). Largest |difference|, flexion / varus (deg): K = 0 0.047 / 0.136, K = 1 0.058 / 0.170, K = 2 0.058 / 0.168, K = 3 0.058 / 0.168, K = 5 0.059 / 0.169. K = 0 (one pose, no interpolation) already shows most of it, so the gap comes from the two reference calibrations (interp: the median snapshot of each hold and the true bone frame at its first frame; holds only: the targets' calibration on the reference hold and the mean twist over the hold's frames), not from the interpolation (Slerp of B0 against linear in the twist).
- Tests: `tests/core/correction/test_piecewise.py` (3: linear between holds, edge value outside, NaN stays NaN, zero covariance, band; one hold is a constant; equal flexions averaged; refusals; `correct` = K @ exp(curve)). The preview and consistency tests pass unchanged.
- `make check-fast`: exit 0. ruff: all checks passed. calibrated_kabsch 1073 passed, 3 deselected (36.99 s); marker_tracking 154 (0.29 s); viz 112 passed, 1 deselected (13.60 s). `make regression`: 4 passed. Goldens: 5 passed.

Sanity row with holds only piecewise linear (done, 2026-12-18): PASSED.
- Command: `.venv/bin/python -m calibrated_kabsch consistency --dataset output/calibrated_kabsch/datasets/skel_pop32_c00 --dataset output/calibrated_kabsch/datasets/standin_pop64_c00 --out output/calibrated_kabsch/consistency_sanity` at `6327ca1` (clean), 36.7 s wall. It prints `Sanity (linear_rigid, consistency 0, no clear win): passed`; first clear win at consistency 0: never, for both rows and both datasets.
- `linear_rigid`, median ratio prior + K / holds only with K, flexion / varus, all frames (wins, p95 and the flagged-excluded tables in `output/calibrated_kabsch/consistency_sanity/table.md`). Synthetic, ASSUMED amplitudes, TRACKING-ONLY:

  | dataset, row | K = 0 | K = 1 | K = 2 | K = 3 | K = 5 |
  |---|---|---|---|---|---|
  | skel c00, A | 0.79 / 1.09 | 1.48 / 1.59 | 1.24 / 1.51 | 1.16 / 1.37 | 1.08 / 1.22 |
  | skel c00, B | 0.96 / 1.22 | 1.54 / 1.76 | 1.29 / 1.44 | 1.22 / 1.43 | 1.12 / 1.44 |
  | standin c00, A | 0.95 / 1.03 | 1.13 / 1.34 | 1.03 / 1.25 | 0.99 / 1.18 | 0.91 / 1.07 |
  | standin c00, B | 1.06 / 1.17 | 1.21 / 1.46 | 0.94 / 1.11 | 0.90 / 1.05 | 0.92 / 1.04 |

  K = 0 is unchanged from the run before (holds only with the reference hold alone was already a constant). From K = 1 on, piecewise-linear holds only is as good as the prior or better at consistency 0: the stand-in K = 1 cell went from 0.73 / 0.75 (clear win) to 1.13 / 1.34. On SKEL the prior is worse than holds only at every K >= 1 (varus wins 0 of 8 bodies).
- Secondary (not deciding): `skel_pop32_c00` `hysteresis` row B, K = 0 is still a clear win.

Stopped here: the context passed half. Next, in this order: (1) the STA-off diagnostic (decision 3: a `skel_pop32` variant with every artefact amplitude 0, then `prior_0` rows A and B against plain Kabsch); (2) step 6 on all six datasets (`python -m calibrated_kabsch consistency` with its defaults, K = 0, 1, 2, 3, 5); (3) `python -m knee_viz consistency`, the error-vs-K figure (not written yet); (4) the 5-line reading, with the diagnostic's result; then steps 7 and 8.

User decision on the prior strength (2026-12-18), recorded here and in MASTER_PLAN 5.5 before any new number:
- Reason (user): the prior is overconfident. At consistency 0 on SKEL, prior + K holds is up to 1.5 x worse than holds only (row A K = 1: 1.48 / 1.59 above), while a well-calibrated prior should fall back to about holds only when bodies share no pattern.
- One prior-strength scale tau multiplies the population covariance (every segment), and the residual noise level is fitted alongside. tau is chosen per fold by inner cross-validation over the fold's training bodies only: leave-bodies-out inside the training fold; objective the median |flexion error| plus the median |varus error| of prior + K holds, averaged over K = 1, 2, 3. Test bodies never influence tau.
- Rows: "A-untuned" (today's row A prior, tau = 1, kept for transparency), A and B use the tuned prior. The chosen tau per fold is reported.
- How the noise level is fitted (my choice inside the decision, open to correction): the posterior mean depends on tau x covariance and the noise only through their ratio (`fine_tune`: S = Phi tau C Phi^T + s R), so the error objective cannot choose both. One noise scale s multiplies the pooled residual noise of `fit_population` (every segment). For each tau on the grid, s is the maximum of the marginal likelihood of the inner-validation bodies' holds (all their usable holds) under N(Phi m, tau Phi C Phi^T + s R); tau is then the grid value with the lowest objective, and its s goes with it. Grids, fixed before any result: tau 10^-2 to 10^3 in half decades (11 values, 1 included), s 10^-3 to 10^3 in quarter decades (25 values); a choice at a grid edge is logged and recorded.
- Inner split: `fold_split` (4 folds, seed 0, stratified by mix) on the fold's training bodies of that row: row A all its train bodies, row B the test family's train bodies. Every training body is validated once; the medians pool all inner-validation bodies, their motions and every frame (flagged included, as the verdicts).
- Also added for the STA-off check, decided now: prior + K against plain Kabsch, the same three conditions, pooled over every family (a section of `table.md` and `kabsch_verdicts.csv`).

Prior strength, code (done, 2026-12-18):
- `core/correction/model.py`: `CorrectionModel.scaled(tau, noise_scale)` (covariance x tau, noise x s, mean and band kept). `core/correction/posterior.py`: `hold_log_likelihood` (the Gaussian marginal of the holds, the S of `fine_tune`, summed over segments).
- `learning/prior_strength.py`: `tune_prior` (inner folds given by the caller; per inner fold a population fit on the other training bodies; per tau the noise scale of the largest hold likelihood; the objective; the record with the whole grid). Fewer than 2 bodies left in an inner fold: untuned (tau = s = 1), logged and recorded as `tuned: false`; this happens only in the tiny test (row B with 2 bodies), never on the step 6 datasets (row B has 6 or 12).
- `learning/consistency.py`: rows `A-untuned`, `A`, `B`; targets computed once per body; per fold row A tuned on its train bodies, row B per test family on that family's train bodies, each with `fold_split` (4 folds, seed 0) of those bodies as the inner split. New outputs `tau.csv`, `kabsch_verdicts.csv` (prior + K against plain Kabsch, every family pooled), `table.md` sections for both; the verdict columns `holds_only_*` are now `reference_*`. The CLI prints tau per fold (row A, row B of `linear_rigid`).
- Tests: `test_posterior.py` +4 (scaled; the posterior mean depends on tau and s only through the ratio; the likelihood equals scipy's multivariate normal; over a noise-scale grid the likelihood peaks at the grid point nearest the true 25 on 200 simulated bodies). `test_consistency.py` +2 and updated (three rows; tau tuned per fold, on the grid, the objective the grid minimum, row B untuned with 2 bodies; `tune_prior` never receives a test body of its fold, by a spy; the Kabsch verdicts pool 6 bodies; the CLI prints tau).
- `make check-fast`: exit 0. ruff: all checks passed. calibrated_kabsch 1082 passed, 3 deselected (39.71 s); marker_tracking 154 (0.28 s); viz 112 passed, 1 deselected (13.53 s). `make regression`: 4 passed. Goldens: 5 passed.

STA-off check (done, 2026-12-18; decision 3 of the K = 1 sanity cell, not blocking):
- Dataset `configs/datasets/skel_pop32_sta_off.json`: `skel_pop32_c00` (same bodies, motions, mixes, six holds, seeds) with `artefact_configs` `configs/artefacts_sta_off/`, where every amplitude is 0 (slides, hysteresis, nonuniform field, press depth, depth noise, dropout rate). Test `test_dataset_config.py::test_sta_off_variant_zeroes_every_amplitude_and_nothing_else`. `make data-sta-off` at `7c602e0` (clean): 128 shards of 32 bodies, 10.0 MB, 131.6 s with 2 workers.
- Command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch consistency --dataset output/calibrated_kabsch/datasets/skel_pop32_sta_off --out output/calibrated_kabsch/consistency_sta_off` at `7c602e0` (clean), 31.7 s wall. The prior is trained on STA-off bodies too, so the only Kabsch error it can learn is SKEL skinning.
- The question, `prior_0` (reference hold only) against plain Kabsch, every family pooled (32 bodies; `kabsch_verdicts.csv`). Median |error| (deg), ratio to Kabsch, p95 prior / Kabsch, wins. Synthetic, TRACKING-ONLY:

  | row | flexion median (Kabsch 0.80) | ratio | p95 | wins | varus median (Kabsch 0.62) | ratio | p95 | wins | clear |
  |---|---|---|---|---|---|---|---|---|---|
  | A-untuned | 0.38 | 0.47 | 1.91 / 4.27 | 29 of 32 | 0.63 | 1.01 | 8.56 / 7.83 | 18 of 32 | no |
  | A (tuned) | 0.43 | 0.53 | 2.58 / 4.27 | 26 of 32 | 0.97 | 1.56 | 7.53 / 7.83 | 10 of 32 | no |
  | B (tuned) | 0.46 | 0.57 | 2.83 / 4.27 | 24 of 32 | 0.54 | 0.88 | 7.00 / 7.83 | 19 of 32 | no |

  Reading: yes in flexion, no in varus. SKEL skinning alone gives a shared flexion pattern that the prior learns without patient holds (about half the Kabsch flexion error, most bodies), at every consistency, since it does not come from the STA families. In varus `prior_0` is no better than Kabsch (row A worse). With holds both rows beat Kabsch clearly (K = 1: row A ratio 0.12 / 0.22, 32 of 32 bodies in both).
- Side results from the same run (`table.md`), not asked for: against holds only (`linear_rigid` bodies, 8), tuned row A wins clearly at K = 0 (ratio 0.33 / 0.59, 7 and 6 of 8 bodies), is about even at K = 1 (0.95 / 0.85), and is clearly worse from K = 2 on (1.43 / 2.15 at K = 2, 1.80 / 1.69 at K = 5, 0 of 8 bodies). Without STA the holds are nearly exact, and piecewise-linear holds only follows them more closely than the 7-coefficient B-spline posterior. The command prints "Sanity ... FAILED" for this run because the dataset records no consistency (read as 0); it is not the step 6 sanity row, which uses the `_c00` datasets.
- tau chosen per fold (`tau.csv`): row A 3.16 in all four folds (noise scale 0.032); row B `linear_rigid` 1000 (at the grid edge, noise scale 0.001), 10, 10, 31.6. Row B of the other families: 10 to 1000, four of the twelve at the upper edge (`hysteresis` in folds 1 to 3, `hip_driven` in fold 2). The objective (deg) fell from about 0.35 to 0.39 untuned to 0.19 to 0.21 for row A.

Stopped here: the context passed half. Next, in this order: (1) the consistency 0 sanity row with the tuned prior (`--dataset .../skel_pop32_c00 --dataset .../standin_pop64_c00 --out output/calibrated_kabsch/consistency_sanity`, with `OMP_NUM_THREADS=1`; stop and report if it fails); (2) step 6 on all six datasets (defaults); (3) `python -m knee_viz consistency`, the error-vs-K figure (not written yet); (4) the 5-line reading with the STA-off result and the tau values; then steps 7 and 8.

User decision on the model (2026-12-18, after the STA-off check), recorded here and in MASTER_PLAN 5.5 before any new number:
- Reason: the STA-off check. Without any STA, tuned row A beat piecewise-linear holds only only at K = 0 and was clearly worse from K = 2 on (1.43 / 2.15 at K = 2, 1.80 / 1.69 at K = 5, 0 of 8 bodies): the 7-coefficient spline posterior follows nearly exact holds less closely than straight lines between them. A prior that cannot fall back to holds only loses wherever the holds are good.
1. Model: prior plus holds = L(flexion) + r(flexion). L is the piecewise-linear holds-only curve through the body's holds (the reference hold included, edge value held outside), r a learned residual. The population prior is over r = y - L as spline coefficients, fitted on the training bodies with their own holds. tau scales the residual prior's covariance and is tuned by the same inner cross-validation. tau -> 0 must give exactly holds only (a test). At K = 0, L is (about) zero, so the model reduces to the population curve.
2. Rows: A (residual, tuned, all families), B (residual, tuned, same family), A-spline (today's tuned spline posterior, for transparency). A-untuned leaves the main table and stays in the CSV.
3. tau grid widened to 1e-3 .. 1e5; report how many fold choices hit a grid edge.
4. The sanity line is printed only for datasets with an explicit consistency of 0.
Then: the STA-off check again with the new rows; the consistency 0 sanity row (stop if it fails); step 6 on all six datasets; the error-vs-K figure; the 5-line reading (with the STA-off result: SKEL skinning gives a shared flexion pattern at every consistency); steps 7 and 8. A commit after each step.

My choices inside this decision (open to correction):
- One residual prior per K. L depends on the holds used, so for prior + K holds the training bodies' residuals are taken against their own L through the reference hold and the same K extra holds (same order, 90, 30, 60, 110, 15 deg). A test body's residual at its K + 1 holds is then 0 by construction; the posterior conditions on those zeros with the residual noise.
- How tau scales. With the covariance alone scaled, tau -> 0 gives L plus the population mean residual, not holds only. So tau scales the residual as a whole: covariance x tau and mean x sqrt(tau) (a residual draw times sqrt(tau); its second moment times tau). tau = 1 is the fitted residual prior, tau = 0 exactly holds only (no residual, band of the holds only). The noise scale s is fitted per tau as before, by the largest marginal likelihood of the inner-validation bodies' holds: for each K of the objective (1, 2, 3), the residuals of all their usable holds to their L_K, under the K-th residual prior. The posterior mean now depends on sqrt(tau) and s / tau separately, so s matters for the result.
- L at K = 0 is the constant through the reference hold, the mean target over its frames. It is not exactly 0: on `skel_pop32_c00` median 0.07 deg, largest 0.26 deg and 0.43 mm over bodies and segments (`standin_pop64_c00` 0.07, 0.22 deg, 0.39 mm; one-off `<scratchpad>/diag/yref.py`). Kept as it is, so that tau -> 0 equals holds only at every K, K = 0 included; the K = 0 model is then the population curve of y - y_ref, within these offsets of the population curve.
- A-spline is the tuned row A spline prior of the code above, with the widened grid (one grid for every tuned row). The sanity row and the first clear wins use rows A, B and A-spline (the main-table rows); A-untuned is in `verdicts.csv` only.
- "Explicit consistency": `dataset.json` leaves `population_consistency` out at 0 (dataset bytes and hashes kept, step 2), so the explicit value is the key in the dataset's config file `configs/datasets/<name>.json`. The `_c00` configs have it at 0; `skel_pop32_sta_off.json` and the base configs do not. No config file or no key: no sanity line.
- Grid edge: reported separately for tau and for the noise scale, with the count of fold choices at an edge.

Residual on straight lines, code (done, 2026-12-18):
- `core/correction/residual.py`: `ResidualPrior` (K -> residual prior as fitted, plus tau and the noise scale; `model(k)` applies covariance x tau, mean x sqrt(tau), noise x s; `posterior(holds)` = the line through the holds plus `fine_tune` of the K-th residual prior on the zero residuals at the holds, K = holds - 1; tau = 0 gives the line alone; `hold_log_likelihood(holds, ks)` sums, over ks, the residuals of every hold to the line through the first K + 1). `ResidualCorrection` predicts and corrects like the other corrections; its band is the holds' range joined with the residual's training range (tau = 0: the holds' range only).
- `learning/residual.py`: `residual_rows` (y - L_K on a body's rows, L_K through its own reference hold and first K extra holds), `fit_residual_prior` (`fit_population` per K).
- `learning/preview.py`: `prior_plus_holds` (spline posterior or residual posterior); `preview_body` takes either prior (a residual prior writes no `prior_mean` curve). `learning/prior_strength.py`: `tune_prior` takes the population fit as a function, so one procedure tunes both kinds; tau grid 1e-3 .. 1e5 in half decades (17 values); the record has `tau_at_edge` and `noise_at_edge` (and `at_grid_edge`, either).
- `learning/consistency.py`: rows A and B (residual), A-spline (spline, tuned), A-untuned (spline, tau = 1, CSV only). The test-time residual prior is fitted for K = 0 .. 5 (the preview's curve K 3 included), the inner one for K = 0 .. 3. `explicit_consistency` reads the key from `configs/datasets/<name>.json` (`paths.DATASET_CONFIGS`); a config value that disagrees with the dataset's record is refused. The sanity row and the first clear wins use rows A, B, A-spline on the datasets with an explicit 0; `table.md` and `consistency.json` count the fold choices at a grid edge per row; the CLI prints the sanity line only with such a dataset, and the tau of A, A-spline and B.
- Tests: `tests/core/correction/test_residual.py` (5: tau = 0 is exactly holds only for K = 0, 1, 2, prediction and correction bit for bit and the band, and tau 1e-6 and 1e-12 converge to it; the scaling; the posterior is the line plus the residual conditioned on zeros at the holds, which are 0 by construction; K = 0 with a zero reference hold equals the spline posterior with the same prior; the likelihood per K and its caps). `tests/learning/test_residual_fit.py` (2: residual rows against the line through the first K + 1 holds, edge value held, K capped; one prior per K whose mean is the mean residual, within 1.5e-3 rad, and the K = 3 residual inside the holds below 0.2 x the K = 0 one). `test_consistency.py` updated and +3 (explicit consistency from a config file; the committed configs give the sanity row to `skel_pop32_c00` and `standin_pop64_c00` only; the CLI prints the sanity line only with an explicit 0).
- `make check-fast`: exit 0. ruff: all checks passed. calibrated_kabsch 1101 passed, 3 deselected (47.53 s); marker_tracking 154 (0.27 s); viz 112 passed, 1 deselected (13.41 s). `make regression`: 4 passed. Goldens: 5 passed. `tests/learning/test_consistency.py` alone takes 13.9 s now (the tiny run is tuned three times per fold); step 8 looks at it.

STA-off check with the new rows (done, 2026-12-18):
- Command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch consistency --dataset output/calibrated_kabsch/datasets/skel_pop32_sta_off --out output/calibrated_kabsch/consistency_sta_off` at `bb93f57` (clean), 1 min 32 s wall. No sanity line (the STA-off config has no consistency key). Numbers from `kabsch_verdicts.csv`, `verdicts.csv`, `tau.csv` of that folder. Synthetic, TRACKING-ONLY.
- `prior_0` (reference hold only) against plain Kabsch, every family pooled (32 bodies). Median |error| (deg), ratio, p95 prior / Kabsch, wins; Kabsch flexion 0.80, varus 0.62:

  | row | flexion median | ratio | p95 | wins | varus median | ratio | p95 | wins | clear |
  |---|---|---|---|---|---|---|---|---|---|
  | A (residual) | 0.78 | 0.97 | 4.18 / 4.27 | 31 of 32 | 0.60 | 0.97 | 7.88 / 7.83 | 30 of 32 | no |
  | B (residual) | 0.76 | 0.95 | 4.14 / 4.27 | 31 of 32 | 0.60 | 0.97 | 7.71 / 7.83 | 24 of 32 | no |
  | A-spline | 0.43 | 0.53 | 2.58 / 4.27 | 26 of 32 | 0.97 | 1.56 | 7.53 / 7.83 | 10 of 32 | no |
  | A-untuned (CSV only) | 0.38 | 0.47 | 1.91 / 4.27 | 29 of 32 | 0.63 | 1.01 | 8.56 / 7.83 | 18 of 32 | no |

  With one extra hold every row beats Kabsch clearly (K = 1, ratio flexion / varus: A 0.10 / 0.21, B 0.10 / 0.20, A-spline 0.12 / 0.22, A-untuned 0.23 / 0.37; 31 or 32 of 32 bodies).
- Against holds only (`linear_rigid`, 8 bodies), median ratio flexion / varus: row A 0.95 / 1.00 (K = 0), 0.98 / 0.99, 0.97 / 1.02, 0.99 / 0.98, 0.97 / 0.98 (K = 1, 2, 3, 5); row B 0.91 / 0.97, 0.98 / 0.99, 0.95 / 1.01, 0.97 / 1.01, 0.98 / 1.02; no clear win, none clearly worse. A-spline as in the run before: 0.33 / 0.59 (K = 0, clear), then 0.95 / 0.85, 1.43 / 2.15, 1.38 / 2.65, 1.80 / 1.69.
- tau: row A 0.001 in folds 0 to 2 and 0.00316 in fold 3 (noise scale 10), so 3 of 4 at the lower grid edge; row B 0.001 to 0.01 (noise scale 17.8), 11 of 16 fold choices (4 folds x 4 families) at the lower edge; A-spline 3.16 in every fold (noise scale 0.0316, none at an edge, as before).
- Reading: without STA the residual rows fall back to holds only, as designed (the A-spline loss from K = 2 on is gone). The price is at K = 0: one tau, tuned on K = 1, 2, 3 where nearly exact holds leave nothing for a residual, is also used at K = 0, so `prior_0` of rows A and B is about holds only with the reference hold, about plain Kabsch (flexion ratio 0.97, 0.95). The SKEL skinning flexion pattern is still there and learnable without holds: the spline rows get about half the Kabsch flexion error from the reference hold alone (A-untuned 0.47, A-spline 0.53), as in the first STA-off run, at every consistency since no STA family makes it. In varus no row beats Kabsch at K = 0.

Sanity row with the residual rows (done, 2026-12-18): PASSED.
- Command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch consistency --dataset output/calibrated_kabsch/datasets/skel_pop32_c00 --dataset output/calibrated_kabsch/datasets/standin_pop64_c00 --out output/calibrated_kabsch/consistency_sanity` at `f81c363` (clean), 4 min 39 s wall. It prints `Sanity (linear_rigid, explicit consistency 0, no clear win): passed`; first clear win: never, for rows A, B and A-spline on both datasets. No other family has a clear win at consistency 0 (the `hysteresis` row B win of the runs before is gone).
- `linear_rigid`, median ratio prior + K / holds only with K, flexion / varus, all frames, (flexion wins, varus wins / bodies); one-off summary `<scratchpad>/diag/ratios.py` of `verdicts.csv`. Plain Kabsch median: SKEL 1.10 / 0.86 deg, stand-in 0.87 / 1.26 deg. Synthetic, ASSUMED amplitudes, TRACKING-ONLY:

  | dataset, row | K = 0 | K = 1 | K = 2 | K = 3 | K = 5 |
  |---|---|---|---|---|---|
  | skel c00, A | 0.84 / 1.30 (5, 5 / 8) | 0.95 / 1.00 (6, 4 / 8) | 0.95 / 1.00 (5, 4 / 8) | 0.94 / 1.01 (6, 3 / 8) | 0.97 / 0.99 (7, 3 / 8) |
  | skel c00, B | 0.96 / 0.98 (4, 6 / 8) | 0.92 / 1.00 (8, 6 / 8) | 0.94 / 1.00 (8, 3 / 8) | 0.94 / 1.02 (8, 3 / 8) | 0.97 / 1.01 (7, 4 / 8) |
  | skel c00, A-spline | 0.82 / 1.09 (5, 5 / 8) | 1.14 / 1.13 (2, 1 / 8) | 0.96 / 1.06 (3, 2 / 8) | 0.93 / 1.08 (6, 2 / 8) | 1.00 / 1.08 (2, 0 / 8) |
  | standin c00, A | 0.97 / 1.01 (8, 8 / 16) | 0.91 / 0.98 (15, 10 / 16) | 0.88 / 0.98 (16, 13 / 16) | 0.89 / 0.99 (15, 11 / 16) | 0.90 / 0.97 (15, 12 / 16) |
  | standin c00, B | 1.06 / 1.15 (7, 5 / 16) | 0.92 / 1.00 (12, 8 / 16) | 0.90 / 0.99 (15, 10 / 16) | 0.92 / 1.00 (16, 9 / 16) | 0.94 / 0.98 (15, 13 / 16) |
  | standin c00, A-spline | 0.90 / 1.00 (8, 10 / 16) | 1.06 / 1.23 (6, 5 / 16) | 0.97 / 1.02 (11, 8 / 16) | 0.98 / 1.00 (9, 10 / 16) | 1.00 / 1.00 (10, 8 / 16) |

  From K = 1 on, the residual rows are about holds only or a little better (flexion 0.88 to 0.97, varus 0.97 to 1.02); the A-spline overshoot of the untuned run before (SKEL K = 1: 1.48 / 1.59) is down to 1.14 / 1.13 with tau tuned. The SKEL row A varus ratio at K = 0 (1.30) is the reference-hold-only case, where holds only is a constant.
- tau (`tau.csv`): row A SKEL 1, 1, 3.16, 3.16 (noise scale 0.018, 0.018, 0.01, 0.018), stand-in 0.316 in all four folds (0.056); A-spline SKEL 1 (0.0032 to 0.0056), stand-in 0.316 (0.0056); row B `linear_rigid` SKEL 0.0316 to 0.1, stand-in 0.316 to 1. Grid edges: row A 0 of 8 fold choices, A-spline 0 of 8, row B 7 of 32 (4 families x 4 folds x 2 datasets; tau at an edge, never the noise scale).

Stopped here: the context passed half. Next, in this order: (1) step 6 on all six datasets (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch consistency`, defaults, into `output/calibrated_kabsch/consistency/`; about 4.6 min per SKEL plus stand-in pair, so about 14 min); (2) `python -m knee_viz consistency`, the error-vs-K figure (not written yet); (3) the 5-line reading, with the STA-off result (SKEL skinning gives a shared flexion pattern at every consistency; the residual rows fall back to holds only without STA, so their `prior_0` does not use it) and the tau values; then steps 7 and 8.

User decisions (2026-12-18, after the sanity row passed), recorded here and in MASTER_PLAN 5.5 before any new number:
a. My four choices of the residual decision are approved: tau scales the residual mean by sqrt(tau) and its covariance by tau; one residual prior per K; L at K = 0 is the constant through the reference hold, kept as it is; the explicit consistency comes from `configs/datasets/<name>.json`. Added check: each dataset's config hash (its config file, resolved as `generate` resolves it) must match the `config_hash` stored in its `dataset.json`, so the explicit consistency read from the file is the one the data was made with.
b. tau per K: rows A and B tune tau (and the noise scale) separately for each K, each with its own K-th residual prior. Reason (user): with one tau tuned on K = 1 to 3, the residual rows drop the SKEL skinning pattern at K = 0 (STA-off check: `prior_0` flexion ratio to Kabsch 0.97 for row A against 0.47 for A-untuned and 0.53 for A-spline). The test "tau = 0 is exactly holds only" must pass at every K. Then the STA-off check again, reporting K = 0.
Then step 7 first (a learning viewer, replacing the step 7 preview: SKEL mesh with skin and tattoo markers, femur and tibia for truth, Kabsch, holds only and row A prior plus holds; K selector, time slider, error panels, x1 / x10 error magnifier, median and worst body of row A at K = 2, the synthetic banner; `learning` writes predictions files, `knee_viz` reads only those), then step 6 on all six datasets, the error-vs-K figure and the 5-line reading (with: SKEL skinning gives a shared flexion pattern at every consistency, and the per-K tau result at K = 0), then step 8. A commit after each step.

My choices inside b (open to correction):
- Per K, the inner cross-validation is as before (the same inner folds, one inner fit per fold covering K = 0 to 5), but the objective is median |flexion| + median |varus| of prior + K holds at that K alone, and the noise scale per tau is the largest likelihood of the residuals of every hold to the line through the first K + 1 under the K-th prior. K = 0 is tuned on K = 0, so `prior_0` gets its own tau.
- The K tuned are the K of the run (0, 1, 2, 3, 5); the preview's curve K (3) is among them. A K without its own tau is refused, not given a default.
- A-spline keeps one tau tuned on K = 1, 2, 3 (it has one spline prior for every K, not one per K); A-untuned unchanged.
- `tau.csv` gets a `holds` column: the K of the tau (rows A and B), empty for A-spline. Grid-edge counts per row count every (fold, K) choice.
- The config hash check runs in the `consistency` command (it needs `sim`, which `learning` may not import): a dataset with a config file whose resolved hash differs from its `dataset.json` is refused before any fit. A dataset without a config file has no explicit consistency and no sanity line, as before, and is not checked. Today all six step 6 datasets and `skel_pop32_sta_off` match; `smoke` and `standin_pop64` do not (their labels changed in step 1 and they were not regenerated; not step 6 inputs).

Per-K tau, code (done, `42883b9`):
- `core/correction/residual.py`: `ResidualPrior.per_k` (K -> tau, noise scale), `scaled_per_k`, `strength(k)`; with `per_k` set, a K without one is refused. `posterior` gives holds only when the tau of its K is 0. `learning/prior_strength.py`: `tune_prior` split into `inner_pairs` (one inner fit per inner fold) and `grid_search`; `tune_prior_per_k` runs the grid search once per K on the shared inner fits, objective and likelihood at that K alone. `learning/consistency.py`: rows A and B tuned per K for the run's K plus the preview's curve K (3); `tau.csv` has `holds` (empty for A-spline); `table.md` shows tau per dataset, row and K across the folds (row B of the main family; all of row B in `tau.csv`); the grid-edge counts count every (fold, K) choice. CLI: `check_config_hash` refuses a dataset whose config file resolves to another hash than its `dataset.json`, before any fit.
- Tests: `test_residual.py` (tau = 0 is exactly holds only at K = 0 to 5; per K: tau 0 at one K gives holds only there and the other K their own strength, for each K; a K without a strength refused; likelihood refused at a tau-0 K). `test_consistency.py` (tau per K recorded for rows A and B, objective at that K; the spy covers both tuning functions; a config file that differs is refused by `check_config_hash` and the CLI, nothing written; the committed step 6 configs match their datasets).
- `make check-fast`: exit 0. ruff: all checks passed. calibrated_kabsch 1113 passed, 3 deselected (47.69 s); marker_tracking 154 (0.29 s); viz 112 passed, 1 deselected (13.42 s). `make regression`: 4 passed. Goldens: 5 passed.

STA-off check with tau per K (done, 2026-12-18):
- Command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch consistency --dataset output/calibrated_kabsch/datasets/skel_pop32_sta_off --out output/calibrated_kabsch/consistency_sta_off` at `42883b9` (clean), 2 min 18 s wall. Numbers from `kabsch_verdicts.csv`, `verdicts.csv` of that folder. Synthetic, TRACKING-ONLY.
- K = 0 (`prior_0`, reference hold only) against plain Kabsch, every family pooled (32 bodies). Kabsch median flexion 0.80, varus 0.62 deg; p95 4.27, 7.84 deg:

  | row | flexion median | ratio | p95 | wins | varus median | ratio | p95 | wins | clear |
  |---|---|---|---|---|---|---|---|---|---|
  | A (residual, tau per K) | 0.44 | 0.54 | 2.77 | 29 of 32 | 0.54 | 0.87 | 8.36 | 28 of 32 | flexion yes, varus no |
  | B (residual, tau per K) | 0.41 | 0.50 | 2.42 | 28 of 32 | 0.53 | 0.86 | 7.98 | 22 of 32 | flexion yes, varus no |
  | A-spline | 0.43 | 0.53 | 2.58 | 26 of 32 | 0.97 | 1.56 | 7.53 | 10 of 32 | flexion yes, varus no |
  | A-untuned (CSV only) | 0.38 | 0.47 | 1.91 | 29 of 32 | 0.63 | 1.01 | 8.56 | 18 of 32 | flexion yes, varus no |

  With one tau (run before): row A 0.78 (ratio 0.97), row B 0.76 (0.95). With tau per K the residual rows keep the SKEL skinning flexion pattern at K = 0, as A-spline and A-untuned do. In varus row A is a little better than Kabsch in median (0.87, 28 of 32) but its p95 is larger (8.36 vs 7.84), so not clear.
- K = 1 against Kabsch: row A 0.10 / 0.21, row B 0.10 / 0.20 (32 of 32 in both), as before.
- Against holds only (`linear_rigid`, 8 bodies), median ratio flexion / varus: row A 0.53 / 0.91 (K = 0, 8 and 8 of 8 bodies, not clear: varus above 0.8), 0.98 / 0.99, 0.96 / 1.03, 0.98 / 0.98, 0.97 / 0.99 (K = 1, 2, 3, 5); row B 0.56 / 0.77 (K = 0, 8 and 5 of 8, not clear: wins), then 0.95 to 0.99 / 0.98 to 1.03. From K = 1 on the residual rows still fall back to holds only.
- tau: row A at K = 0 0.316 in all four folds; at K >= 1 0.001 to 0.01. Row B `linear_rigid` at K = 0 0.316, 1, 1, 1. Grid edges: row A tau 13 of 20 choices (the lower edge, K >= 1: without STA there is no residual to learn), noise scale 4 of 20; row B tau 32 of 80, noise 16 of 80; A-spline 0 of 4.

Step 7, learning viewer (done, 2026-12-18; replaces the step 7 preview, user):
- `learning/predictions.py`: every body of the dataset tested in its fold (`consistency.fold_split`, 4 folds) with that fold's row A prior (residual, all families, tau and noise scale per K by inner cross-validation over the fold's train bodies). Per body `<body>.npz` (per motion: frames, true and first-pass flexion, true femur and tibia, observed markers with NaN where missing, and per method `kabsch`, `holds_only_<K>`, `prior_A_<K>` for K = 0 to 3: femur and tibia poses, `OUT_OF_FLEX_BAND` flags, flexion and varus error) and `<body>.json` (dataset, `config_hash`, fold, family, mix, holds with rank and nominal, true and first-pass flexion, methods with K, holds used and band, marker segments, `T_world_cam`, tattoo vertices, row A tau per K); `ranking.csv`; `predictions.json`. `consistency.py` gives it `load_fold_data`, `row_a_prior`, `tune_holds` (the step 6 numbers do not change: same fits and tuning, only moved).
- Body choice (my choice, open to correction): improvement = holds only minus row A median |flexion error| per body at K = 2, frames of every motion pooled (as the per-body medians of step 6), over all 32 bodies of every family. Rank 1 is the largest improvement; median body at rank (n + 1) // 2, worst at rank n.
- `sim/body_view.py`: the leg mesh is made again as `generate.body_shards` made the shard (population body, layout from the holds motion, the motion's 6-DOF npz, the mix's skin families from the body seed); the re-made tattoo centres must equal the shard's `true_points` (tolerance 1e-6 m). Kept: the skin vertices labelled femur or tibia of the side and their faces, the femur and tibia bone meshes in their true frame at frame 0. Files `mesh/<body>__<motion>.npz` and `.json`.
- `python -m calibrated_kabsch learning --dataset <folder> [--out] [--motion exam] [--holds 0 1 2 3]`: checks the config hash, writes the predictions, then the meshes of the median and the worst body; default `output/calibrated_kabsch/learning/<dataset>/`. `python -m knee_viz learning --dataset <folder> --out <page.html> [--files] [--motion] [--saved]` runs it as its own process, then writes one offline page (`viewers/learning.py`, `templates/learning.html`) from those files only; it refuses files whose config hashes differ. knee_viz imports `calibrated_kabsch.core` (se3 for the magnifier) and nothing from `learning`.
- Page: banner "SYNTHETIC · ASSUMED amplitudes · TRACKING-ONLY (oracle calibration, simulator holds) · not for clinical use"; the leg skin with its artefacts (semi-transparent) and the observed tattoo markers; femur and tibia for truth (grey), plain Kabsch (orange), holds only (blue), prior + holds row A (green), legend with show/hide; median / worst body buttons; K 0 to 3; play, time slider, speed; panels: true flexion with the holds used at this K dashed, flexion and varus error over time for the three methods with ticks at frames within 2 deg of a hold used; error magnifier x1 / x10 on each estimate's bone pose (B_true exp(m log(inv(B_true) B_est))), labelled on the scene, never applied to the panels or the table; body rank, family, fold, the holds used and row A's tau at this K. The address can set the start state (`#body=worst&k=1&mag=10&frame=70`).
- Command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m knee_viz learning --dataset output/calibrated_kabsch/datasets/skel_pop32_c09 --out outputs/viz/learning_c09.html` at `286bd0e` (clean), 53.6 s wall. Page 4.0 MB, `outputs/viz/learning_c09.html` (`outputs/` is now in `.gitignore`). Mesh check: the largest difference between re-made and shard tattoo centres is 0.0 m for both bodies; 438 leg skin vertices (`skel_008`, one-off check before).
- Bodies (`ranking.csv`; synthetic, ASSUMED amplitudes, ASSUMED population consistency 0.9, TRACKING-ONLY): median `skel_001` (`nonlinear_flexion`), rank 16 of 32, median |flexion error| at K = 2 holds only 0.21, row A 0.21 deg; worst `skel_005` (`nonlinear_flexion`), rank 32 of 32, holds only 0.52, row A 0.57 deg. The best body, `skel_026` (`hip_driven`), gains 0.11 deg (0.35 to 0.24). Improvement over holds only at K = 2 ranges from +0.11 to -0.05 deg: on `skel_pop32_c09` row A is about holds only per body, which the step 6 table will state with its verdicts.
- Checked by eye in headless Chrome (screenshots, not committed): both bodies, K = 1 and 2, x1 and x10; at x10 the Kabsch tibia of `skel_005` (varus error -7.2 deg at frame 70) moves clearly away from the overlapping holds-only and row A bones.
- Tests: `tests/learning/test_predictions.py` (4: every body, every method and K, holds in order, flags, folds; ranking sorted and its improvement; the median rank rule; K = 2 required), `tests/sim/test_body_view.py` (2: re-made mesh equals the shard, the leg crop and bone meshes; another config or an unknown shard refused), `viz/tests/viewers/test_learning.py` (3, the smoke test, no golden: the page builds offline from the files of a tiny stand-in run, all four methods for every K with x1 and x10, the banner words, the printed body ids, ranks, path and open command; the magnifier scales the deviation from truth by 10 and keeps NaN frames; files of another config refused). `test_page.py`: five templates.
- `make check-fast` (at the commit): ruff all checks passed; calibrated_kabsch 1125 passed, 3 deselected (54.10 s); marker_tracking 154 (0.28 s); viz 118 passed, 1 deselected (19.67 s). `make regression`: 4 passed. Goldens: 5 passed.

Stopped here: the context passed half. Next, in this order: (1) step 6 on all six datasets (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch consistency`, defaults, into `output/calibrated_kabsch/consistency/`; it includes the consistency 0 sanity row with tau per K, stop and report if it fails; expect about 20 min); (2) `python -m knee_viz consistency`, the error-vs-K figure (not written yet); (3) the 5-line reading (with: SKEL skinning gives a shared flexion pattern at every consistency; tau per K keeps it at K = 0, STA-off row A `prior_0` flexion 0.44 vs Kabsch 0.80 deg); (4) step 8: CI time. For step 8: the tiny consistency and predictions fixtures run about 2x faster with `OMP_NUM_THREADS=1` (5.2 s against 12 s for the predictions fixture, at 15x less CPU), so setting it for the test runs is the first candidate.

User decisions (2026-12-18, after step 7), recorded here and in MASTER_PLAN 5.5 before any new number:
- Approved: the step 7 choices (ranking at K = 2 over all bodies of every family, rank (n + 1) // 2 as the median, so 16 of 32), A-spline keeps one tau tuned on K = 1 to 3, one thread in the tests (step 8).
a. New row "oracle floor", label CALIB_ORACLE, never a result: per test body, the best curve over flexion fitted to that body's own true targets y on its test motions, the same spline basis as the prior, no holds limit. It is the lowest error any flexion-based correction could reach. Reason (user): at c = 0.9 and K = 2 row A equals holds only (0.21 deg on the median body), and the table must show whether any room is left.
b. New column "holds saved": for rows A and B at K = 0 and K = 1, per dataset, the smallest K at which holds only reaches the same median flexion error; "> 5" if it never does within K = 5.
c. Viewer: `--rank-k` (default 2), printed on the page, so the ranking K is always visible.
Then step 6 on all six datasets (sanity row first, stop if it fails) with the oracle floor row and the holds saved column; `python -m knee_viz consistency` with the oracle floor as a dashed line; the 5-line reading (SKEL skinning gives a shared flexion pattern at every consistency; K = 0 with tau per K; where along K the gain over holds only sits; how close holds only gets to the oracle floor; holds saved); step 8 (CI time, one thread in the tests, slow marks, `test_consistency.py`). A commit after each step.

My choices inside a to c (open to correction):
- Oracle floor fit: per segment and component, `fit_population.ridge_fit` on the body's usable frames of its motion shards (the holds shard left out; `preview.ok_rows`), regressed on the first-pass flexion, `FlexionBasis()` and `RIDGE` (1.0) as the prior's per-body curves. Applied as every correction is, K @ se3_exp(curve at the first-pass flexion), to the same frames it was fitted on (in-sample by design: a floor, not a result). Band: the flexion range of those frames, so it never flags. Method `oracle_floor`, row '' and K 0 in the tables (it does not depend on K, like plain Kabsch); every table and figure that shows it says CALIB_ORACLE. It is never in a verdict.
- Holds saved: the K of the run (0, 1, 2, 3, 5), so K = 4 is not tested; "reaches" means holds only's pooled median |flexion error| (all frames, as the table) at most the row's. Shown as the K it needs and the holds saved (that K minus the row's K), per dataset and family, in `holds_saved.csv` and `table.md` (main family first).
- `--rank-k` on both `learning` commands; it must be one of the K computed (0 to 3); the page states "bodies ranked at K = <k>" next to the body buttons.

Oracle floor, holds saved, `--rank-k`, code (done, 2026-12-18):
- `learning/oracle_floor.py`: `oracle_floor(targets)` per body as decided above (CALIB_ORACLE label in the model). `learning/consistency.py`: `oracle_rows` adds method `oracle_floor` (row '', K 0, never flagged) for every test body; it is in `errors.csv`, `per_body.csv`, `table.csv` and the `table.md` tables (last line of each, "oracle floor (CALIB_ORACLE, never a result)"), never in a verdict. `holds_saved_rows` writes `holds_saved.csv` (rows A and B, K = 0 and 1, per dataset and family: the row's median |flexion error|, the smallest K of the run at which holds only reaches it or "> largest K", the holds saved) and a `## Holds saved` section of `table.md`, main family first.
- `--rank-k` (default 2) on `python -m calibrated_kabsch learning` and `python -m knee_viz learning`; `predictions.write_predictions(..., rank_holds)` refuses a K it did not compute; `knee_viz learning --saved` refuses files ranked at another K. The page says "bodies ranked at K = <k> (row A against holds only, median |flexion error|)" next to the body buttons, and the CLI prints "rank r of n at K = k". `outputs/viz/learning_c09.html` rebuilt from the saved files (`--saved`, same bodies: `skel_001` rank 16, `skel_005` rank 32 of 32 at K = 2).
- Tests: `tests/learning/test_oracle_floor.py` (2: a curve in the basis recovered, the holds shard never used, no frame flagged; unusable frames left out, too few refused). `test_consistency.py` (+2: the oracle row covers every tested frame, is never flagged nor in a verdict, its flexion median is below plain Kabsch on the tiny run, `table.md` labels it; holds saved on a hand-made table: the smallest K, "> 5", at most counts as reaching, missing rows left out; the method set includes the oracle row). `test_predictions.py` (+1: `rank_holds` not computed refused, the ranking at K = 1). viz `test_learning.py` (the page says the ranking K; `--saved` with another `--rank-k` refused).
- `make check-fast`: exit 0. ruff: all checks passed. calibrated_kabsch 1133 passed, 3 deselected (88.69 s); marker_tracking 154 (1.15 s); viz 118 passed, 1 deselected (56.49 s). `make regression`: 4 passed. Goldens: 5 passed. The times are not the suite's: the machine was busy (`sysctl vm.loadavg` 3.5 after the run; regression took 6.2 s instead of 1.7 s).

Stopped here: the context passed half (it was already past half when the user's decisions arrived, so only this step ran). Next, in this order: (1) step 6 on all six datasets with the oracle floor row and holds saved (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch consistency`, defaults, into `output/calibrated_kabsch/consistency/`; it starts with the consistency 0 sanity row, stop and report if it fails; about 20 min); (2) `python -m knee_viz consistency`, the error-vs-K figure with the oracle floor as a dashed line (not written yet); (3) the 5-line reading (SKEL skinning shared flexion pattern at every consistency; K = 0 with tau per K; where along K the gain over holds only sits; how close holds only gets to the oracle floor; holds saved); (4) step 8 (CI time, one thread in the tests, slow marks, `test_consistency.py`).

User decision (2026-12-18, before the full step 6 run), recorded here and in MASTER_PLAN 5.5 before any new number:
- Approved: oracle ridge 1.0; the oracle at K 0 in the tables and as one dashed line across all K in the figure; "reaches" = holds only's median at or below the row's.
- K = 4 added to the K grid (K = 0, 1, 2, 3, 4, 5; extra holds in the fixed order 90, 30, 60, 110, 15 deg, so K = 4 adds 110 deg), so holds saved is one exact number at every K up to 5. Default of `consistency.HOLDS`; the tuned K (rows A and B, tau per K) follow the run's K, so K = 4 gets its own tau.
- Code: `consistency.HOLDS = (0, 1, 2, 3, 4, 5)` (`8ecc830`). `make check-fast` exit 0 (calibrated_kabsch 1133 passed, 3 deselected, 216.24 s on this Mac: on battery, another app on one core, so not the suite's time; marker_tracking 154; viz 118 passed, 1 deselected).

Step 6 on all six datasets (done, 2026-12-18). Synthetic, ASSUMED amplitudes, ASSUMED population consistency, TRACKING-ONLY; the oracle floor is CALIB_ORACLE, never a result.
- Commands at `8ecc830` (clean), each with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, run side by side: the sanity pair `.venv/bin/python -m calibrated_kabsch consistency --dataset output/calibrated_kabsch/datasets/skel_pop32_c00 --dataset output/calibrated_kabsch/datasets/standin_pop64_c00 --out output/calibrated_kabsch/consistency_sanity` (28.6 min wall, log `outputs/logs/step6_sanity.log`) and the full run `.venv/bin/python -m calibrated_kabsch consistency` (defaults, six datasets, K = 0 to 5, into `output/calibrated_kabsch/consistency/`; 46.2 min wall, log `outputs/logs/step6_full.log`). The Mac was on battery with another app on one core: about 4x the 20 min expected.
- Sanity row (linear_rigid, explicit consistency 0, no clear win): passed in both runs. The c00 numbers of the two runs agree (SKEL c00 holds only K = 1 flexion 0.28 / 1.67, oracle 0.33 / 1.25).
- First clear win (linear_rigid, every K, flexion and varus): row A never (SKEL and stand-in); row B (same family, upper bound) SKEL consistency 0.5, K = 0; stand-in never; A-spline never.
- Main table, linear_rigid, flexion median |error| (deg), all frames, from `table.md`:

  | method | skel c00 | skel c05 | skel c09 | standin c00 | standin c05 | standin c09 |
  |---|---|---|---|---|---|---|
  | plain Kabsch | 1.10 | 1.14 | 0.90 | 0.87 | 0.76 | 0.87 |
  | holds only, K = 0 | 1.09 | 1.11 | 0.89 | 0.87 | 0.76 | 0.87 |
  | row A, K = 0 | 1.06 | 0.82 | 0.50 | 0.87 | 0.73 | 0.51 |
  | A-spline, K = 0 | 0.89 | 0.66 | 0.45 | 0.78 | 0.66 | 0.38 |
  | holds only, K = 1 | 0.28 | 0.28 | 0.27 | 0.27 | 0.25 | 0.23 |
  | row A, K = 1 | 0.27 | 0.28 | 0.27 | 0.25 | 0.24 | 0.22 |
  | holds only, K = 5 | 0.26 | 0.26 | 0.24 | 0.28 | 0.23 | 0.21 |
  | row A, K = 5 | 0.25 | 0.25 | 0.23 | 0.27 | 0.23 | 0.21 |
  | oracle floor (CALIB_ORACLE) | 0.33 | 0.29 | 0.27 | 0.29 | 0.23 | 0.20 |

  Varus at K = 0, row A against holds only: 0.90 / 0.83, 1.03 / 1.20, 1.30 / 1.19 (SKEL c00, c05, c09), 1.27 / 1.26, 1.02 / 0.94, 0.87 / 0.71 (stand-in); from K = 1 on row A is within 0.02 deg of holds only in varus.
- Oracle floor: below holds only in p95 everywhere (flexion, SKEL c00 1.25 against 1.59 for holds only at K = 5; varus 2.91 against 4.37), but not in the median: SKEL c00 0.33 against 0.26 (flexion), 0.53 against 0.33 (varus). It is a least-squares fit in se(3) log coordinates, so it is a floor for the squared pose error, not for the median |angle error|. Recorded, no change (the definition is the user's).
- Holds saved (`holds_saved.csv`, linear_rigid, flexion): row A at K = 0 saves 1 hold at all six datasets, row B too: prior only lies between holds only at K = 0 and at K = 1, so 1 is a ceiling, not a whole hold. At K = 1: row A 1, 0, 1 (SKEL c00, c05, c09), "> 5", 2, 2 (stand-in); row B "> 5" at five datasets, 1 at SKEL c09. From K = 1 on holds only is flat (0.26 to 0.28 deg, SKEL c00), so these counts turn on 0.01 to 0.03 deg. All families: row A K = 0 needs 0 / 1 in 4 / 20 of 24 dataset-family pairs; row A K = 1 needs 1 / 2 / 3 / "> 5" in 7 / 5 / 5 / 7.
- Grid edges (every fold and K): row A tau 9, noise scale 21 of 144; row B tau 109, noise 39 of 576; A-spline 0 and 1 of 24.

Step 6 figure, `python -m knee_viz consistency` (done, 2026-12-18):
- `viz/knee_viz/plots/consistency.py`: `error_vs_k_<family>.png` per test family (main family first) in the results folder, drawn from `table.csv` and `consistency.json` only. Rows flexion and varus, columns SKEL and stand-in (named "CI and no-licence fallback"); one line per consistency level, one step of a single blue ramp per level (steps 250 to 700 of the dataviz reference palette, set by the level's value, never its rank; the palette validator was not run: no node on this Mac); row A prior + K holds solid, holds only dotted on top with hollow markers (where equal they show as rings on the solid line), the oracle floor dashed, one line per level across all K. Header: the run's label, what the values are, the hold order, the CALIB_ORACLE note (least squares, so not a floor for the median), the source command and commit. Plain Kabsch left out (in `table.md`): it would set the scale.
- `python -m knee_viz consistency [<results folder>]` (default `output/calibrated_kabsch/consistency`): draws only, refuses a folder without `consistency.json` or without oracle rows; the 46 min computation stays its own command.
- Command: `.venv/bin/python -m knee_viz consistency` at `f3e9523` + this step's code, 1.4 s; wrote the four PNGs into `output/calibrated_kabsch/consistency/`. Checked by eye (linear_rigid): labels readable, no overlaps; the flat holds-only and row A lines from K = 1 on and the K = 0 spread by consistency are visible.
- Tests: `viz/tests/plots/test_consistency.py` (5: one PNG per family with the labels; the oracle one dashed line per level from the first to the last K at its table value in its level's colour, nine lines per panel, the solid lines row A only; colour by value; refused without results, without oracle rows, an unknown family; the CLI draws the saved results).
- ruff check and format: passed. `pytest -q -m "not slow" viz/tests` (one thread): 125 passed, 1 deselected (20.26 s).

Step 6 reading (5 lines; linear_rigid, flexion and varus median |error| in deg, all frames, from `output/calibrated_kabsch/consistency/table.md` and `holds_saved.csv` of the full run above; synthetic, ASSUMED amplitudes and consistency, TRACKING-ONLY):
1. SKEL skinning gives every body a shared flexion pattern at every consistency, 0 included: without STA, row A prior only had 0.44 against Kabsch 0.80 (STA-off check above), and at c00 the spline prior alone (A-spline, K = 0) has 0.89 against holds only 1.09 (the stand-in has some shared pattern too: 0.78 against 0.87).
2. K = 0 with tau per K: row A prior only lowers flexion as consistency rises (SKEL 1.06, 0.82, 0.50 against holds only 1.09, 1.11, 0.89 at c00, c05, c09; stand-in 0.87, 0.73, 0.51 against 0.87, 0.76, 0.87), but not varus (SKEL c09 1.30 against 1.19, stand-in c09 0.87 against 0.71), so row A never wins by the clear margin; row B (same family, upper bound) first does at SKEL c05, K = 0 (flexion 0.80 / 6.75 against 1.11 / 7.80, median / p95).
3. The gain sits at K = 0 only: from one extra hold (90 deg) on, row A is within 0.03 deg of holds only in flexion and 0.02 deg in varus at every consistency, for SKEL and stand-in bodies alike (SKEL c09, K = 1: 0.27 against 0.27); body type does not change the answer.
4. In the median, holds only from K = 1 on already reaches the oracle floor (SKEL c09 K = 2: 0.24 against 0.27; stand-in c09: 0.22 against 0.20); the room left is in the tail (p95 flexion SKEL c00 1.59 for holds only at K = 5 against 1.25, c09 1.15 against 1.06; varus SKEL c09 4.14 against 2.76), as the oracle is a least-squares fit, a floor for the squared pose error, not for the median.
5. Holds saved: row A prior only saves at most one hold (holds only needs K = 1 at all six datasets; at SKEL c09 prior only gives (0.89 - 0.50) / (0.89 - 0.27) = 63 % of the first hold's gain, rounded table values); at K = 1 the count (0 to 2, or "> 5") turns on 0.01 to 0.03 deg along a flat holds-only curve, so the prior saves no hold once one extra hold is taken.

Stopped here: the context passed half, so step 8 did not start. Next: step 8 (CI time), then the M8c close (`make check`, `make regression`, goldens, status DONE). Prepared for step 8:
- One thread is already set for the test targets in the `Makefile` (`TEST_ENV`) and in `.github/workflows/ci.yml` (env); a plain `pytest` call does not get it (candidate: the root `conftest.py`, before numpy loads).
- CI now prints per-test durations (`bc89f7d`: `--durations=40` for calibrated_kabsch, `--durations=20` for viz). Run 50336371481 (push, `bc89f7d`, ubuntu-latest, one thread): calibrated_kabsch fast 1123 passed, 10 skipped, 3 deselected in 94.27 s; marker_tracking 154 in 0.43 s; viz 118 passed, 1 deselected in 37.63 s. Largest: `learning/test_consistency.py` 25.8 s (fixture setup 13.37 s, `test_cli_prints_the_sanity_row` 6.25 s and `test_tau_never_sees_the_test_bodies` 6.14 s, each its own run), `learning/test_predictions.py` setup 10.25 s, viz `viewers/test_learning.py` setup 10.91 s, `sim/test_skel6dof_scripts.py` 7.6 s, viz `test_report.py` 7.0 s. With K = 4 added the consistency fixtures will take longer unless they pass their own `ks`.
- A flaky CI failure (run 50300873115, pull_request, and run 50294021128): `learning/test_preview.py::test_out_of_band_frames_are_flagged_and_summarised_both_ways`, `holds_only_0`, frame 0. The band at K = 0 is one point ([reference, reference]) and the test re-checks the flags on `errors.csv` read with pandas' default float parser, which is not round-trip exact; a 1-ulp change at the reference frame flips the flag. Candidate fix (test only): `read_csv(..., float_precision='round_trip')`. Not yet tried.

User decisions (2026-12-18, after the step 6 reading), recorded here and in MASTER_PLAN 5.5 before any new number:
a. Tau per DOF and per K for rows A and B: each of the 6 DOFs gets its own tau, tuned by the same inner cross-validation. Reason (user): at K = 0 on SKEL c05 and c09, row A improves flexion but worsens varus (1.03 and 1.30 against holds only), so one tau per K cannot serve both. The test "tau = 0 is holds only" must pass per DOF.
b. The oracle floor stays least squares. Every table gets an RMSE column; the comparison against the oracle is on RMSE and p95, not the median.
c. Holds saved at K = 0: also the fraction of the first hold's gain, (holds only K0 - row) / (holds only K0 - holds only K1), next to the integer count.
Steps (user): (1) compact tables per family from the existing `table.md` (SKEL c00 and c09, flexion and varus median / p95, holds only, rows A and B, oracle floor, K = 0 to 3), committed as a file, and 3 lines; (2) a to c, then step 6 on the three SKEL datasets only (the c00 sanity row first, stop if it fails), the consistency figure again; (3) a 5-line reading (per-DOF tau at K = 0: does varus stop getting worse; the per-family gains along K; the fraction of a hold saved); (4) step 8. A commit after each step.

My choices inside a to c (open to correction):
- DOF d is se(3) component d of the residual of both segments: rx flexion, ry varus, rz internal rotation, tx lateral shift, ty anterior drawer, tz distraction. The twist is the right-multiplied correction in the bone's own anatomical frame (B_true = K se3_exp(y)), so component d moves clinical DOF d to first order; the joint angles couple them at second order.
- Scaling per DOF: a residual draw with component d times sqrt(tau_d): mean_d x sqrt(tau_d), covariance block (i, j) x sqrt(tau_i tau_j), noise (i, j) x sqrt(s_i s_j). Six equal values give today's scaling exactly. The test: tau_d = 0 makes component d of the corrected curve equal holds only's, for both segments and every K from 0 to 5, while the other components keep their residual; all six 0 is holds only exactly (as before).
- Tuning per K and DOF, one grid pass: the same inner fits and TAU_GRID, each tau with its noise scale (largest likelihood of the residuals, as now) and the pooled median |error| of all six DOFs; tau_d is the grid value with the lowest median |error| of DOF d (the first on a tie), s_d its noise scale. The assembled six-tau prior gets one more inner evaluation, recorded next to the uniform choice (objective flexion + varus), not used to choose. A-spline keeps one tau tuned on K = 1 to 3, A-untuned unchanged.
- `tau.csv`: one line per fold, row, family, K and DOF (`dof` empty for A-spline); grid-edge counts per (fold, K, DOF). `table.md` shows the flexion and varus tau per K; all six are in `tau.csv`.
- RMSE: sqrt(mean of squared |error|) over the same frames as median and p95 (all frames; flagged excluded), in `table.csv` (`rmse_abs`, `rmse_abs_in_band`) and in every error cell of `table.md` (median / p95 / RMSE). The clear margin (median and p95 against holds only) and holds saved (median flexion) keep their definitions. The figure plots RMSE, the oracle dashed at its RMSE.
- The fraction: unrounded median flexion (all frames), rows A and B at K = 0, per dataset and family, in `holds_saved.csv` (`fraction_of_first_hold`) and as a percent next to the count in `table.md`; negative when the row is worse than holds only at K = 0; empty for the K = 1 rows.
- Rerun into `output/calibrated_kabsch/consistency_dof/` (the six-dataset run stays as the step 1 source); the c00 sanity run (`consistency_dof_sanity`) side by side, the full run stopped if the sanity row fails.

Step 1, compact tables per family (done, 2026-12-18): `docs/plan/M8C_FAMILY_TABLES.md`, extracted from `output/calibrated_kabsch/consistency/table.md` (the `8ecc830` run, nothing recomputed) by `.venv/bin/python scripts/family_tables.py output/calibrated_kabsch/consistency/table.md --dataset skel_pop32_c00 --dataset skel_pop32_c09 --max-k 3` (new reader script, reused for step 3). The test families are the four skin families; `nonuniform` and `press` are in every mix, so they have no table of their own. Reading (3 lines, in the file): from K = 1 on, row A gains more than 0.03 deg only in hysteresis at c00 (flexion 0.46 against 0.50 median); row B once, nonlinear_flexion c09 at K = 1 (varus 0.50 / 2.55 against 1.28 / 3.43), gone by K = 2; every family has a p95 gap to the oracle floor at K = 3, largest in hip_driven varus (5.12 / 5.53 against 3.21 / 3.61, c00 / c09), smallest in hysteresis.

Step 2, tau per DOF, RMSE, fraction of a hold, code (done, `3f71173`):
- `core/correction/residual.py`: a tau and a noise scale may be 6 values, one per twist component (`as_strength`); `ResidualPrior.model` scales component d of a residual draw by sqrt(tau_d) (mean, covariance blocks sqrt(tau_i tau_j), noise sqrt(s_i s_j)); the scalar path keeps its exact arithmetic; holds only when every tau is 0. `learning/prior_strength.py`: `TuningBody` keeps the true values of all six DOFs; `grid_search(per_dof=True)` pools each DOF's median at every tau of the same grid pass and picks tau_d, s_d per DOF (`per_dof_choice`), then evaluates the assembled prior once (`objective`, `median_assembled`), next to the single choice (`tau_uniform`, `objective_uniform`). The objective of A-spline and of the single choice is computed as before (same sums). `learning/consistency.py`: rows A and B tuned per K and DOF (labels "tau per K and DOF"); `table.csv` and `verdicts.csv` get `rmse_abs` (and `rmse_abs_in_band`, `reference_rmse_abs`); every `table.md` cell is median / p95 / RMSE and every verdict table has RMSE columns; `holds_saved.csv` gets `rmse_abs` and `fraction_of_first_hold` (K = 0 rows); `tau.csv` one line per DOF for rows A and B (`dof`, `median`, `median_assembled`, `objective_uniform`, `tau_uniform`); the `table.md` tau section shows flexion and varus per K. CLI prints tau A and B per K as flexion/varus. Viewer: row A tau per DOF in the hold line. `knee_viz consistency`: plots RMSE (`STAT`), refuses results without `rmse_abs`, draws SKEL-only results in one column.
- Tests: `test_residual.py` (+37: tau_d = 0 is holds only's component d exactly for each of the 6 DOFs at K = 0 to 5, scalar and per K, the other components keep a residual; all six 0 is holds only; per-component scaling; six equal values equal the scalar within 1e-12; wrong shapes, negatives and the all-zero likelihood refused). `test_consistency.py` (per-DOF tau lines and records, each DOF's choice is its grid argmin; holds saved fraction, negative when worse, RMSE; RMSE in `table_rows` with NaN and flagged frames; `table.md` words). viz `test_consistency.py` (RMSE label, refused without `rmse_abs`, SKEL-only one column).
- `make check-fast`: exit 0; ruff all checks passed; calibrated_kabsch 1172 passed, 3 deselected (56.07 s); marker_tracking 154; viz 126 passed, 1 deselected (20.54 s). `make regression`: 4 passed.

Step 2, rerun on the three SKEL datasets (done, 2026-12-18). Synthetic, ASSUMED amplitudes, ASSUMED population consistency, TRACKING-ONLY; the oracle floor is CALIB_ORACLE, never a result.
- Commands at `3f71173` (clean), each with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, side by side, on battery: the sanity run `.venv/bin/python -m calibrated_kabsch consistency --dataset output/calibrated_kabsch/datasets/skel_pop32_c00 --out output/calibrated_kabsch/consistency_dof_sanity` (about 4 min, log `outputs/logs/step2_dof_sanity.log`) and `... consistency --dataset .../skel_pop32_c00 --dataset .../skel_pop32_c05 --dataset .../skel_pop32_c09 --out output/calibrated_kabsch/consistency_dof` (11.2 min wall, log `outputs/logs/step2_dof_full.log`).
- Sanity row (linear_rigid, explicit consistency 0, no clear win): passed in both runs; their c00 rows of `table.csv` are equal (256 rows, `DataFrame.equals`). First clear win (linear_rigid, SKEL): row A never, row B consistency 0.5 at K = 0, A-spline never (as before). Grid edges (every fold, K and DOF): row A tau 37, noise scale 54 of 432; row B 353 and 139 of 1728; A-spline 0 and 1 of 12.
- linear_rigid, K = 0, median / p95 / RMSE of |error| (deg), from `table.csv`; one tau per K (step 6, median) for comparison:

  | | holds only | row A, tau per DOF | row A, one tau per K (median) | oracle floor (CALIB_ORACLE) |
  |---|---|---|---|---|
  | flexion c00 | 1.09 / 9.15 / 3.46 | 0.95 / 7.20 / 2.86 | 1.06 | 0.33 / 1.25 / 0.65 |
  | flexion c05 | 1.11 / 7.80 / 3.05 | 0.76 / 5.69 / 2.30 | 0.82 | 0.29 / 1.17 / 0.59 |
  | flexion c09 | 0.89 / 5.28 / 2.50 | 0.43 / 2.94 / 1.42 | 0.50 | 0.27 / 1.06 / 0.54 |
  | varus c00 | 0.83 / 8.11 / 3.29 | 0.77 / 8.32 / 3.27 | 0.90 | 0.53 / 2.91 / 1.41 |
  | varus c05 | 1.20 / 9.50 / 3.64 | 0.92 / 7.99 / 3.20 | 1.03 | 0.51 / 2.64 / 1.43 |
  | varus c09 | 1.19 / 9.94 / 4.13 | 1.23 / 10.42 / 4.16 | 1.30 | 0.53 / 2.76 / 1.47 |

- tau (row A, K = 0, four folds, `tau.csv`): flexion 1, 1, 0.316, 1 (c00), 1, 1, 0.316, 1 (c05), 1, 1, 1, 1 (c09); varus 0.316, 0.1, 0.316, 0.316 (c00), 1, 3.16, 3.16, 0.316 (c05), 0.1, 0.001, 0.001, 0.003 (c09). Inner objective (flexion + varus median, mean over folds and datasets), assembled against the single choice: K = 0 2.197 against 2.210; K = 1 to 5 within 0.004.
- Figure: `.venv/bin/python -m knee_viz consistency output/calibrated_kabsch/consistency_dof` (RMSE, the oracle dashed at its RMSE), four PNGs in that folder; linear_rigid checked by eye: one SKEL column, readable. Per-family compact tables of this run: second part of `docs/plan/M8C_FAMILY_TABLES.md`.
- Open issue: the figure header and `table.md` label say "SKEL and stand-in bodies" (the module's fixed `LABEL`), also for this SKEL-only run; the dataset lines below it are right.

Step 3 reading (5 lines; SKEL c00, c05, c09; median / p95 / RMSE of |error| in deg, all frames, from `output/calibrated_kabsch/consistency_dof/table.csv`, `tau.csv` and `holds_saved.csv`; synthetic, ASSUMED amplitudes and consistency, TRACKING-ONLY):
1. Per-DOF tau at K = 0, linear_rigid row A against holds only: varus is no longer worse in the median at c00 and c05 (0.77 against 0.83, 0.92 against 1.20; one tau per K: 0.90, 1.03) but still is at c09 (1.23 / 10.42 / 4.16 against 1.19 / 9.94 / 4.13; one tau per K 1.30), while flexion gains more (0.95, 0.76, 0.43 against holds only 1.09, 1.11, 0.89; one tau per K 1.06, 0.82, 0.50).
2. Why varus stays worse at c09: its tau falls to 0.001 to 0.1 in all four folds (the varus component is nearly holds only), yet in the inner cross-validation the assembled prior's varus median (1.74 to 2.05) is above the varus-only choice (1.61 to 1.95): the flexion residual (tau 1) moves the knee varus angle through the joint-angle coupling, so a per-component tau cannot fully isolate varus. Over all four families at K = 0, row A's varus median is above holds only in 5 of 12 dataset-family pairs (largest nonlinear_flexion c05, 4.23 against 3.35).
3. Gains along K: from K = 1 on row A is within 0.05 deg of holds only in median and RMSE in every family and consistency (largest: hysteresis flexion median -0.04 at c00, K = 1 to 3); row B gains clearly only in nonlinear_flexion varus at K = 1 (c05 -0.51 median / -0.46 RMSE, c09 -0.81 / -0.78), gone by K = 2, and in hysteresis varus it trades a worse median (+0.06 to +0.30) for a better tail (p95 -0.3 to -0.56, RMSE -0.09 to -0.12) at c05 and c09.
4. Against the oracle floor on RMSE and p95 (holds only at K = 3): flexion RMSE is 0.04 to 0.11 deg above the oracle in every family (linear_rigid c09 0.58 against 0.54), varus RMSE 0.09 to 0.34 above and varus p95 0.64 to 1.92 above (hip_driven c09 5.53 against 3.61), so the room left is in the varus tail, and no row closes it from K = 1 on.
5. Fraction of a hold saved (row A, K = 0, flexion median, unrounded): linear_rigid 18, 42, 73 % at c00, c05, c09; hysteresis 65, 70, 58 %; hip_driven 69, 21, 64 %; nonlinear_flexion -48, -14, 59 % (worse than holds only at c00 and c05). The integer count says 1 hold saved in 10 of 12 pairs, but the fraction shows the prior gives at most three quarters of the first extra hold's gain, and at c00 under a fifth in the main family.

Step 8, part 1, the `test_preview.py` flake (done, 2026-12-18): `test_out_of_band_frames_are_flagged_and_summarised_both_ways` reads `errors.csv` with `float_precision='round_trip'` (test only). Cause confirmed: with pandas 3.0.6 the default CSV float parser misreads 14,961 of 100,000 uniform floats in [-10, 130] by one ulp, `round_trip` none (one-off check, `rng(0)`), so the frame at the one-point band of `holds_only_0` could flip. The same flake failed CI on `4cb0d64` (run 50351235112). `pytest -q calibrated_kabsch/tests/learning/test_preview.py`: passed.

Stopped here: the context passed half. Next: the rest of step 8, the fast suites under 60 s in CI. CI run 50351235112 (`4cb0d64`, before tau per DOF): calibrated_kabsch fast 1123 passed, 1 failed (the flake) in 162.94 s, viz 37.6 s before. Largest: `test_consistency.py` fixture setup 25.12 s, `test_cli_prints_the_sanity_row` 12.57 s and `test_tau_never_sees_the_test_bodies` 12.31 s (each its own run), `test_predictions.py` setup 20.07 s; the rest under 5 s each. Candidates: a smaller tau and noise grid in those two re-running tests (they check the CLI print and the spy, not the grid), slow marks for what stays above budget, and a separate CI step for `-m slow` so the pipeline keeps CI coverage (a decision for the user: today CI never runs slow tests). Also open: the M8c close (`make check`, `make regression`, goldens, status DONE).

M8c close-out decisions (user, 2026-12-18), recorded here, in MASTER_PLAN (5.5, 8, 9) and in MILESTONES (M9 to M14, M18) before step 8 goes on:
a. Verdict. Synthetic SKEL data, ASSUMED amplitudes, TRACKING-ONLY; source `output/calibrated_kabsch/consistency_dof/` at `3f71173`.
   - At K = 0, the population prior (row A, tau per DOF and per K) recovers 18 to 73 % of the first extra hold's flexion gain in 10 of 12 family and consistency pairs.
   - It is worse than holds only in nonlinear_flexion at c00 and c05 (-48 %, -14 %).
   - From K = 1 on it is within 0.05 deg of holds only. No clear win.
   - Holds only is 0.04 to 0.11 deg flexion RMSE above the oracle floor from K = 3 on, so a flexion-only correction has no room left. The room left is the varus tail and hip_driven.
   - Correction to the wording given: the 0.04 to 0.11 deg range holds from K = 3 on, not from K = 1. Gap of holds only to the oracle in flexion RMSE, per K over the 12 family and consistency pairs: K = 1 0.06 to 0.33 (largest nonlinear_flexion c00), K = 2 0.04 to 0.13, K = 3 0.04 to 0.11, K = 4 0.04 to 0.11, K = 5 0.03 to 0.11. Computed from `table.csv`: holds_only `rmse_abs` minus oracle_floor `rmse_abs`, flexion, grouped by K (one-off pandas snippet, in the session).
b. Varus at K = 0 carries QUALIFY. Row A's varus median is above holds only in 5 of 12 dataset and family pairs (step 3 reading, line 2). The flexion correction leaks into varus through the joint-angle decomposition, so tau per DOF cannot separate the two.
c. M9 (hip proxy) moves to January and merges with M18. Test: row A with the hip proxy must pass the clear-win rule on hip_driven at K >= 1.
d. Compressed path to the Wed 23 demo:
   - M10: save and load of the fitted correction.
   - M11: `CorrectionCalibration` in the estimator (row A, tau per DOF and per K).
   - M12 and M13: only the leftovers, coverage and change errors.
   - M14: the dashboard, with the learning viewer and the consistency figure.
   - M15: `make demo`, `make demo-skel`, README, tag `v0.2-xmas`.
e. January experiments, recorded in MASTER_PLAN section 9 only, none run:
   - E7, generator hold-out: leave one family out; stand-in to SKEL and back; amplitude shift.
   - E8, layout shift: fit on the default layout; test on fewer tattoos, a shifted band and an anterior band. First make the band limits and the camera position dataset settings.
   - E9, real data: CAMS-Knee, with a subset of the skin markers as tattoos and fluoroscopy as truth. Public fallback: Knee Grand Challenge on SimTK. BLOCKED on data access (requested). External data stays outside the repo, and E9 reads its path from a config setting.
Remaining steps (user): (1) step 8, a separate CI job for slow tests on every push, parallel to the fast job; slow marks on the consistency, predictions and learning-viewer tests; the fast job under 60 s in CI; both CI times from the next run. (2) The header of the SKEL-only run's figure and `table.md` names the datasets used. (3) `docs/plan/M8C_RESULT.md`. (4) Tag `m8c-done`. A commit after each step.

Step 8, part 2, the CI jobs (done, `a0462c4`):
- `.github/workflows/ci.yml`: one job definition with a two-entry matrix, `test (fast)` and `test (slow)`. The two run in parallel on every push and pull request, with `fail-fast: false`. The fast job runs ruff, `pytest -m "not slow"` (calibrated_kabsch, viz) and marker_tracking. The slow job runs `pytest -m slow -rs` (calibrated_kabsch, viz). The tests that need SKEL models skip there, as they do locally without the models.
- Slow marks, only on the tests that use the heavy module fixtures: `learning/test_consistency.py` (7 tests on `tiny`), `learning/test_predictions.py` (3 on `written`), viz `viewers/test_learning.py` (2 on `built`). The unit tests in these files (split, verdicts, first clear win, ranking, magnifier) stay fast.
- These marks alone were not enough. CI run 50355136513 (`cbbe38b`) took 166.6 s (calibrated_kabsch) and 73.1 s (viz). Taking out the marked tests' CI durations from that run leaves about 92 s and 51 s, spread over about 1,200 short tests (none above 5 s). Marking more tests slow would have moved most of the suite, the regression and golden tests included, out of the fast job.
- So both CI jobs run pytest on pytest-xdist workers (`-n auto --dist loadfile`: one worker per core, 4 on the public-repo runner; each module and its fixtures stay on one worker). New test-only dependency: `pytest-xdist==3.9.0`, pinned in `requirements.txt`, `make setup` and CI. Reason: CI time; it is small and has no runtime use. Local `make` targets stay serial.
- Locally on 4 workers (one-off check that the suite is safe to run in parallel): 1162 and 124 passed, the same counts as serial, in 17.2 s and 7.9 s against 37.9 s and 15.2 s serial (`outputs/logs/step8_xdist_local.log`, `outputs/logs/step8_fast_durations.log`).
- CI times from the next run, 50369813006 (push, `a0462c4`, ubuntu-latest), both jobs success:
  - Fast: calibrated_kabsch 1152 passed, 10 skipped in 28.43 s; marker_tracking 154 in 0.46 s; viz 124 passed in 16.47 s. That is 45.4 s of pytest. The test steps ran 47 s, and the whole job 72 s including 22 s of setup and pip install.
  - Slow: calibrated_kabsch 12 passed, 1 skipped (SKEL) in 32.37 s; viz 3 passed in 12.64 s. That is 45.0 s of pytest; the whole job ran 69 s.
  - Wall time of the CI run: 1 min 18 s, against 4 min 45 s for 50355136513.

Step 2 of the close, run header names the datasets (done, 2026-12-18):
- `learning/consistency.py`: the fixed `LABEL` ("SKEL and stand-in bodies") is now `run_label(datasets)`. It names each body kind with the datasets used, SKEL first; stand-in reads "stand-in bodies (CI and no-licence fallback)". `consistency.json`, `table.md` and the `knee_viz consistency` header take it from the record. `learning/predictions.py` uses it for its one dataset (the learning viewer's banner had the same wrong text).
- Tests: `test_consistency.py::test_run_label_names_the_body_kinds_and_datasets_used` (fast: SKEL only, then both kinds with SKEL first). The end-to-end test (slow) checks the written label names its stand-in dataset and not SKEL. `test_predictions.py` (slow) checks the predictions label.
- The saved SKEL-only run `output/calibrated_kabsch/consistency_dof/` was relabelled, not recomputed, by a one-off script (`<scratchpad>/relabel.py`). It re-renders `table.md` from the saved CSVs with `consistency.markdown` and writes nothing unless the old record re-renders the old `table.md` byte for byte. That check passed after filling empty text cells with ''. The new `table.md` equals the old one with only the label replaced (asserted). New label: "synthetic: SKEL bodies (skel_pop32_c00, skel_pop32_c05, skel_pop32_c09); ASSUMED artefact amplitudes and ASSUMED population consistency, not measured; ...". Then `.venv/bin/python -m knee_viz consistency output/calibrated_kabsch/consistency_dof` redrew the four PNGs; the linear_rigid header was checked by eye.
- `make check-fast`: exit 0. ruff: all checks passed. calibrated_kabsch 1163 passed, 13 deselected (143.92 s); marker_tracking 154; viz 124 passed, 3 deselected (65.68 s). The Mac was busy (load average about 3.5), and the same suite took 37.9 s serial earlier today. `make regression`: 4 passed. Goldens: 5 passed.

Step 3 of the close, `docs/plan/M8C_RESULT.md` (done, 2026-12-18): one page with the verdict, the K = 0 fraction table (rows A and B), the gap table of holds only to the oracle (flexion RMSE at K = 1 and 3, varus RMSE and p95 at K = 3), and the caveats (SYNTHETIC, ASSUMED amplitudes, TRACKING-ONLY, SKEL skinning pattern at c00). Every number was read from `output/calibrated_kabsch/consistency_dof/table.csv` and `holds_saved.csv` (pandas, in the session). Rechecked: row A's varus median at K = 0 is above holds only in 5 of 12 pairs.
- Correction to the step 3 reading, line 4: at K = 3 the varus p95 gap of holds only to the oracle is 0.47 to 1.92 deg, not 0.64 to 1.92 (the smallest is hysteresis c05, 4.63 against 4.16), and the varus RMSE gap is 0.10 to 0.34. MASTER_PLAN 5.5 now says 0.47.

M8c close (2026-12-18):
- `make check` at `eb12d3f`: exit 0. ruff: all checks passed. calibrated_kabsch 1176 passed (89.69 s); marker_tracking 154; viz 127 passed (22.16 s); nothing skipped, the SKEL models are present. Log: `outputs/logs/m8c_close_check.log`. Earlier at `c3e1aea`: `make regression` 4 passed, goldens 5 passed.
- Acceptance: the step tests pass; `make regression` and the viewer goldens unchanged; consistency 0 reproduces the earlier dataset bytes (step 2); the step 6 table and figure exist with their labels (now naming the datasets used). Status DONE, tag `m8c-done` on this commit.
- Open issues: varus at K = 0 carries QUALIFY. The flexion correction leaks into varus through the angle decomposition. The room left is the varus tail and hip_driven, which go to January (M9 merged into M18).
- Next: M10, save and load of the fitted correction (compressed path, MASTER_PLAN section 9).

### M8b Learning slice (2026-12-17)

Plan:
1. `core/correction/`: `basis.py` (cubic B-spline in flexion, clamped at the end knots), `model.py` (`CorrectionModel`: coefficient mean and covariance, residual noise; predict; apply `K @ se3_exp(prediction)`), `posterior.py` (Gaussian posterior from holds, in covariance form, so a singular prior works; flat prior).
2. `learning/`: `features.py` (first-pass flexion from the Kabsch bone poses), `fit_population.py` (per-body ridge, mean, Ledoit-Wolf covariance, residual noise), `preview.py` (targets of a dataset's bodies, fit on the train bodies, fine-tune on K holds of one test body, apply offline, write CSV and JSON).
3. `python -m calibrated_kabsch preview` writes the numbers; `python -m knee_viz preview <dataset folder> --body <id>` runs it as its own process (knee_viz may not import learning) and draws the two PNGs.
4. K = 5 holds cannot be done: `calibration_holds` has 4 holds (0, 30, 60, 90 deg), so the slice runs K = 1, 3 and 4 (all), and K stays a parameter.

What changed:
- `core/correction/basis.py`: `FlexionBasis`, clamped cubic B-spline, knots 0, 30, 60, 90, 120 deg (7 functions), flexion clamped to the knot range, NaN flexion gives a NaN row.
- `core/correction/model.py`: `CorrectionModel` (per segment: coefficient mean (42,), covariance (42, 42), residual noise (6, 6); component-major `vec(W)`), `design`, `predict` (mean and between-body covariance of the curve), `correct` (`K @ se3_exp(mean)`).
- `core/correction/posterior.py`: `fine_tune` (Gaussian posterior after K holds, covariance form `S = Phi C Phi^T + R`, so a singular prior works: coefficients no train body moved stay fixed), `flat_prior` (mean 0, variance 1 per coefficient: the holds-only fit, least squares with >= 7 holds, minimum-norm interpolation with fewer).
- `learning/features.py`: `first_pass_flexion` (plain Kabsch flexion; `Targets.flexion_deg` now uses it). `learning/fit_population.py`: `ridge_fit` (ridge 1), `ledoit_wolf` (sklearn's formula on standardized coefficients, transcribed: sklearn is not installed and not added; constant coefficients keep variance 0), `fit_population` (mean, shrunk covariance, residual noise pooled and divided by rows less the 7 fitted coefficients per body). `learning/preview.py`: targets of every shard on the tracked points, calibrated on the body's holds shard; one hold = mean target and first-pass flexion over its frames (simulator holds: the true bone pose); hold order: from the median non-reference hold outwards, the reference hold last; methods `kabsch`, `prior`, `prior_<K>`, `holds_only_<K>`; writes `curves.csv`, `targets.csv`, `holds.csv`, `errors.csv`, `summary.csv` and `preview.json` (labels, fit summary with the train flexion range, holds, K asked and run, git commit and dirty flag).
- `python -m calibrated_kabsch preview --dataset <folder> --body <id> [--holds 1 3 5]` (numbers, prints the label and the K cap). `python -m knee_viz preview <dataset folder> --body <id>` runs it as its own process, then `viz/knee_viz/plots/preview.py` draws `correction.png` (6 components x 2 segments: prior mean with a 1 SD band, prior + 3 holds, the 3 holds, the body's true targets as dots, the range without training data shaded) and `flexion_error.png` (one row per motion: plain Kabsch, prior + 3 holds, holds only; median |error| in each title). Both carry the dataset label, TRACKING-ONLY and the K note. `--saved` draws only. Colours: project palette slots 1 to 3 (validated all-pairs in the dataviz reference; its validator needs node, which is not installed here), grey for the references.
- `paths.PREVIEW`, `paths.PREVIEW_JSON`. Architecture: `learning` may import `paths` (the preview file names knee_viz reads); the viz architecture docstring names the new run-time coupling. README: folder list, layer table, the preview commands.
- Found on the way, fixed in its own commit `c957401` (M8): `se3_log` lost up to ~3e-9 m at 1 m just above the series switch (cancellation in `1 - cos`, then in `1 - A / (2B)`). Hypothesis found it in this milestone's test run.
- Tests (calibrated_kabsch +55 fast): architecture +18 (6 modules x 3), `test_se3.py` +4 (round trip of 1 m just above the switch: fails on the old code, 4 of 4), `test_basis.py` 8 (partition of unity, end interpolation and clamping, spans cubics, NaN, other knots, refusals), `test_model.py` 5, `test_posterior.py` 6 (no holds = prior; equals the precision form of MASTER_PLAN 4.4; flat prior = least squares with 11 holds; interpolates 3 holds; singular prior keeps its fixed coefficients; refuses NaN), `test_features.py` 2, `test_fit_population.py` 6 (400 synthetic linear-Gaussian bodies: mean within 1.5 standard errors, covariance relative Frobenius error 0.135 and 0.152, noise within 5%, shrinkage 0.034; 6 bodies give a full-rank covariance and more shrinkage; Ledoit-Wolf equals the transcribed formula; constant columns; ridge exact; needs 2 bodies), `test_preview.py` 6 (hold order, train split from tags, a 3-body tiny dataset end to end in 1.0 s: files, labels, K = 5 capped to 4, methods, the holds-only curve passes through its holds, refusals, CLI). viz +6: `test_preview.py` 4 fast + 1 slow (generate a tiny dataset, `knee_viz preview` in its own process, 1.8 s), architecture +2.

Commands and results:
- `make check-fast`: exit 0, 45.6 s wall. ruff: all checks passed, 254 files formatted. calibrated_kabsch 985 passed, 3 deselected (32.09 s). marker_tracking 154 (0.27 s). viz 109 passed, 1 deselected (12.56 s).
- `make regression`: 4 passed (1.67 s). Goldens (`viz/tests/viewers/test_golden.py`): 5 passed (1.78 s).
- `.venv/bin/python -m knee_viz preview output/calibrated_kabsch/datasets/standin_pop64 --body standin_004` and the same with `--body standin_019` (first test bodies of the linear_rigid and hysteresis mixes in the manifest), 4.0 s each, at `c957401` plus the M8b working tree (`git_dirty` true in `preview.json`; the commit below holds exactly that tree). Fit: 48 train bodies, 17,568 rows, train first-pass flexion -3.8 to 98.7 deg, Ledoit-Wolf shrinkage femur 0.352, tibia 0.459. Holds in fine-tuning order, first-pass flexion: standin_004 58.9, 88.2, 29.5, 0.0 deg; standin_019 60.0, 89.6, 30.2, 0.0 deg. K asked 1, 3, 5; run 1, 3, 4. Flexion |error| in deg, median / p95, from `summary.csv`. Synthetic, ASSUMED amplitudes, TRACKING-ONLY:

  | body (skin family) | method | exam | random | screw_home |
  |---|---|---|---|---|
  | standin_004 (linear_rigid) | plain Kabsch | 0.86 / 2.39 | 0.45 / 2.13 | 1.56 / 2.92 |
  | | prior, no hold | 1.06 / 3.38 | 0.57 / 3.13 | 2.27 / 3.93 |
  | | prior + 1 hold | 0.51 / 2.10 | 0.39 / 1.66 | 1.07 / 2.59 |
  | | prior + 3 holds | 0.29 / 0.94 | 0.38 / 1.12 | 0.83 / 1.43 |
  | | holds only, 3 | 0.26 / 0.64 | 0.33 / 1.01 | 0.61 / 1.08 |
  | | prior + 4 holds | 0.28 / 0.94 | 0.38 / 1.12 | 0.83 / 1.43 |
  | standin_019 (hysteresis) | plain Kabsch | 0.65 / 2.04 | 1.85 / 6.82 | 1.67 / 2.70 |
  | | prior, no hold | 1.07 / 2.44 | 1.88 / 7.70 | 1.67 / 3.00 |
  | | prior + 1 hold | 0.57 / 1.99 | 1.87 / 6.97 | 1.68 / 2.62 |
  | | prior + 3 holds | 0.36 / 1.99 | 1.86 / 6.95 | 1.71 / 2.58 |
  | | holds only, 3 | 0.43 / 1.99 | 1.83 / 7.05 | 1.75 / 2.55 |
  | | prior + 4 holds | 0.36 / 1.99 | 1.86 / 6.95 | 1.71 / 2.58 |

  Varus |error| median over all three motions (`errors.csv`): standin_004 plain Kabsch 2.95, prior + 3 holds 0.38, holds only 0.35 deg; standin_019 0.49, 0.27, 0.31 deg.
- Why the prior alone is worse (one-off check in the session: per-body ridge coefficients of the 48 train bodies): the largest population-mean coefficient is 0.018 rad (femur), the between-body SD reaches 0.054 rad. The simulated skin slides point in a different direction per body, so the mean is small and not this body's curve; for standin_004 it adds femur rotation about X the body does not have (RMS of the target 1.05 deg, of target minus prior mean 1.58 deg, exam shard).

Reading (two bodies, not a statistic; M12 evaluates):
- linear_rigid: three holds take the exam flexion error from 0.86 to 0.29 deg median (p95 2.39 to 0.94) and varus from 2.95 to 0.38 deg. The holds do the work: holds only is as good (0.26 / 0.64) and the prior alone is worse than plain Kabsch.
- hysteresis: the exam improves (0.65 to 0.36), random and screw home do not (1.85 to 1.86, 1.67 to 1.71; p95 6.82 to 6.95). A curve in flexion alone cannot hold a lag that depends on the direction of motion.
- K = 4 equals K = 3: the fourth hold is the reference hold, whose target is ~0 by construction.

Open issues:
- K = 5 impossible: 4 holds per body (above). M11 decides whether the holds shard gets more holds.
- Basis range: knots to 120 deg, training flexion only to 98.7 deg. Above it the ridge pulls the curves and their spread to 0 (shaded in `correction.png`). M9: knots from the data range, or motions that reach 120 deg.
- The population mean carries little here (above). M9 features (hip, body) and the M12 splits must show whether a prior helps at all.
- Holds only with 3 holds and 7 functions is a minimum-norm interpolation: fine between the holds, arbitrary outside them.
- `fine_tune` in covariance form is ill-conditioned with more holds than functions and tiny noise (S singular but for R; see `test_posterior.py`). Fine for K <= 4 and real noise.
- CI fast-suite time (M8). The new tests add ~1 s to calibrated_kabsch and ~1 s to viz.

Next: M9 Features and basis.

### M8 SE(3) and targets (2026-12-17)

Plan:
1. `core/correction/se3.py`: `se3_log` and `se3_exp` for one or a stack of transforms. Exact se(3) (rotation vector, then `V^-1 t`), with series near the identity and a stable rotation log near pi.
2. `learning/targets.py`: oracle calibration on the reference hold, Kabsch per frame on the tracked or the true points, and per frame and segment `y = se3_log(inv(K) @ B_true)`. NaN where a frame fails.
3. Tests: hypothesis property tests (round trip both ways, inverse, composition along one twist, near identity and near pi). Targets are zero to 1e-9 on a rigid trial without STA. Targets on a shard calibrated on its body's holds shard.
4. Architecture test: the new `learning` layer imports only core, data and learning. cli may import it.

First, the M7 CI time (one BLAS thread since `4d66ad8`):
- `17f9479`, push, `gh run view 50102894629`: success. calibrated_kabsch 886 passed, 9 skipped, 3 deselected (73.88 s). marker_tracking 154 (0.74 s). viz 103 (38.08 s).
- The same commit on the PR #1 event, `gh run view 50102913923`: 75.62 s and 39.60 s.
- For comparison, `0922bd8` (default threads): 46.07 s on push (`50052731757`), but 72.03 s on the PR event (`50052740100`), viz 22.02 s and 33.24 s.
- So two runs of one commit differ by up to 26 s on the runner, and one BLAS thread shows no clear effect there. The fast suite is over the 60 s budget in 3 of these 4 runs. Open issue.

What changed:
- `core/correction/se3.py` (new package `core/correction/`): `se3_exp` (twists (..., 6) to transforms (..., 4, 4)), `se3_log` (the inverse, rotation angle in [0, pi], NaN for a non-finite transform), `hat`. Taylor series below `SMALL_RAD` = 1e-4 rad; the rotation vector comes from scipy (quaternions), so the log is stable at a half turn.
- `learning/targets.py` (new layer `learning/`): `trial_targets(trial, calibration_trial=None, points='tracked')` gives `Targets`: frames, estimator status, `K` (Kabsch bone pose per segment), `B_true`, `y` = `se3_log(inv(K) @ B_true)` (P, 6) per segment, and the plain Kabsch `T_FT` and flexion. `reference_calibration` is the oracle calibration on a trial's calib_frames (the reference hold of a holds shard). `learning/` may not import `pipeline`, so it builds that calibration from `core.calibration` (3 lines, as `pipeline.oracle_from_trial`).
- `tests/test_architecture.py`: layer `learning` may import core, data and learning; cli may import learning; `test_correction_is_core`. README: folder list and layer table.
- Tests: `tests/core/correction/test_se3.py` (18: hypothesis round trips both ways, inverse, composition along one twist, 200 examples each; pure translation and rotation; 7 angles around the series switch; 4 gaps below a half turn; stacks and NaN). `tests/learning/test_targets.py` (4): targets below 1e-9 on the demo scene with rigid skin (`scenario.simulate(drift=False)`, true points); a known rigid skin slide D_t gives `y = se3_log(inv(D_t))` to 1e-9 and `K @ se3_exp(y) = B_true`; a tiny stand-in shard calibrated on its holds shard (true points: 0 at the rest frame, K @ exp(y) = B_true; tracked points: NaN on failed frames, millimetre noise); refusals.

Commands and results:
- `make check-fast`: exit 0, 43.4 s wall, load average 1.7. `ruff`: all checks passed, 240 files formatted. calibrated_kabsch 930 passed, 3 deselected (31.05 s) = 895 + 18 + 4 + 12 new architecture cases (4 new modules x 3 tests) + 1. marker_tracking 154 (0.28 s). viz 103 (11.46 s).
- `make regression`: 4 passed (1.73 s). Goldens: 5 passed (1.73 s).
- Targets on standin_pop64 (`<scratchpad>/m8_targets_check.py output/calibrated_kabsch/datasets/standin_pop64 standin_000 standin_003`), exam shard calibrated on the holds shard, all 160 frames OK, 0.02 s per shard and point set. Synthetic, ASSUMED amplitudes, TRACKING-ONLY:

  | body (skin family) | points | femur rotation deg, median / max | femur translation mm | tibia rotation deg | tibia translation mm |
  |---|---|---|---|---|---|
  | standin_000 (linear_rigid) | true | 1.58 / 5.72 | 6.35 / 22.99 | 1.93 / 7.73 | 5.35 / 19.41 |
  | standin_000 (linear_rigid) | tracked | 1.60 / 5.85 | 6.41 / 23.29 | 2.55 / 8.44 | 5.53 / 20.18 |
  | standin_003 (hysteresis) | true | 1.36 / 2.67 | 4.09 / 10.63 | 1.24 / 3.25 | 3.73 / 9.67 |
  | standin_003 (hysteresis) | tracked | 1.28 / 3.02 | 4.15 / 10.92 | 1.71 / 4.13 | 3.76 / 9.83 |

  (rotation: the norm of the rotation vector; translation: the norm of the translation part.)

Open issues:
- CI fast-suite time (above).
- `calibration_holds` has 4 holds (0, 30, 60, 90 deg), so fine-tuning can use at most K = 4 holds per body (M8b, M11).
- Fixed after the M8 commit, in `c957401`: `se3_log` precision just above the series switch (see M8b).

Next: M8b Learning slice.

### Phase 2 review (2026-12-17)

Scope: `phase-1-done..HEAD` (M3b to M7). `/code-review` ran at `0922bd8`, `/simplify` at `7670d57`. Same rule as Phase 1: a cleanup that changes a viewer golden or the `make regression` output is dropped and noted here instead. Two more guards for this phase: the smoke dataset stays byte-identical (`<scratchpad>/smoke_bytes_check.py <reference> <new>`, which generates `configs/datasets/smoke.json` into a fresh folder and compares every file with a reference run from `e9de0a4`), and `curves.csv` of `python -m calibrated_kabsch artefacts configs/artefacts` keeps sha1 `9ea1e2cb38084b41cc551d8f02a38727502d0a50`.

`/code-review` (level high, `phase-1-done..HEAD`) found 2 issues. Both are fixed in `7670d57`, each with a test:
1. A split could leave no train or no test body (for example `test_fraction` 0.9 of 2 bodies). `DatasetConfig` now refuses it (`Split.n_test`); `test_fraction` 0 still means no test split. Tests: 2 refusals, 1 config without a test split.
2. `generate` cleared any sibling folder named `<out>.partial` before writing. It now writes into its own hidden temporary folder (`tempfile.mkdtemp` next to `<out>`) and removes that folder when anything fails. Tests: a neighbour `again.partial` folder survives, a failed generation leaves nothing behind, the dataset folder has mode 0o755.

`/simplify`: four read-only review agents (reuse, simplification, efficiency, altitude) over the same range. No bugs this time. Cleanups applied in `4d66ad8`:
- One definition instead of copies:
  - Camera-frame truth: `tattoo_layout.camera_points` and `camera_truth` replace three copies (`shards.shard_trial`, `tattoo_layout.layout_trial`, `curves.tattoo_markers`).
  - Tattoo patch region: `tattoo_layout.band_masks` (the pose-0 thigh and shank bands) and `outward_vertex_normals` (moved from `sta_field`) are used by both `prepare` and `anthropometrics.patch_masks`, which had re-implemented them. `SKEL_UP` is defined once.
  - `patch_masks` returns `FEMUR`/`TIBIA` keys like every caller, so `shards.PATCH` is gone and `TISSUE_KEYS` lives next to the measure in `anthropometrics`. The tissue-thickness warning now names the anthropometric (`no tissue_thickness_thigh_m: ...`).
  - Points dict to array: `data.dataset.points_array`, `points_dict`, `point_ids` are public; `artefacts.base.markers_to_array` wraps them and `array_to_markers` is gone.
  - Seeds: `population.derived_seed` (body seed and shard seed), `body_rng(seed, stream, *key)` (the skin families' tissue child), `artefacts.base.family_seed` (the tissue seed rule in one function, used by `make_artefact`).
  - Tissue link: `base.tissue_linked` and `with_tissue_link` replace three `getattr(params, 'tissue_link', False)` probes and two label builders.
  - Hold and phase frames: `calibration_hold_frames` is a filter over `phase_frames`. `motion_presets.preset_hold_frames(name)` and `preset_phase_frames(name, fps)` answer for a preset, so `shards`, `curves` and `run_demo.py` no longer pair a motion name with a frame helper themselves.
  - Provenance text: `data.skel.source_label(gender)` and `drift_note(gender)`; `shards` used to rebuild the same strings.
  - The artefact figure file names (`CURVES_CSV`, `ARTEFACTS_JSON`) are in `calibrated_kabsch.paths`, which knee_viz may import, so the knee_viz copy and its sync test are gone.
  - `demo.scene_from_layout` uses `payload.local_points`.
- Simpler:
  - `dataset_config.KEYS` is derived from the dataclass fields. `SHARD_COLUMNS` and `TEXT_COLUMNS` are derived from `MANIFEST_COLUMNS`. `check_manifest` counts duplicate rows with `Counter`.
  - `curves.py`: `rows` through `functools.partial`, the two hold panels in one loop, `write_curves` takes a list. The figure code asks `MarkerFamily.removes` (True for dropout) instead of the family name.
  - Removed: `data.dataset.body_from_export` (only a test used it), the unused `artefacts.base.STREAMS`, the repeated generator check in `sample_bodies`, the `skel_available` copy in `test_population.py` (the `skel_models` fixture), and the scenario constants copied into `test_demo.py`.
- Layout trials: `layout_trial` passes `fps=LAYOUT_FPS` to `prepare`, so a layout folder's `spec.json` says 10 fps, its true rate, instead of the render default 15. The skel viewer takes `trial.fps` for both trial kinds (a rendered trial's is `spec.json`'s, so its golden is unchanged).
- Speed:
  - Tests run with one BLAS thread, as the generate workers do: `TEST_ENV` in the Makefile test targets (`test-fast`, `check`, `regression`) and the same four variables in the CI job. The test arrays are small, and waking BLAS threads for products such as `slice_points` and the nonuniform field cost more than the arithmetic. The efficiency reviewer measured the fast suite at `7670d57` on the loaded machine: 125.7 s wall and 359 s user with default threads, 65.2 s and 62 s with one thread, 896 passed both ways (its numbers, not rerun by me; my own runs are below). The goldens pass both ways (below).
  - `test_standin_pop64` (slow) checks the 64-body counts from `body_split` and `mix_of` and generates only the first 4 bodies (one per mix, every motion and family): 1.60 s instead of 19 s to 83 s for 256 shards. Bodies do not depend on the population size, so they are those of the full run. `make data-smoke` and the smoke-twice test still run a whole config.
  - `curves.py` builds the holds body once per body, not per holds family, and `patch_masks` once per body, not per skin family.
  - `demo.scene_from_layout` reads only the joints from the export instead of decompressing every frame's meshes.

How I checked that nothing changed:
- Smoke dataset: `smoke_bytes_check.py` printed IDENTICAL after the cleanups: every shard, `manifest.csv` and `dataset.json` byte for byte against the reference run (both made with the same commit id in the shard meta).
- `curves.csv`: sha1 `9ea1e2cb38084b41cc551d8f02a38727502d0a50`, unchanged (`.venv/bin/python -m calibrated_kabsch artefacts configs/artefacts --out <scratchpad>/curves_check`).
- `make regression`: 4 passed (1.78 s), now with one BLAS thread. Goldens (`viz/tests/viewers/test_golden.py`): 5 passed with one BLAS thread (1.73 s) and with the default threads (1.86 s). No re-record, so the rule dropped nothing.

Checks on the final code (`4d66ad8`):
- `make check`: exit 0, 51.6 s wall, load average 4.6 to 3.4.
  - `ruff check .`: "All checks passed!". `ruff format --check .`: "234 files already formatted".
  - calibrated_kabsch 898 passed (38.92 s, slow tests included; 127.22 s at M7). marker_tracking 154 passed (0.28 s). viz 103 passed (11.77 s).
- `make check-fast`: exit 0, 41.6 s wall, load average 3.0 to 3.0. calibrated_kabsch 895 passed, 3 deselected (29.44 s; 38.25 s at M7). marker_tracking 154 passed (0.27 s). viz 103 passed (11.30 s).
- Test counts: calibrated_kabsch 898 = 899 at `7670d57` (896 fast + 3 slow) - 1 (`test_body_from_export`). viz 103 = 104 - 1 (the file-name sync test).
- The three local datasets in `output/` were made at `0922bd8`. The cleanups keep shard bytes, so they stand (the M7 entry has their numbers).

Not applied:
- Would change bytes, so not a cleanup for this phase:
  - Measure stand-in bodies on their holds export like SKEL bodies (one code path). The stand-in anthropometrics could change in the last bits, so the shard bytes would.
  - Export SKEL bodies in-process with one loaded model per worker instead of one subprocess per shard. Faster (skel_pop32 took 128 s), and it would drop the CSV round trip that rounds the SKEL motion table to 10 significant digits; that changes SKEL shard bytes. Candidate for a later milestone that regenerates SKEL data.
- Judged not worth it:
  - The skel viewer's `rendered` branches as one `TrialView` record (simplification and altitude both suggested it). The tracking stats and the images depend on values computed later in `build_payload`, so the record would still need branches there; the fps branch is gone (above).
  - Shared slide helpers for `nonlinear_flexion` and `hysteresis`: the common part is four lines per family.
  - `generate.environment` as `unittest.mock.patch.dict`: a test helper in library code, for 10 lines.
  - Family titles carried by the families and written into `artefacts.json` (altitude): it changes `artefacts.json`, and knee_viz falls back to the family name.
  - Small test-fixture copies: `RIGID_BEYOND_M` in two test helpers, the `standin_export` fixture writing npz files, the stand-in fixture of `test_dataset.py` against `regression_cases`.
  - `check_manifest` reads `dataset.json` twice and parses each shard's info twice; both are small next to reading the shard.
- Efficiency, deferred to the milestone that next generates data at scale (they touch the numeric path of `generate`, or the SKEL export script):
  - Run the skin families on the tattoo vertices only (press needs the full mesh). The reviewer measured 4.8 s to 1.96 s on 8 bodies x 4 motions, with byte-identical tattoo skin on all 32 shards; it estimates standin_pop64 at about 10 s instead of 19 s.
  - Press: skip the normals of frames without a hand press (286 of a body's 366 frames). The reviewer measured byte-identical output; it saves about a quarter of a body task.
  - SKEL: export all motions of a body in one process and without compression. Estimated 128 s to 70-80 s for skel_pop32 (reviewer's estimate, not measured end to end).
- Efficiency, not applied:
  - `check_manifest` reading only the header arrays of each shard (0.61 s to 0.08 s on standin_pop64): the full read also proves that every array decompresses.
  - The `apply_sta` bit-for-bit check in one of the four `test_sta_field` cases only: with one BLAS thread a case takes 0.53 to 0.62 s instead of 1.8 to 2.3 s (reviewer's numbers), so all four cases keep the check.

Open issues:
- The deferred speed items above, for the milestone that next generates data at scale.
- The default body split is not stratified by family (M7 entry). M12 decides.
- Holds families are not applied to shards yet (M11).
- CI time with one BLAS thread comes in the M8 entry.

Next: M8 SE(3) and targets.

### M7 Generate command (2026-12-17)

Plan:
1. Record the M6 CI result (done, in the M6 entry below).
2. `sim/dataset_config.py`: `DatasetConfig` from `configs/datasets/<name>.json` (generator, bodies, population seed, motions, artefact mixes, recording seed, tattoos per segment, body split). Body i gets mix i mod n, so each body has one tissue, which its holds shard shares (tissue seed rule). Family parameters come from `configs/artefacts/`, and the config hash covers the resolved config.
3. `sim/shards.py`: one shard from (body, motion, mix). Stand-in arrays or a SKEL export (subprocess, licensed models), then 6-DOF, skin families from the body seed, tattoos chosen at pose 0 in the patch region and seen from the layout camera, recording families from the shard seed with the calibration frames kept, then a Trial with truth and the shard. One holds shard per body (`calibration_holds`, with `calib_poses`).
4. `sim/generate.py` and `python -m calibrated_kabsch generate --config ...`: a process pool over bodies (numpy single-threaded per worker), shards written atomically, the manifest with split tags (`body:train` or `body:test`, seeded; `family:<name>` per family of the mix), then `check_manifest`, which now also requires exactly one holds shard per body. `dataset.json` loses its creation time, so two runs give the same bytes; the time and the wall time go into `generate.json`.
5. Configs `smoke.json`, `standin_pop64.json`, `skel_pop32.json`. Tests: config, shard content, the tissue seed rule across shards, splits, determinism (smoke twice, byte-identical), the holds check, a slow `standin_pop64` test, a SKEL test that skips without models. Then generate `standin_pop64` and `skel_pop32` locally once.

Plan vs code:
- One task per body, not per shard. A body's shards share its record (a SKEL body is measured on its holds export) and its tattoo layout, so one task writes its holds shard and its motion shards.
- One artefact mix per body, round robin over the config's mixes. A body has one tissue, so its one holds shard has the tissue of its motion shards (tissue seed rule). Families therefore vary across bodies: smoke has 3 bodies with `linear_rigid`, 3 with `nonlinear_flexion` and 2 with `hysteresis`. Leaving a family out also leaves its bodies out.
- Recording seeds: `shard_seed(recording_seed, body seed, motion)`, from numpy's SeedSequence. Every shard has its own recording noise; two shards with one seed would have had the same noise. The `random` motion uses the config's `motion_seed`, the same motion for every body, so shard seeds draw nothing but recording noise.
- Tattoo sites and camera come from frame 0 of the holds motion (the rest pose, `shards.BodyLayout`). Every shard of a body has the same 8 tattoos per segment and the same camera, saved in the trial's `extras` (`tattoo_vertices`, `T_world_cam`).
- Holds families (`frame_error_d0`, `hold_touch_noise`) are refused by the config: they act on measured hold bone frames, which M11 makes.
- `Manifest.created` is gone, and `dataset.json` has no time. `MASTER_PLAN.md` 5.2 says so.
- The process pool runs numpy on one thread per worker. Generated bytes do not depend on the worker count (smoke with 8, 3 and 2 workers, and the tiny test set with 1 and 2).
- Extra, for reuse: `curves.py` (M6) now builds its npz and tattoo sites with `shards.body_npz` and `shards.body_layout`. `pipeline.git_commit` and `git_dirty` lost their underscore, because the CLI passes them to `generate`. `data/skel.STANDIN_NOTE` is shared.
- Extra, for the fast-suite budget (CI took 65.39 s at M6): the 6-DOF script chain fixture of `test_skel6dof_scripts.py` is built once per module instead of once per test.

What changed:
- `ck/sim/dataset_config.py` (new): `DatasetConfig` (frozen) and `Split`, plus `config_from_dict`, `load_dataset_config` and `family_params`.
  - It refuses unknown keys, a label without "synthetic" and "ASSUMED", unknown or repeated motions, `calibration_holds` as a motion, empty or repeated mixes, holds families, fewer than 3 tattoos per segment, and motions or mixes that are not lists.
  - `to_dict()` holds every setting, with the family parameters in place of the folder they come from. `config_hash` is its sorted-JSON sha1.
  - `mix_of(i)` gives the round robin. `shard_label(mix)` appends "ASSUMED tissue link" when a family of the mix has the link on.
- `ck/sim/shards.py` (new):
  - `body_npz`: the stand-in arrays (float64, the body's shape) or `skel_export`, then `augment_to_6dof`. `skel_export` runs `scripts/knee_bend_export.py --motion <csv> --betas=... --body-id ... --out ...` in a subprocess.
  - `tattoo_vertices` and `body_layout`: farthest-point sampling over `anthropometrics.patch_masks` at pose 0, and `layout_camera` at the rest knee.
  - `shard_trial` and `make_shard`. The skin families come from `apply_skin`. The markers are the skin vertices in the camera frame, and the truth holds the bone frames, `T_FT`, `knee_deg` and the true centres. Then the recording families run, with `keep_frames` = the calibration frames. The holds shard gets `calib_poses` = `calibration_hold_frames()` and `calib_frames` = the 0 deg hold. A motion shard gets `[0]`.
  - The notes name the shard, the skinning, the 6-DOF label, the config label and the preset note.
- `ck/sim/generate.py` (new): `body_shards`, the worker. It also has `run_tasks` (a spawn pool started in a single-thread environment), `default_workers` (cores up to 8, 2 for SKEL) and `body_split`, `split_tags` and `shard_seed`. `generate` writes into `<out>.partial` and checks it with `check_manifest`. Then it writes `generate.json` and swaps the folders. An existing folder is replaced only with `overwrite`, and only if it has a `dataset.json`.
- `ck/data/dataset.py`: `HOLDS_MOTION`. `check_manifest` reports a body without exactly one holds shard. `Manifest.created` was removed.
- `ck/sim/population.py`: `population_body(generator, seed, index, betas_std)`, the body `sample_bodies` gives at that index. `sample_bodies` calls it.
- `ck/cli.py`: `generate --config [--out] [--workers] [--overwrite]`. It prints the label, the shard count, MB, the wall time and the workers. `paths.DATASETS` = `output/calibrated_kabsch/datasets/`.
- `configs/datasets/` (new):
  - `smoke.json`: 8 stand-in bodies. Motions exam and screw_home. The mixes are `linear_rigid`, `nonlinear_flexion` or `hysteresis`, each with `depth_noise_d456` and `dropout`.
  - `standin_pop64.json`: 64 stand-in bodies. Motions exam, screw_home and random. The mixes are `linear_rigid`, `nonlinear_flexion`, `hip_driven` or `hysteresis`, each with `nonuniform`, `press`, `depth_noise_d456` and `dropout`.
  - `skel_pop32.json`: the same for 32 SKEL bodies.
  - All three: split 0.25, seed 0, and 8 tattoos per segment.
- `Makefile`: `data-smoke` passes `--overwrite`, so it can run again.
- Docs: `calibrated_kabsch/README.md` (datasets section, layer table, folder list) and `MASTER_PLAN.md` 5.2.
- Tests: calibrated_kabsch +51 fast and +3 slow.
  - `tests/sim/test_dataset_config.py` (26):
    - The three configs.
    - Parameters equal the artefact configs.
    - The hash follows every setting and is stable.
    - The round robin and the tissue-link label.
    - 18 refusals and the file name in the error.
  - `tests/sim/test_shards.py` (7):
    - Patch-region sites, and the same rest pose and layout in two motions.
    - Markers equal the skin vertices in the camera frame, and skin families leave the truth alone.
    - The holds shard's holds and kept reference hold.
    - Skin records with the body seed and recording records with the shard seed. Two shard seeds give the same true points and different markers, and a rebuild gives the same arrays.
    - `shard_trial` takes the skin as given.
  - `tests/sim/test_generate.py` (7 fast, 3 slow):
    - Fast, on a tiny set (2 bodies, knee_bend, 4 tattoos): one holds shard per body, split and family tags, body and shard records, `dataset.json` and the log, and the same bytes from the CLI with 2 workers as from the function with 1. Also the overwrite refusals, seeds and the split.
    - Slow: smoke twice (8 and 3 workers) byte-identical, 24 shards, wall time under 60 s. Then `standin_pop64` (256 shards, 16 test bodies, 16 bodies per mix, one holds shard each). Then two SKEL bodies of `skel_pop32` with screw_home, which skips without the models (`skel_models` fixture in `tests/conftest.py`).
  - `tests/data/test_dataset.py` (+2): the holds check (0 and 2 holds shards) and a `dataset.json` without a time. The manifest fixture now has a holds shard per body.
  - Architecture: +9, 3 checks for each new module. All three are in `sim/`, so there is no new layer.

Default unchanged:
- `make regression`: 4 passed. Goldens (`pytest viz/tests/viewers/test_golden.py`): 5 passed, no golden re-recorded.
- `python -m calibrated_kabsch artefacts configs/artefacts --out <scratchpad>`, before and after the `curves.py` reuse: `curves.csv` has the same bytes (sha1 9ea1e2cb38084b41cc551d8f02a38727502d0a50, equal to M6's `output/calibrated_kabsch/artefacts/curves.csv`). `artefacts.json` is equal apart from the config paths.

Smoke dataset (`make data-smoke`; synthetic, stand-in bodies, ASSUMED artefact amplitudes):
- 24 shards (8 holds, 8 exam, 8 screw_home), 1,974,032 bytes. `check_manifest`: no problem.
- Wall time, as `generate.json` reports it with 8 workers: 1.38 s in `make data-smoke` and 1.3 s in three more runs (1.67 to 1.81 s for the whole command, at load average 8 to 9). The first runs after writing the code took 8.0 s (8 workers) and 9.7 s (2 workers), with cold caches and first imports. All of these runs gave the same bytes (`diff -r -x generate.json`).
- Body split, seed 0: test bodies `standin_002` (hysteresis) and `standin_004` (nonlinear_flexion).
- Holds link, from `<scratchpad>/holds_link_check.py output/calibrated_kabsch/datasets/smoke standin_000 standin_001 standin_002`. It runs the exam shard with the oracle calibration on itself and with multi-pose interp calibrated on the body's holds shard. Estimation error, median / p95; every frame OK (160 of 160). Synthetic, TRACKING-ONLY (oracle calibrations):

| body (mix) | oracle: rotation deg | oracle: translation mm | interp on holds: rotation deg | interp on holds: translation mm |
|---|---|---|---|---|
| standin_000 (linear_rigid) | 1.29 / 5.33 | 7.04 / 20.62 | 0.03 / 0.20 | 0.09 / 0.54 |
| standin_001 (nonlinear_flexion) | 5.89 / 10.59 | 6.09 / 13.02 | 0.35 / 0.88 | 0.64 / 3.46 |
| standin_002 (hysteresis) | 1.32 / 3.19 | 2.58 / 5.81 | 0.11 / 2.72 | 0.33 / 5.58 |

  The holds shard calibrates the exam shard of the same body: same tattoos, same frame. Interp absorbs `linear_rigid`, which is linear in the same angles (the council's circularity point). It does not absorb `hysteresis`, whose p95 stays near the oracle's.

Local datasets, generated once from the M7 commit `0922bd8` (clean tree, `git_dirty` false in `generate.json`), with `.venv/bin/python -m calibrated_kabsch generate --config configs/datasets/<name>.json --overwrite`. Output in `output/calibrated_kabsch/datasets/<name>/` (git-ignored). Synthetic, ASSUMED artefact amplitudes.

| dataset | shards | shard bytes | folder (`du -sk`) | wall time | workers | load average |
|---|---|---|---|---|---|---|
| standin_pop64 | 256 (64 holds, 64 each of exam, screw_home, random) | 20,443,608 | 20,432 KB | 19.3 s (`generate.json`), 19.74 s for the command | 8 | 4.2 to 7.7 |
| skel_pop32 | 128 (32 holds, 32 each of exam, screw_home, random) | 10,384,127 | 10,464 KB | 127.9 s, 128.37 s for the command | 2 | 7.7 to 4.5 |

- `check_manifest`: no problem in either. skel_pop32 has 16 male and 16 female bodies.
- Default body split (seed 0): 16 test bodies in standin_pop64 (`hip_driven` 6, `linear_rigid` 5, `hysteresis` 4, `nonlinear_flexion` 1). 8 in skel_pop32 (`nonlinear_flexion` 3, `hip_driven` 2, `linear_rigid` 2, `hysteresis` 1).
- Anthropometrics, min to max over the bodies, metres. standin_pop64: height 1.584 to 1.838, thigh girth 0.414 to 0.556, tissue thigh 0.051 to 0.074, tissue shank 0.026 to 0.040. skel_pop32: height 1.493 to 1.927, thigh girth 0.418 to 0.676, tissue thigh 0.037 to 0.069, tissue shank 0.018 to 0.033.
- One SKEL export (exam, 160 frames, `/usr/bin/time -l`) peaks at 3.5 GB of memory and takes 7 to 10 s. Hence at most 2 SKEL workers by default.
- An earlier `standin_pop64` run from the uncommitted tree took 83.0 s (8 workers, first run, load average 5.5 to 10.4). It was replaced by the run above.
- The holds link on SKEL (`<scratchpad>/holds_link_check.py output/calibrated_kabsch/datasets/skel_pop32 skel_000 skel_003`). Exam shard, estimation error median / p95, rotation deg and translation mm, all 160 frames OK. Synthetic, TRACKING-ONLY:
  - skel_000 (linear_rigid mix): oracle 4.62 / 12.42 deg, 5.89 / 28.59 mm; interp on holds 0.38 / 0.79 deg, 0.94 / 3.19 mm.
  - skel_003 (hysteresis mix): oracle 5.93 / 9.25 deg, 6.64 / 20.65 mm; interp on holds 0.46 / 6.81 deg, 1.60 / 6.75 mm.
- The Phase 2 review fixes after `0922bd8` do not change shard bytes (below), so these datasets match the final code apart from the commit id in each shard's `meta`.

Commands and results (final code):
- `make check`: exit 0, 142.95 s wall, at load average 4.3 to 10.2 (a game was running).
  - `ruff check .`: "All checks passed!". `ruff format --check .`: "234 files already formatted".
  - calibrated_kabsch 895 passed, 0 skipped (127.22 s, slow tests included). marker_tracking 154 passed (0.43 s). viz 104 passed (13.98 s).
- `make check-fast`, after the last code change: exit 0, 56.70 s wall, at load average 7.3 to 8.5.
  - calibrated_kabsch 892 passed, 3 deselected (38.25 s). marker_tracking 154 (0.40 s). viz 104 (17.34 s).
  - The slowest new fast tests: the tiny dataset fixture 0.71 s and the second generation 0.59 s. `test_skel6dof_scripts.py` now builds its chain once (2.74 s) instead of three times (3 x 2.5 s at M6).
- Test counts: calibrated_kabsch 892 fast = 841 + 26 + 7 + 7 + 2 + 9 architecture cases. 895 with the 3 slow tests.
- `make regression`: 4 passed (2.61 s). Goldens: 5 passed (1.86 s).
- `git status`: no file from `output/` or `models/`, and no npz.
- CI on `0922bd8`, `gh run view 50052731757`: success (1 min 34 s). calibrated_kabsch 883 passed, 9 skipped, 3 deselected (46.07 s). marker_tracking 154 passed (0.47 s). viz 104 passed (22.02 s). Back under the 60 s fast-suite budget.

Labels: every number above is synthetic: stand-in bodies, ASSUMED artefact amplitudes. The run errors come from oracle calibrations, so they are TRACKING-ONLY.

Review: the project `reviewer` agent was not run for M7 alone. The Phase 2 `/code-review` and `/simplify` below cover M4 to M7.

Open issues:
- Holds families are not applied yet. M11 decides how `holds_from_shard` measures the hold bone frames (with `frame_error_d0` and `hold_touch_noise`, plus the (6, 6) covariance from M6).
- Shards have no occlusion: a fixed camera would not see every thigh tattoo through the heel slide of exam (the `motion_presets.exam` docstring says so for `tattoo_layout`). Only dropout removes tattoos.
- Families vary across bodies, not within a body. A leave-family-out split also leaves those bodies out, so its gap to leave-bodies-out mixes a new family with new bodies.
- The default body split is not stratified by family: smoke's 2 test bodies include no `linear_rigid` body, and standin_pop64 has 1 `nonlinear_flexion` test body of 16. M12 can draw stratified splits from the family tags without new data.
- `check_manifest` still loads every shard in full (M4); the Phase 2 review keeps it that way on purpose.
- The fast suite was over 60 s on CI at M6 (65.39 s). At M7 it took 46.07 s on CI (above), and the Phase 2 review runs the tests with one BLAS thread.

Open the smoke data: `.venv/bin/python -c "from calibrated_kabsch.data import dataset as d; print(d.read_manifest('output/calibrated_kabsch/datasets/smoke').shards)"`.

### M6 Artefact families (2026-12-17)

Plan:
1. Record the M5 CI result (done, in the M5 entry below) and the user's design rules for M6 in `MILESTONES.md`.
2. `ck/sim/artefacts/`: one file per family and one registry dict. There are three kinds:
   - skin (tissue): a displacement of the skin vertices, with coefficients from the body's `tissue` stream;
   - markers (recording): dropout and D456 depth noise on the tattoo centres, from the shard seed;
   - holds (recording): frame error D0 and touch noise on the measured hold bone poses, from the shard seed.
   Each family gets its own child stream, so one family's draws never depend on another family.
3. Families:
   - `linear_rigid` and `press` wrap `sta_field`, bit for bit, with a shared slide helper; `sta_field`'s own output stays unchanged.
   - New: `nonlinear_flexion` (tanh saturation), `hip_driven` (hip only), `hysteresis` (viscoelastic lag of flexion: depends on direction and history, decays when still), `nonuniform` (smooth non-rigid field), `dropout` (bursts), `depth_noise_d456` (along the camera ray, sd proportional to depth squared, 1 mm at 0.65 m, from the layout camera), `frame_error_d0`, `hold_touch_noise`.
   - The tissue link is a switch per skin family, default off. When on, the label gets "ASSUMED tissue link".
   - One JSON config per family in `configs/artefacts/`, every value ASSUMED.
4. `python -m calibrated_kabsch artefacts <config>` writes per-family curves for 3 stand-in bodies. `python -m knee_viz artefacts <config>` runs it and draws one PNG per family with the synthetic and ASSUMED labels; knee_viz still imports no `sim`. The skel viewer caption names the body (`body_id`, saved by the export).
5. Tests per family (zero at pose 0 where defined, deterministic per seed, independent streams, bones untouched), the tissue-seed test, the figure command. Then `make check`, `make regression` and the goldens.

Plan vs code:
- As planned. The figure data covers every family, not only the skin ones. Recording families show their own quantity per segment: dropout against time, depth noise against flexion and depth, the hold families per calibration hold.
- `hysteresis` got shorter time constants than first planned: 0.03 to 0.10 s instead of 0.05 to 0.20 s. With 0.05 to 0.20 s the slide still had 2.6 % of its peak in the second half of a calibration hold (smoke script below), so the holds would have seen it.

What changed:
- `calibrated_kabsch/sim/artefacts/` (new):
  - `base.py`: kinds, seeds (`family_rng`), the tissue link (`tissue_scale`, `TISSUE_LINK_LABEL`), `SkinMotion`, `MarkerContext`, and the markers dict/array helpers.
  - `registry.py`: `FAMILIES` (one dict), `load_family_config` (refuses a label or a parameter note without ASSUMED, and unknown parameters), `make_artefact` (the seed rule: a skin family keeps the body seed, a recording family the shard seed), `apply_skin`, `apply_markers`, `apply_holds`.
  - One file per family:
    - Skin: `linear_rigid`, `nonlinear_flexion`, `hip_driven`, `hysteresis`, `nonuniform`, `press`.
    - Markers: `dropout`, `depth_noise_d456`.
    - Holds: `frame_error_d0`, `hold_touch_noise`.
  - `curves.py`: the figure data (`write_curves`). 3 stand-in bodies (`sample_bodies(3, 'standin', 0)`), right leg, a figure motion: knee 0-90-0 deg with the hip still, a 1 s hand press, then hip flexion 0-45-0 deg with the knee straight. The holds come from `calibration_holds`.
- Functional forms (user rule 1). Per-body parameters come from the tissue stream:
  - `nonlinear_flexion`: c s tanh(theta / s). The saturation angle s is per body and segment, uniform in 20 to 60 deg.
  - `hip_driven`: linear in the three hip angle changes only. The shank gets 0.25 of the thigh.
  - `hysteresis`: a first-order viscoelastic lag of the flexion, integrated exactly between frames. The slide is c times lag / (v_ref tau): c at 30 deg/s steady flexion, opposite while extending, dying away with tau when still. tau is per body and segment, uniform in 0.03 to 0.10 s.
  - `nonuniform`: a random Fourier-feature field (Gaussian kernel, length 50 mm) over the pose-0 skin in the bone frame, times the flexion change.
  - `linear_rigid` and `press` are the `sta_field` components bit for bit.
- Tissue link (user rule 2): `tissue_link` on every skin family, default false. When on, the amplitude scales by the body's tissue thickness over the average SKEL male's (0.054 / 0.025 m, M5 table). `Artefact.label`, `apply_skin`'s record and the figures then say "ASSUMED tissue link".
- `depth_noise_d456` (user rule 3): normal noise along the unit ray from the camera centre, sd = 1 mm times (z / 0.65 m)^2, z the depth on the optical axis. The camera pose is `MarkerContext.T_markers_cam`: identity for camera-frame trials, `layout_camera` for world-frame ones.
- `dropout`: a two-state Markov chain per tattoo. The rate is 0.02 (`scenario.NOISE`) and the mean burst 5 frames. `keep_frames` is never touched. A rate whose bursts would need p(seen -> missing) > 1 is refused.
- `frame_error_d0`: one rotation per segment and shard, B @ E, sd 2 deg per axis. `hold_touch_noise`: four ASSUMED divots 40 mm from the frame origin, touches with 0.5 mm noise, frame refitted per hold with `kabsch`.
- Every draw is made for every (frame, tattoo) or every segment, so a family's draws do not depend on what is already missing or which other families are on.
- `configs/artefacts/<family>.json` (10 new): family, kind, label, params (the code defaults; a test keeps them equal) and one note per parameter, each saying ASSUMED. Quoted numbers come from code: 27.7 and 20.0 deg/s (exam and calibration_holds, mean flexion speed while moving), 0.642 m (layout camera to knee), 0.96 mm per pixel.
- `sta_field.py`: the rigid component is split into `draw_rigid_coefficients`, `linear_slides` and `slide_displacement`, which the families reuse. The output is bit-identical (below).
- `cli.py`: `python -m calibrated_kabsch artefacts <config...> [--out] [--bodies] [--seed]`. `ALLOWED['cli']` gets `sim` (needed by M7 generate too); the README table is updated. `paths.ARTEFACTS` = `output/calibrated_kabsch/artefacts/`.
- knee_viz:
  - `plots/artefacts.py`: one PNG per family; rows are segments, columns are x quantities, one colour per body. The colours are the repo's BLUE, ORANGE and AQUA, which are slots 1 to 3 of the dataviz skill's validated categorical palette; the validator script itself needs node, which is not installed. The header lines are the synthetic label, the family's ASSUMED label with its settings, and the legend.
  - `cli.py`: `python -m knee_viz artefacts <config...>` runs `python -m calibrated_kabsch artefacts` in its own process, then draws the saved `curves.csv` and `artefacts.json`. `--curves <folder>` only draws. knee_viz imports no `sim`.
- Body id in the skel viewer:
  - `scripts/knee_bend_export.py` saves `body_id` for a named body only (`--body-id`, or `b<K>` from `--betas-seed`). `augment_to_6dof` carries it.
  - `viewers/skel.py` adds "body <id>" to the source in the lede and the footer when the npz has `body_id`. The average body and the stand-in goldens are unchanged.
- Tests: calibrated_kabsch +135 and viz +11.
  - `tests/sim/artefacts/`:
    - `test_artefact_skin.py` (42): zero at pose 0, bones untouched, deterministic per body seed, own streams, additivity, bit-for-bit wrappers, saturation, hip only, the hysteresis lag, its direction and decay in the holds, non-rigidity, the tissue link, bad parameters.
    - `test_artefact_recording.py` (19): the dropout rate, bursts, the reachable-rate check, kept frames and independence; depth noise along the ray, sd at 0.325, 0.65 and 1.3 m, world frame; one fixed frame error; touch noise size, exact frames at 0 mm, NaN.
    - `test_artefact_registry.py` (23): ten families, one file each; configs equal the defaults, kinds match, and every note says ASSUMED; bad configs; the tissue-link label; the seed rule; the tissue-seed test (user rule 4); the same pose gives the same skin in two shards.
    - `test_artefact_curves.py` (5).
  - The other new tests:
    - 42 are architecture checks of the 14 new modules.
    - `viz/tests/plots/test_artefacts.py` (8) tests the PNGs, labels, `--curves` (alone, not with configs), the file names shared with the writer, and the subprocess path.
    - `tests/sim/test_sta_field.py` (+4): `rigid_component` and `apply_sta` equal a copy of the pre-M6 rigid-slide code bit for bit (both legs, seeds 0 and 3).
    - `viz/tests/viewers/test_skel.py` (+1) tests the body id in the caption.
    - viz: 2 architecture checks.
- Docs: README.md (the `body_id` key), calibrated_kabsch/README.md (the families table, commands, the layer table), MILESTONES.md (the user's design rules).

Default unchanged (bit for bit):
- `sta_field`:
  - A scratchpad script, run before and after the refactor, covered `apply_sta` and `rigid_component` with `configs/sta_default.json` at seeds 0 and 3, on the right and left stand-in, for `exam` and `random`. All 16 arrays had the same bytes.
  - The committed check is `pytest calibrated_kabsch/tests/sim/test_sta_field.py -k pre_m6`: 4 passed. It compares against a copy of the pre-M6 code (from the review).
- SKEL export: `knee_bend_export.py --gender male --side right --out <scratchpad>`, compared with M3b's `output/knee_bend/knee_bend_anim_male_right.npz`: 20 of 20 arrays have the same bytes. The only extra key is `height_m` (M5); there is no `body_id`. A named export (`--betas=2.5,-2.5 --body-id extreme`) has `body_id` = extreme.
- `make regression`: 4 passed. `pytest viz/tests/viewers/test_golden.py`: 5 passed, no golden re-recorded.

Figure data (`python -m knee_viz artefacts configs/artefacts`: 10 PNGs plus `curves.csv` and `artefacts.json` in `output/calibrated_kabsch/artefacts/`, 5.7 s wall).
- All values are synthetic: stand-in bodies with ASSUMED amplitudes. Each one is the max (mean) over 3 bodies and all frames of the panel.
- Skin, mean displacement of the patch region in mm, thigh / shank:
  - linear_rigid vs flexion: 17.2 (7.8) / 31.9 (12.3).
  - nonlinear_flexion vs flexion: 30.6 (13.4) / 16.5 (9.9).
  - hip_driven: 0 vs flexion; vs hip flexion 24.3 (8.4) / 7.0 (2.7).
  - hysteresis: 14.4 (6.7) / 13.7 (7.1), 0 when still.
  - nonuniform: 5.7 (2.3) / 6.9 (2.8).
  - press: shank 0.71 while pressing, 0 otherwise.
- Recording:
  - Depth noise, RMS along the ray per segment: 1.28 (0.71) / 1.77 (0.82) mm at depths 0.42 to 0.70 m.
  - Dropout: mean missing share 0.034 / 0.010.
  - frame_error_d0: 2.84 (2.19) / 4.42 (3.41) deg, 0 mm.
  - hold_touch_noise: 1.65 (0.84) / 1.40 (0.88) deg and 0.70 (0.45) / 0.64 (0.42) mm.
- Hysteresis in the holds: the largest |slide| in the second half of a hold, as a share of the peak, on `calibration_holds`:
  - tau 0.05 to 0.20 s: 2.65 %. One body, first smoke run.
  - tau 0.03 to 0.10 s: 0.124 % (the default).
  - tau 0.10 s for every body: 0.151 %.
  - The last two take the worst of 8 body seeds. To reproduce, run from the repo root:
    ```
    cd calibrated_kabsch/tests/sim/artefacts && ../../../../.venv/bin/python -c "
    import numpy as np; from artefact_helpers import standin_motion
    from calibrated_kabsch.sim import motion_presets as mp; from calibrated_kabsch.sim.artefacts import hysteresis
    from calibrated_kabsch.sim.artefacts.registry import skin_displacement
    m = standin_motion(mp.calibration_holds()); w = 0
    for s in range(8):
        d = np.linalg.norm(skin_displacement('hysteresis', hysteresis.Params(), m, s), axis=-1)
        w = max([w] + [d[list(h)[len(h)//2:]].max() / d.max() for h in mp.calibration_hold_frames()])
    print(100 * w)"
    ```
  - The test `test_hysteresis_dies_away_in_the_calibration_holds` asks for < 1 % on 3 bodies.

SKEL bodies (local, licensed models; outputs in `output/`, git-ignored): the three M5 bodies were rebuilt with the M5 commands (`run_knee_bend.py ... --motion output/skel6dof/motion/exam_fixed_hip.csv --sta configs/sta_default.json <body options> --no-blender`, then `make_skel6dof_trials.py`).
- Every step exits 0, and `check_export.py` prints "All checks passed." three times. The 6-DOF files have `body_id` skel_000, skel_001 and extreme.
- Their viewer ledes read "Tattoos on a SKEL male body skel_000 leg", "... female body skel_001 ...", "... male body extreme ...".
- The extreme layout errors equal M5's (largest ML / AP / PD 17.575 / 7.870 / 31.563 mm).
- Offline headless Chrome (`<scratchpad>/offline_check.sh`) on the extreme page: 1 canvas, 3 SVGs, no console error.

Commands and results (final code):
- `make check`, after the review fixes: exit 0. ruff "All checks passed!", "228 files already formatted". calibrated_kabsch 841 passed (41.09 s at load 10), marker_tracking 154 (0.38 s), viz 104 (14.63 s).
- `make regression`: 4 passed. Goldens: 5 passed. `python -m knee_viz artefacts configs/artefacts`: 10 PNGs written again.
- Speed of the fast suite (`pytest -m "not slow" calibrated_kabsch/tests`):
  - Under heavy load, the first runs took 127 s and 144.6 s. Then old tests were slow as well: the `test_multi_pose_study` setup took 22.7 s.
  - After the skin tests shared their default displacements: 40.9 s at load 8 to 15.
  - The artefact and STA tests alone: 95 in 7.1 s.

Labels: every number above is synthetic. Stand-in or SKEL skinning, plus ASSUMED artefact amplitudes. The SKEL viewer runs use the oracle calibration, so they are TRACKING-ONLY.

Review: the project `reviewer` agent found two blocking problems and ten minor ones.
- It re-ran the sim, artefact and viewer tests (505 passed), `make regression` (4) and ruff. It recomputed the numbers quoted in the configs (27.69 and 20.0 deg/s, 0.642 m, 674.4 px, 0.96 mm per pixel).
- It found the hysteresis integrator, the depth-noise geometry, the dropout chain below its limit, the touch refit, the Fourier field, the seeds and the caption correct.
- Fixed:
  - B1: dropout rates that the bursts cannot reach are refused (rate 0.9 with bursts of 5 had given 0.83).
  - B2: the `sta_field` refactor is now pinned by a committed test against the pre-M6 code, and the PROGRESS numbers cite repo commands. The scratchpad sources are named where the number only came from there.
  - Minor 1: the config's `kind` is checked.
  - Minor 2: `hip_driven` lists only `hip` as its driver; the figures still draw the flexion panel.
  - Minor 3: `--curves` with configs is refused.
  - Minor 4: the subprocess coupling is noted in `viz/tests/test_architecture.py`.
  - Minor 5: a test keeps the file names equal.
  - Minor 6: the press title no longer quotes the pause length.
  - Minor 8: the press `tissue_link` note says which segment.
  - Minor 10: the `Markers` alias moved to the top; the press stub docstring was added.
- Left as is:
  - Minor 7: the long `rows(...)` calls in `curves.py`, figure code only.
  - Minor 9: `family_rng` builds the tissue child key itself, from `BODY_STREAMS.index('tissue')`, the same constant as `body_rng`.

Open issues:
- `hold_touch_noise` gives measured frames, but not yet the (6, 6) measurement covariance that M11's `Hold.meas_cov` needs.
- M7 must pass the calibration frames as `MarkerContext.keep_frames`, or dropout may remove tattoos from frame 0.
- The figure data uses stand-in bodies only. SKEL bodies need the licensed model and their exports; `curves.body_npz` builds stand-ins.
- The patch-mean displacement in the figures is smaller than that of single tattoos far from the bone origin (for example linear_rigid on the shank: max 31.9 mm mean over the patch).
- numpy runs with many threads (up to 857 % CPU, much of it system time) and slows down a lot under machine load. The fast suite took 41 s to 145 s depending on the load.
- From M5: `Body.shape` keys are not checked against `StandinShape` (`curves.body_npz` would raise on a wrong key).

CI (recorded in M7): `e9de0a4` (M6), `gh run view 50041595121`: success, 2m6s.
- `ruff check .`: "All checks passed!". `ruff format --check .`: "228 files already formatted".
- calibrated_kabsch 832 passed, 9 skipped (65.39 s). marker_tracking 154 passed (0.56 s). viz 104 passed (28.98 s).
- The 9 skips are the SKEL tests, as at M5: the runner has no SKEL models or exports. 832 + 9 = 841, the local count.
- The calibrated_kabsch fast suite took 65.39 s on the runner, over the 60 s budget (51.18 s at M5). M7 looks at the slowest tests.

Open the figures (from the repo root): `open output/calibrated_kabsch/artefacts/*.png`. To make them again: `.venv/bin/python -m knee_viz artefacts configs/artefacts`.

Next: M7 Generate command, the end of phase 2. It is followed by `/code-review`, `/simplify` and the tag `phase-2-done`.

### M5 Body population (2026-12-17)

Plan:
1. Record the M4 CI result (done, in the M4 entry below) and the user's decisions for M5 to M7 in `MILESTONES.md` and `MASTER_PLAN.md`: one holds shard per body, tissue drawn from the body seed, the anthropometric names, the SKEL betas rule.
2. `sim/standin.py`: a `StandinShape` (femur and tibia length, thigh and calf radii, metres) passed to `make_standin_npz`. The arrays come from a new in-memory `standin_arrays`. Without a shape every array stays bit-identical (checked against files written before the change).
3. `sim/anthropometrics.py`: the eight measures on the frame-0 rest pose of any export (stand-in or SKEL), from mesh slices and point-to-mesh distances. `sim/population.py`: body seeds, the per-body `shape` and `tissue` streams, `draw_betas` (standard normal, clipped at 2.5), stand-in shapes, `sample_bodies(n, generator, seed)`.
4. `scripts/knee_bend_export.py`: `--betas-seed`, `--betas-std`, `--betas`, `--body-id`, and `height_m` from the whole SKEL body. `run_knee_bend.py` passes them on and puts the body id into the file names. With no option the export is the same as before, apart from the new `height_m` key. `Body` checks the anthropometric names, and `check_manifest` checks that every shard of a body has the same body record.
5. Tests: stand-in population (seeded, distinct, default unchanged), measures on known shapes, and a SKEL export test that skips without models. Then 3 SKEL bodies locally (male, female, one at the clip) with `check_export.py`, and the skel-viewer chain for them.

User decisions recorded (2026-12-17): `MILESTONES.md` (M5 "User decisions", M6 "Tissue seed rule" with its extra acceptance test, M7 "User decisions") and `MASTER_PLAN.md` (new section 5.5 "Bodies, holds and seeds", one line in section 6).

Plan vs code:
- `--betas` (given betas) and `--body-id` are extra export options. They serve the "extreme within the clip" body, and M7, which exports from a body record.
- The body id goes into the file names before the gender, because `data/skel.gender_of` reads the gender from that place in the name.
- The holds design needed no new `Body` field: the body seed is the root of the tissue stream. `check_manifest` now checks that every shard of a body has the same record.
- `check_export.py` gained check 2b (betas shown, `height_m` between 1.0 and 2.4 m), so a body shape that breaks SKEL fails the export check.

What changed:
- `ck/sim/standin.py`:
  - `StandinShape` (frozen dataclass, metres): femur and tibia length, thigh radius at knee and hip, calf radius at ankle and knee. The defaults are the old constants.
  - The ankle keeps its height, so longer bones raise the hip. The knee cap scales with the thigh radius at the knee.
  - New `standin_arrays(side, motion, rigid_beyond_m, dtype, shape)` makes the arrays in memory. `make_standin_npz(..., shape=None)` writes them and needs `out=` when a shape is given.
- `ck/sim/tattoo_layout.py`: `layout_camera(knee0, side)` and the constants `BAND_ABOVE_MM`, `BAND_BELOW_MM`, `MAX_DIST_MM` and `MAX_VIEW_DEG` are taken out of `prepare` unchanged. They are `prepare`'s defaults and define the tattoo patch region.
- `ck/sim/anthropometrics.py` (new): `measure_export(npz)` on frame 0, which must be the rest pose, else ValueError.
  - Lengths from the joints.
  - Girths: convex-hull perimeter of mesh slices. Mid-thigh perpendicular to the hip-knee line. Calf: the largest of 31 slices at 10 to 70 % of the shank length below the knee.
  - Knee width: medial-lateral extent of the slice through the knee centre.
  - Tissue thickness: mean exact point-to-triangle distance from the patch-region skin to the segment's bone mesh. The patch region is the layout band (thigh 100 to 320 mm above the knee, shank 50 to 320 mm below), facing the layout camera within 60 degrees, at pose 0.
  - `height_m`: the export's value for SKEL. For the stand-in, a leg without a torso, it is the hip height / 0.530 (Winter's greater-trochanter ratio, ASSUMED). Absent for SKEL exports made before M5.
- `ck/sim/population.py` (new):
  - `body_seed(population_seed, generator, index)`: SeedSequence of (seed, generator, index), below 2**32.
  - `body_rng(seed, 'shape' | 'tissue')`: independent streams. M6 draws artefact coefficients from `tissue`.
  - `draw_betas(seed, std)`: std times standard normal, clipped at +-2.5.
  - `draw_standin_shape(seed)`, ASSUMED ranges: lengths +-0.04 m, one radius factor per segment in 0.85 to 1.15.
  - `standin_body` (measured at once), `measured(body, npz)` (checks gender and betas), and `sample_bodies(n, generator, seed, betas_std)`. SKEL genders alternate, male first.
- `ck/data/dataset.py`:
  - `ANTHROPOMETRICS`, the eight names. `Body` refuses other names, and its docstring states the holds and tissue rule.
  - `check_manifest` reports a body whose shards carry different records.
- `scripts/knee_bend_export.py`:
  - New options `--betas-seed`, `--betas-std`, `--betas` and `--body-id`. Given betas must lie within +-2.5, the population clip. The betas are shared by every pose and saved, as before.
  - New key `height_m`: one extra SKEL call at the zero pose, the y extent of the whole body's skin.
  - `draw_betas` and `BETAS_CLIP` are imported only with `--betas-seed` or `--betas`, so the default export still needs no `calibrated_kabsch`, as with the root README's setup. The script keeps its own `N_BETAS = 10`, and a test checks that it equals the population's.
- `scripts/check_export.py`: check 2b (above).
- `run_knee_bend.py`: the same four options, passed to the export as given (`BodyOptions`: name and export arguments). The body name (`--body-id`, default `b<seed>`) goes into every file name. The script checks only the naming rules; the export checks the rest.
- Docs: `README.md` (other bodies, `height_m` row), `calibrated_kabsch/README.md` (sim modules, bodies and anthropometrics, the per-body record check).
- Tests:
  - `ckt/sim/test_anthropometrics.py` (19 new): exact point-triangle distances, including a degenerate triangle; mesh distance to a ball in chunks; the tube girth equals the 48-gon perimeter; the default stand-in measures; left equals right; the measures follow the shape; the patch region; a 6-DOF file measures like its export; the rest-pose check; an empty patch region (thickness absent, with a warning); height absent for an old SKEL export.
  - `ckt/sim/test_population.py` (14 new): seeded, a larger population starts with the same bodies, populations and generators share no seed, 6 distinct stand-in shapes within the ranges, the default stand-in unchanged, the shape in the npz, betas (2000 seeds: clip, mean, std), alternating SKEL genders, independent streams, JSON round trip, `measured`, the export script's `N_BETAS`.
    - SKEL: `test_skel_export_of_a_sampled_body` exports `skel_001` (female) with its seed, runs `check_export.py` and measures it. `test_skel_export_refuses_betas_beyond_the_clip` checks the refusal (exit 2, no file). Both skip without torch, skel or the models.
  - `test_dataset.py` (+2: unknown anthropometric names, one record per body with a holds shard). Its SKEL test now records `measure_export` instead of the M4 placeholders.
  - `test_run_knee_bend.py` (+7: body names and export arguments, the average body unchanged, the other options passed through as given, 3 refused naming combinations). `test_tattoo_layout.py` (+3: `layout_camera` for both sides, `prepare` uses it).
  - `ckt/conftest.py`: `skel_npz_path` prefers the average-body export (`knee_bend_anim_<gender>_<side>.npz`). Without this, the three M3b SKEL tests would have picked `knee_bend_anim_extreme_male_right.npz`, the first by name.
  - `test_architecture.py`: no change. Both new modules are in `sim/` and import only `data` and `sim` (6 parametrised cases).

Default unchanged (bit for bit):
- Stand-in: before the change, `<scratchpad>/standin_variants.py` wrote 4 files: default right and left, `exam` in float64, and `random` with `rigid_beyond_m=0.2` on the left leg. After the change it wrote them again. Every file has the same keys in the same order and the same bytes per array: 22, 22, 24 and 24 keys.
- SKEL: `knee_bend_export.py --gender male --side right --out <scratchpad>`, compared with `output/knee_bend/knee_bend_anim_male_right.npz` from M3b. 20 of 20 arrays have the same bytes. The one new key is `height_m` = 1.7911 m.
- After the review fixes, all of this was repeated, and every file again had the same bytes: the 4 stand-in files, and the default and `extreme` SKEL exports compared with the earlier ones (21 keys each).
- `make regression`: 4 passed. `pytest viz/tests/viewers/test_golden.py`: 5 passed, no golden re-recorded.

SKEL bodies (local, licensed models; all outputs in `output/`, git-ignored):
- From `sample_bodies(2, 'skel', seed=0)`: `skel_000` male, body seed 3964924996; `skel_001` female, body seed 901243215. The extreme body `extreme`, male, has betas (2.5, -2.5, 0, ..., 0): beta 0 and beta 1 at the clip.
  - The choice came from single-beta exports of the male model at the clip (`<scratchpad>/explore`). beta 0 = +2.5 gives 1.601 m, beta 0 = -2.5 gives 1.986 m. beta 1 = -2.5 gives the heaviest thigh (girth 0.612 m, tissue 0.067 m). So the extreme body is short and heavy.
- Commands (from the repo root, `.venv/bin/python`):
  - `run_knee_bend.py male right --betas-seed 3964924996 --body-id skel_000 --no-blender`
  - `run_knee_bend.py female right --betas-seed 901243215 --body-id skel_001 --no-blender`
  - `run_knee_bend.py male right --betas=2.5,-2.5 --body-id extreme --no-blender`
  - Each exits 0, and `check_export.py` prints "All checks passed." Each run takes 1.3 to 1.8 s wall.
- `check_export.py <npz> --recompute` on all three: recomputed skin and bones match, max diff 0.00e+00 m, so the saved betas give exactly the exported meshes.
- Heights from the export: 1.728 m (`skel_000`), 1.771 m (`skel_001`), 1.579 m (`extreme`). Femur / tibia length from `check_export.py`: 0.4063 / 0.4113, 0.4246 / 0.4275, 0.3473 / 0.3527 m.

Anthropometrics, metres (`<scratchpad>/measure_bodies.py`: `population.measured` on the exports, `measure_export` on the average male, `sample_bodies` for the stand-in; synthetic, the stand-in ranges and height ratio ASSUMED):

| body | height | thigh len | shank len | thigh girth | calf girth | knee width | tissue thigh | tissue shank |
|---|---|---|---|---|---|---|---|---|
| skel_000 (male) | 1.728 | 0.406 | 0.411 | 0.492 | 0.348 | 0.104 | 0.049 | 0.023 |
| skel_001 (female) | 1.771 | 0.425 | 0.427 | 0.614 | 0.398 | 0.137 | 0.059 | 0.027 |
| extreme (male) | 1.579 | 0.347 | 0.353 | 0.568 | 0.386 | 0.122 | 0.065 | 0.029 |
| average SKEL male | 1.791 | 0.416 | 0.430 | 0.541 | 0.377 | 0.119 | 0.054 | 0.025 |
| stand-in default | 1.698 | 0.420 | 0.400 | 0.486 | 0.348 | 0.137 | 0.062 | 0.034 |
| standin_000 (seed 0) | 1.715 | 0.433 | 0.397 | 0.550 | 0.385 | 0.155 | 0.072 | 0.038 |
| standin_001 | 1.701 | 0.421 | 0.400 | 0.539 | 0.399 | 0.152 | 0.071 | 0.040 |
| standin_002 | 1.746 | 0.429 | 0.417 | 0.479 | 0.324 | 0.135 | 0.061 | 0.031 |

The average male's lengths equal M3b's (0.4161 m and 0.4305 m from the npz joints). On the average male the calf slices peak at 30 % of the shank length below the knee (0.376 m). The M3b 6-DOF file `skel6dof_exam_fixed_hip_male_right_seed0.npz` gives the same seven measures as the export, without `height_m`. Measuring one stand-in body takes about 0.1 s, one SKEL export 0.02 s.

Skel viewer for the three bodies (6-DOF `exam_fixed_hip`, default STA seed 0; synthetic, SKEL skinning plus ASSUMED STA amplitudes, TRACKING-ONLY oracle calibration):
- `run_knee_bend.py <gender> right --motion output/skel6dof/motion/exam_fixed_hip.csv --sta configs/sta_default.json <body options> --no-blender`, then `calibrated_kabsch/scripts/make_skel6dof_trials.py --npz output/skel6dof/skel6dof_exam_fixed_hip_<body>_<gender>_right_seed0.npz`. Every step exits 0.
  - Truth check: largest 1.4e-13 deg, 4.6e-13 mm (`skel_000`); 1.8e-13 deg, 2.5e-13 mm (`skel_001`); 7.6e-14 deg, 3.2e-13 mm (`extreme`). `check_export.py` (6-DOF mode): all passed.
  - Largest STA displacement: 36.95, 39.11 and 32.74 mm (ASSUMED amplitudes).
- Largest |error| over 160 frames (flexion, varus, IE deg; ML, AP, PD mm):
  - skel_000, layout: 11.320, 1.547, 6.319, 18.095, 9.266, 31.326. Dense: 10.115, 2.139, 1.554, 5.793, 18.872, 21.115.
  - skel_001, layout: 10.579, 1.919, 6.331, 15.467, 6.346, 25.595. Dense: 10.965, 3.043, 4.124, 6.046, 22.270, 26.088.
  - extreme, layout: 12.954, 2.010, 8.149, 17.575, 7.870, 31.563. Dense: 10.203, 2.073, 4.218, 3.831, 20.558, 21.025.
  - For comparison, the M3b average male: layout 11.525, 0.712, 5.472, 16.680, 9.804, 30.987.
  - Layout candidates (femur / tibia): 17 / 17, 18 / 16, 21 / 21, so 8 tattoos per segment fit on every body.
- Offline check (headless Chrome, every host NOTFOUND; `<scratchpad>/offline_check.sh`): each of the three pages has 1 canvas and 3 SVGs, no camera panel, and no console error, as the M3b SKEL page. A screenshot of the `extreme` page shows its SKEL mesh with 8 tattoos per segment and the camera rays.

Open one of them (from the repo root):
- `open output/skel6dof/runs/layout_skel6dof_exam_fixed_hip_extreme_male_right_seed0/oracle/viewer.html`
- The same for `skel_000_male` and `skel_001_female` in place of `extreme_male`.

Review: the project `reviewer` agent found nothing blocking.
- It re-ran `make check` (703, 154, 93 passed), `make regression` (4) and the goldens (5).
- It reproduced the stand-in bit-identity against the package extracted from `HEAD` with `git archive`.
- It found the architecture, the seeding and the geometry correct, and no file from `output/`, `models/` or any npz in `git status`.
- Fixed (its minor findings):
  - 2: `--betas` beyond +-2.5 is refused.
  - 3: `run_knee_bend.py` checks only the naming rules, so the combination checks live in the export alone. A test keeps the two `N_BETAS` equal.
  - 4: the `slice_points` docstring says that the radius relies on a one-leg mesh.
  - 5: `KNEE_CAP_RADIUS` constant.
  - 6: `BodyOptions` NamedTuple.
  - 7: a warning when a tissue thickness cannot be measured.
  - 8: the `REST_TOLERANCE` comment.
  - 10: the streams test's docstring points to the M6 test.
- Not changed:
  - 1 (timing): its run took 53.97 s for calibrated_kabsch, near the 60 s limit. Measured again: `pytest -q -m "not slow" calibrated_kabsch/tests --durations=12` gives 703 passed in 33.44 s, at load average 3.9 to 5.8. The slowest new test is the SKEL export, at 1.77 s; the slowest of the others takes 0.60 s. So no test was marked slow, and the timings below give the machine load.
  - 9: `Body.shape` keys are not checked (in the open issues). `data/` may not import `sim/`, where `StandinShape` lives.

Commands and results (final code, after the review fixes):
- `make check`: exit 0, 51.7 s wall, at load average 12.2.
  - `ruff check .`: "All checks passed!". `ruff format --check .`: "206 files already formatted".
  - calibrated_kabsch 706 passed, 0 skipped (38.02 s). marker_tracking 154 passed (0.37 s). viz 93 passed (12.53 s).
- Test counts: calibrated_kabsch 706 = 655 + 19 (anthropometrics) + 14 (population) + 2 (dataset) + 7 (run_knee_bend) + 3 (tattoo_layout) + 6 architecture cases. viz unchanged at 93.
- `make regression`: 4 passed (2.68 s). Goldens: 5 passed, no golden re-recorded.
- Without SKEL: a copy of the tracked and new files (`git ls-files -co --exclude-standard`, without `output/` and `models/`), run with `PYTHONPATH=<copy>/calibrated_kabsch:<copy>/viz .venv/bin/python -m pytest -q -rs calibrated_kabsch/tests`. Result: 697 passed, 9 skipped, which is the 7 SKEL tests from before plus the 2 SKEL population tests ("needs torch, skel and the licensed SKEL models in models/skel/"). 697 + 9 = 706.
- `git status`: no file from `output/` or `models/`, and no npz.

Open issues:
- The skel page names the model and leg ("SKEL male, right knee") but not the body. The three bodies differ only in their folder names. The body id or betas could go into the label once shards carry a `Body` (M7).
- The stand-in's `height_m` is derived from its hip height with an ASSUMED ratio, because it has no torso.
- SKEL exports made before M5 (the M3b files) have no `height_m`, so their bodies have no height.
- The patch region is the layout band facing the layout camera at pose 0. `prepare` also requires visibility in every pose of the motion, which would make a body measure depend on the motion.
- The SKEL tibia mesh is taken as SKEL labels it (bone 2 on the right). Whether it includes the fibula was not checked.
- `skel6dof_skel_path` (`test_skel6dof_on_skel.py`) still takes the first 6-DOF file by name. Today that is the average male `calibration_holds` file. A population file whose motion sorts first would replace it.
- `Body.shape` keys are not checked against `StandinShape` (review item 9), because `data/` may not import `sim/`. `StandinShape(**body.shape)` fails on a wrong key when the body is regenerated.
- From M4: `check_manifest` loads every shard in full.

CI (recorded in M6): `2bcee16` (M5), `gh run view 50030385248`: success, 2m5s.
- `ruff check .`: "All checks passed!". `ruff format --check .`: "206 files already formatted".
- calibrated_kabsch 697 passed, 9 skipped (51.18 s). marker_tracking 154 passed (0.47 s). viz 93 passed (21.04 s).
- The 9 skips are the SKEL tests (7 from before, 2 SKEL population tests): the runner has no SKEL models or exports. 697 + 9 = 706, the local count.

Next: M6 Artefact families, with the tissue seed rule and its test.

### M4 Dataset shards (2026-12-17)

Plan:
1. Record the M3b CI result (done, in the M3b entry below).
2. `ck/data/dataset.py`: a shard is one npz of plain arrays plus JSON records (master plan 5.1). `shard_from_trial(trial, info, motion_table)` and `trial_from_shard(shard)` convert; `write_shard` and `read_shard` do the file, with a format number. `Body` (generator `standin` or `skel`, gender, betas, stand-in shape, anthropometrics, seed) holds the M5 bodies, a list of `Artefact` records the M6 families and their mixes, and `ShardInfo` the rest of the record.
3. `Manifest` (`dataset.json` plus `manifest.csv`): `write_manifest`, `read_manifest`, and `check_manifest`, which checks every row against its shard and that every shard is listed.
4. Run-folder format number (deferred from the Phase 1 review): `pipeline.write` puts `format_version` into `run.json`. `run_folder.read` refuses a newer format and reads an unnumbered folder from M2 to M3b as format 1.
5. Tests in `ckt/data/test_dataset.py`: an exact round trip on a stand-in trial (NaN, gaps, truth points, holds, snapshot, times) and on the local SKEL `exam_fixed_hip` trial (skips without exports), plus the manifest checks. Then `make check` and `make regression`, with the goldens unchanged.

Plan vs code:
- Markers and every other array are float64, not float32 as in master plan 5.1, so that Trial to shard to Trial is exact. A shard is still smaller than the trial folder it comes from (sizes below).
- `artefact` became `artefacts`, a list, because M6 mixes families per shard. The manifest's `family` is the names joined by `+`, or `none`.
- Motion, seed and label sit in `meta`. The shard also keeps the Trial parts that 5.1 does not list: `frames`, `times_s`, the calibration snapshot and the true tattoo centres.
- Master plan 5.1 now shows the format as built.

What changed:
- `ck/data/dataset.py` (new). Its docstring lists every shard key.
  - A shard is a dict of plain arrays plus JSON strings, so `np.load(allow_pickle=False)` reads it.
  - `shard_from_trial(trial, info, motion_table)` and `trial_from_shard(shard)` convert between Trial and shard. `write_shard` writes a compressed npz through a `.partial` file, so an interrupted write never leaves a truncated shard under the final name. `read_shard` refuses another format version.
  - Markers: `frames` (F,), `marker_ids` (N,), the union of the segment-map ids and the tracked ids, and `markers` (F, N, 3), NaN where unseen.
  - A tracked id that the segment map lacks gets segment `''`. A marker whose coordinates are not all finite comes back absent, as with `trial.load`. `trial_from_shard` copies the arrays, so two trials from one shard share no memory.
  - Truth arrays keep their own length, indexed by frame number as in `Truth`. The true tattoo centres have their own frames and ids.
  - Records:
    - `Body`: `body_id`, `generator` (`standin` or `skel`), `gender` (male or female for SKEL, `standin` for the stand-in), `betas` (SKEL), `shape` (stand-in parameters, metres), `anthropometrics` (metres), `seed`.
    - `Artefact`: family, params, seed, label (default "ASSUMED amplitudes, not measured").
    - `ShardInfo`: body, motion, artefacts, seed, label (required), generator version, config hash, git commit.
    - Seeds and measurements become plain int and float, because numpy scalars are not JSON.
  - `body_from_export(npz, body_id, anthropometrics)`: the body of a SKEL or stand-in export. The stand-in's zero betas are dropped.
  - Manifest:
    - `Manifest`: name, generator version, config, shards table, created.
    - `manifest_row(shard, file, split_tags)`, `write_manifest` and `read_manifest`. `read_manifest` refuses another format or other columns.
    - `check_manifest(folder)` returns the problems as a list:
      - a config hash that does not match the config;
      - a duplicate row;
      - a shard that is listed but missing, or present but unlisted;
      - an unreadable shard;
      - a row whose body, generator, gender, motion, family, seed or frame count differs from its shard.
    - Folder layout: `dataset.json`, `manifest.csv`, `shards/<body>__<motion>__<family>__seed<k>.npz`.
  - `json_hash`: the sorted-JSON sha1. `pipeline.config_hash` now calls it, and `test_pipeline.py:81` pins the recipe, so the hashes are unchanged.
- Run-folder format number (deferred from the Phase 1 review):
  - `run_folder.FORMAT_VERSION = 1`, and `pipeline.write` writes it into `run.json`.
  - `read()` refuses a newer format ("update calibrated_kabsch"). It reads an unnumbered folder from M2 to M3b as format 1, so the local SKEL runs from M3b still open. It still refuses a folder from before M2.
  - `RunFolder.format_version` holds the number. The module docstring lists the versions.
  - `knee_viz report` turns the refusal into its usual SystemExit.
- Docs: `calibrated_kabsch/README.md` (data folder, datasets, `run.json` format number) and `MASTER_PLAN.md` 5.1.
- Tests:
  - `ckt/data/test_dataset.py`: 18 new tests.
    - The stand-in trial: the `exam_fixed_hip` motion (hip still) on the stand-in body, made 6-DOF, default STA with seed 0, dense trial with 12 tattoos per segment. These are the steps of `regression_cases.py`.
    - Its round trip is exact, field by field, bit for bit, float64. The run on the trial read back gives the same `estimates.csv` text.
    - Gaps and NaN: a missing frame, an empty frame, unseen tattoos, an id that is only tracked and one that is only mapped, unknown truth frames, truth points of other frames and ids, holds, snapshot, times, landmarks and extras.
    - Other parts: NaN coordinates come back absent, a trial without truth, no shared memory, the motion-table and times checks, the `.partial` file, the format refusal, and the records (SKEL betas, stand-in shape, anthropometrics, seeds, the generator, gender and label checks, family names, the file name).
    - SKEL: `test_skel_exam_fixed_hip_round_trip_is_exact[layout|dense]` on `output/skel6dof/trials/{layout,dense}_skel6dof_exam_fixed_hip_male_right_seed0`. The body comes from the export, with its 10 betas and example anthropometrics: thigh and shank lengths from the pose-0 joints, placeholder names until M5. It also keeps the STA config as an artefact and the motion table. The round trip is exact, and the run gives the same `estimates.csv` text. Each test skips with its reason when the trial or its npz is missing.
    - Manifest: round trip and an empty problem list on 3 shards. In a damaged copy all 5 problems are found, and an unreadable shard is reported. Another format or other columns are refused.
  - `test_run_folder.py`: 3 new tests (the number in `run.json`, an unnumbered folder read as format 1, a newer format refused). The "older folder" test now removes the number too.
  - `viz/tests/test_cli.py`: 1 new test (`report` on a newer format).
  - `test_architecture.py`: no change. `dataset.py` is in `data/` and imports only `data` (io, trial), so no new layer. Its 3 parametrised cases run.

Sizes and speed (SKEL male right, `exam_fixed_hip`, 160 frames; shard with the motion table, compressed; scratchpad script, 2026-12-17):
- Layout trial, 16 tattoos with truth points: the shard is 117,678 bytes. Its trial folder (`trial.json`, `markers_camera.csv`, `segment_map.csv`, `truth.npz`) is 313,127 bytes.
- Dense trial, 24 tattoos: the shard is 89,396 bytes. Its folder is 398,842 bytes.
- Reading the layout shard back into a Trial: 0.003 s.
- `pytest calibrated_kabsch/tests/data/test_dataset.py --durations=6`: 16 passed in 2.92 s (before the 2 tests added after the review). The stand-in fixture takes 1.98 s of that.

Review: the project `reviewer` agent found nothing blocking. The acceptance criteria and the user's extras are met, the architecture is unchanged, and the only change to existing output is the new `run.json` key.
- Fixed (its minor findings):
  - 1: times missing a frame give a clear ValueError. `{}` still means no times, as in `Trial.time_s`.
  - 3: `pipeline.config_hash` uses `json_hash`.
  - 4: `check_manifest` reports an unreadable shard instead of raising.
  - 5: `SHARD_COLUMNS` and `TEXT_COLUMNS` replace a slice and a repeated list.
  - 6: a stand-in body must have gender `standin`.
  - 7: atomic `write_shard`.
  - 8: the docstring says that `created` is the one field that differs between two writes.
  - 10: the 5.1 table is edited in place.
- Not changed:
  - 2: numpy values in `extras` or `landmarks` still raise json's TypeError, as `trial.save` does. Converting them silently would break the exact round trip.
  - 9: the SKEL test's anthropometric names are already marked as placeholders until M5.

Commands and results (final code):
- `make check`: exit 0, 43.0 s wall.
  - `ruff check .`: "All checks passed!". `ruff format --check .`: "202 files already formatted".
  - calibrated_kabsch 655 passed, 0 skipped (29.15 s). marker_tracking 154 passed (0.39 s). viz 93 passed (12.80 s).
- Test counts:
  - calibrated_kabsch: 655 = 631 + 18 (`test_dataset.py`) + 3 (`test_run_folder.py`) + 3 (architecture cases for the new module).
  - viz: 93 = 92 + 1.
- `make regression`: 4 passed (2.71 s). `pytest viz/tests/viewers/test_golden.py`: 5 passed, no golden re-recorded.
- Without SKEL exports, in a copy of the tracked and new files (`git ls-files -co --exclude-standard`, without `output/` and `models/`), run with `PYTHONPATH=<copy>/calibrated_kabsch:<copy>/viz .venv/bin/python -m pytest -q -rs calibrated_kabsch/tests`:
  - 648 passed, 7 skipped. The skips are the 2 new SKEL cases ("no SKEL trial ...") and the 5 SKEL tests from before. 648 + 7 = 655.
  - viz there: 93 passed.
- `git status`: no file from `output/` or `models/`, and no npz.

Labels: every shard result above is synthetic. The SKEL and stand-in trials carry SKEL or stand-in skinning plus ASSUMED STA amplitudes. The estimates comparison uses the oracle calibration (TRACKING-ONLY), and only checks that the run on a trial read back from a shard gives the same text.

CI (recorded in M5): `1159001` (M4), `gh run view 50024419833`: success, 1m50s.
- `ruff check .`: "All checks passed!". `ruff format --check .`: "202 files already formatted".
- calibrated_kabsch 648 passed, 7 skipped (49.78 s). marker_tracking 154 passed (0.57 s). viz 93 passed (27.14 s).
- The 7 skips are the SKEL tests (the 5 from before and the 2 SKEL shard cases): the runner has no SKEL exports. 648 + 7 = 655, the local count.

Open issues:
- Holds: `hold_frames` are frames inside the shard (`Trial.calib_poses`). M7 decides whether `calibration_holds` becomes its own shard per body or is joined to each motion. M11 `holds_from_shard` reads either.
- `check_manifest` loads every shard in full. That is fine for the M7 smoke set (48 shards). For large sets, it could read only `meta`, `body`, `artefacts` and `frames`.
- `Body.anthropometrics` and `shape` have no fixed names yet. M5 defines them (thigh and shank length, thigh and calf girth; stand-in femur and tibia length, thigh and calf radii).
- Still deferred: `Calibration.reference_frame` (M11) and the CI tolerance helper.

Next: M5 Body population.

### M3b SKEL visuals without Blender (2026-12-17)

M3 human check: the user opened the viewer pages with Wi-Fi off on 2026-12-17. It passed, so M3 is fully DONE.

Plan:
1. `run_knee_bend.py`: `find_blender` returns None instead of exiting. A missing Blender, or `--no-blender`, logs one line and skips the scene step. Tests with a fake Blender on the stand-in path.
2. Exports for male right without Blender: `knee_bend`, then `exam` and `exam_fixed_hip` with `configs/sta_default.json`, plus `calibration_holds` for the multi-pose page.
3. Viewers without renders: `knee_viz report` also writes the skel viewer for layout trials, without camera images. The demo viewer can take its scene from a layout trial (`run_demo.py --npz`). The rendered and default paths stay as they are, so the goldens do not change.
4. Run `make_skel6dof_trials.py` on both exam files, then `make_robust_viewer.py`, `make_multi_pose_viewer.py` and `run_demo.py --npz`. Then `make check`, `make regression`, and the count of the 5 SKEL tests.

Plan vs code: `run_demo.py` takes `--layout <layout trial folder>`, not `--npz`. The layout trial already exists after `make_skel6dof_trials.py`, so the script reuses it instead of placing the tattoos again.

What changed:
- `run_knee_bend.py`:
  - `find_blender` returns None instead of exiting.
  - New `build_scene` runs the Blender step, or prints `--- <step>: skipped, no Blender. <npz> is written and checked; no <blend>.`
  - New `blender_or_skip`: `--no-blender` prints `--no-blender: the Blender scene step is skipped.` A missing Blender prints `Blender not found ($BLENDER, PATH, the usual install folder): the Blender scene step is skipped. Set BLENDER ...`. The final line adds `(no Blender scenes)`.
  - The "`.blend` already exists" guard applies only when a scene will be built. With Blender, every step and command is as before.
  - `main(argv=None)`, for the tests.
- Skel viewer without renders (`viz/knee_viz/viewers/skel.py`, `templates/skel.html`):
  - A run whose trial folder has `scene.npz` but no `render/` (a layout trial) gets `images: None`.
  - Its tracking numbers come from the run: median marker error, and every marker counts as seen.
  - The camera settings come from `spec.json`, the fps is the trial's (10, not the render's 15), and the lede and footer say "no Blender render, no tracker".
  - The page drops the camera panel and changes the title and the tracking texts when `images` is null.
  - For 6-DOF files the footer names the motion and replaces "SKEL's knee is a pure hinge" with the 6-DOF/ASSUMED note. That also fixes the text of rendered 6-DOF trials. The golden is a hinge knee bend, so its text is unchanged.
  - The drift tiles take the frame of peak flexion instead of the last frame. That is the same frame for a knee bend, but the exam ends at 0°.
  - The charts plot against the pose number when flexion is not monotonic. Before, the exam gave NaN SVG coordinates, because the x scale divided by the last pose's flexion (0°). A knee bend keeps the flexion axis.
- `knee_viz report` (`viz/knee_viz/report.py`): `scene_trial_folder` replaces `rendered_trial_folder`. A layout run now also gets `viewer.html` and `web/`, while its figures stay as before. So `make_skel6dof_trials.py` writes the SKEL skel page for the layout run itself.
- Demo viewer (`viz/knee_viz/viewers/demo.py`, `templates/demo.html`):
  - `DemoScene` has three new fields, `fps` (default 30), `radius` (default `SIM_RADIUS`, the old constants) and `page` (default None). With the defaults the payload is the same as before.
  - New `scene_from_layout(folder, R_W_anat0, hip_W, fps, phase, spans, page)` moves the layout scene rigidly into the demo's room frame W, so that the pose-0 femur frame gets the scenario's axes and the hip sits at `HIP_W`.
    - Bone lengths come from the npz joints (0.4161 m and 0.4305 m on SKEL male, the same as `check_export.py`).
    - The skin radius is the median tattoo distance from the bone axis (SKEL: 0.0759 m thigh, 0.0732 m shank).
  - The page takes `lede`, `footer` and `room: false` (no table, torso or other leg) from the payload when they are present.
    - The table goes because with `exam_fixed_hip` the shank hangs down at 90° and would pass through it: tattoos reach z = -0.21 m.
    - Phase shading also matches `reference` and `drawer`. The simulated scene has neither name, so its shading is unchanged.
- `run_demo.py --layout <folder>`:
  - Applies `marker_corruption.add_camera_noise` (sim/scenario.NOISE, depth along camera z, seed `--seed`) to the true tattoo centres.
  - Runs the oracle calibration (`clean_points='all'`, as the default demo) and writes `dof.png` and `errors.png` through `knee_viz report`.
  - Writes the demo viewer with `scene_from_layout`. Phases come from `EXAM_PHASES` or the calibration holds, through the new `motion_presets.phase_frames`.
  - Without `--layout` the script does what it did before.
- `sim/tattoo_layout.py`: `layout_trial` and `LAYOUT_NOTE` moved here from `scripts/make_skel6dof_trials.py`, so the script, `run_demo.py` and the tests share them.
  - The moved code is unchanged.
  - The script's output is byte-identical: after the move, `make_skel6dof_trials.py --npz ...exam_fixed_hip_male_right_seed0.npz` again, then `cmp` against a copy made before. Every CSV, npz, PNG and JSON (except `run.json`) of both runs and trials is identical.
- `sim/motion_presets.py`: `phase_frames(phases, fps)` gives (name, first frame, end frame) with the presets' frame counts.
- Docs: `README.md` (Blender optional for the scene step, `--no-blender`), `docs/SKEL_6DOF.md` (How to run without Blender, the SKEL pages), `calibrated_kabsch/README.md` (`run_demo --layout`, `--no-blender`). `MILESTONES.md`: M3b, and M11 step 6 (the `knee_viz preview` command, user request).
- Tests:
  - `ckt/sim/test_run_knee_bend.py`: 7 tests, steps recorded instead of run, so no SKEL and no Blender.
  - `ckt/sim/test_tattoo_layout.py`: 3, new for `tattoo_layout`.
  - `test_motion_table.py`: +1, `phase_frames`.
  - `viz/tests/viewers/test_skel.py`: +2, the layout report and payload.
  - `test_demo.py`: +4, `scene_from_layout` (the camera-frame markers land on the room positions to 1e-8 and T_FT is unchanged to 1e-9), the layout payload, the defaults, and `run_demo.motion_phases`.
  - New stand-in fixture `golden_inputs.layout_inputs`, not a golden.

SKEL exports (male right, no Blender; script `<scratchpad>/skel_exports.sh`, all from the repo root with `.venv/bin/python`):
- `run_knee_bend.py male right` (no flag; Blender is not installed): printed the "Blender not found" line, exported, `check_export.py` "All checks passed.", then skipped step 3/3. `output/knee_bend/knee_bend_anim_male_right.npz` (46 poses, skin 691 verts, bones 6283 verts). 1.88 s.
- `run_knee_bend.py male right --motion exam --sta configs/sta_default.json --no-blender`: truth check largest 8.5e-14 deg, 4.4e-13 mm. Checks passed, largest STA displacement 24.04 mm (ASSUMED amplitudes). 4.68 s.
- `write_motion_preset.py exam --hip-per-knee 0 --out output/skel6dof/motion/exam_fixed_hip.csv`, then `run_knee_bend.py male right --motion output/skel6dof/motion/exam_fixed_hip.csv --sta configs/sta_default.json --no-blender`: truth check 1.3e-13 deg, 3.2e-13 mm. Checks passed, largest STA displacement 38.62 mm. 4.04 s.
- The multi-pose page also needs the holds, so they were made with the commands of `docs/MULTI_POSE_CALIBRATION.md` ("Data"): `write_motion_preset.py calibration_holds`, `knee_bend_export.py ... --motion output/skel6dof/motion/calibration_holds.csv`, then `make_skel6dof.py ... --motion calibration_holds --seed 0 --sta configs/sta_default.json`. 85 frames, truth check 1.3e-13 deg, 4.4e-13 mm, `check_export.py` passed.
- Everything is under `output/` (git-ignored). `git status` lists no file from `output/` or `models/` and no npz.

SKEL runs (synthetic; SKEL skinning plus ASSUMED STA amplitudes; TRACKING-ONLY oracle calibration):
- `make_skel6dof_trials.py` on both files. Largest |error| over 160 frames (flexion, varus, IE deg; ML, AP, PD mm):
  - exam, dense: 0.791, 2.841, 5.218, 10.333, 26.636, 15.482.
  - exam, layout: not possible ("only 0 visible FEMUR candidates"), as in deviation 8 of `docs/SKEL_6DOF.md`.
  - exam_fixed_hip, dense: 9.118, 1.954, 3.841, 6.600, 19.009, 17.558.
  - exam_fixed_hip, layout: 11.525, 0.712, 5.472, 16.680, 9.804, 30.987.
  - These match the 2026-12-07 table in `docs/SKEL_6DOF.md` to its two decimals.
- `run_demo.py --layout output/skel6dof/trials/layout_skel6dof_exam_fixed_hip_male_right_seed0`: 160/160 OK, 10 depth outliers, seed 0.
  - Flexion |error| median / max: estimation 3.05 / 11.53 deg (equal to the layout run), tracking 1.48 / 2.55, total 4.83 / 13.41.
  - The largest tracking medians: IE 5.53 deg, ML 8.98 mm. They come from the assumed `scenario.NOISE` on 8 tattoos per segment at 0.59 to 0.79 m.
- `make_robust_viewer.py` (default npz `skel6dof_exam_male_right_seed0.npz`): 160 frames OK for every preset in all 5 scenarios. Page 8.8 MB, 6.04 s.
- `make_multi_pose_viewer.py` (default SKEL files): 29 variants on each of the 3 trials. Page 9.7 MB, 11.48 s. Before M3b it stopped on the missing holds file.

Offline check (headless Chrome, every host NOTFOUND, a dead proxy; `<scratchpad>/offline_check.sh`):
- SKEL demo: 1 canvas, 2 SVGs. SKEL skel: 1 canvas, 3 SVGs, no camera panel. SKEL robust: 1 canvas, 6 SVGs. SKEL multi-pose: 1 canvas, 5 SVGs. No console error on any of them, after the x-axis fix.
- Unchanged paths: the default `run_demo.py` page has 1 canvas and 2 SVGs. A rendered stand-in skel page (golden inputs, rebuilt in the scratchpad) has 1 canvas, 8 SVGs and the camera panel; its only console line is a GL performance note.
- Screenshots of the two SKEL layout pages show the SKEL meshes (skel page), and the leg with camera rays and phase ticks at 10 fps (demo page).

SKEL tests: all 5 that skipped since M0 now run and pass:
- `data/test_skel.py::test_flexion_matches_knee_deg`
- `data/test_skel.py::test_dense_trial_runs_on_skel`
- `sim/test_motion_table.py::test_knee_bend_preset_matches_the_skel_export`
- `sim/test_skel6dof_on_skel.py::test_truth_is_exact_on_skel`
- `sim/test_skel6dof_on_skel.py::test_only_the_tibia_chain_moved_on_skel`

`skel_npz_path` picks `output/knee_bend/knee_bend_anim_male_right.npz`. `skel6dof_skel_path` picks `output/skel6dof/skel6dof_calibration_holds_male_right_seed0.npz`, the first SKEL 6-DOF file by name.

Without exports they still skip: the tracked and new files (`git ls-files -co --exclude-standard`) were copied to the scratchpad, with no `output/` and no `models/`. Then `PYTHONPATH=<copy>/calibrated_kabsch:<copy>/viz .venv/bin/python -m pytest -q -rs calibrated_kabsch/tests` ran in the copy, where `paths.REPO` is the copy. It gave 626 passed, 5 skipped: the same 5 tests, with their "no SKEL export" messages. `viz/tests` there: 92 passed. Every new test uses the stand-in, so CI stays on the stand-in.

Review: the project `reviewer` agent ran `make check` (631, 154, 92 passed), `make regression` (4 passed) and the architecture tests. It found the goldens unchanged and nothing from `output/`, `models/` or any npz in `git status`.
- Its 3 blocking items concerned this entry: it read the diff before these results were written, and the plan's `--npz`. That is answered by the results and commands above, the "Plan vs code" note, and the no-output check.
- Fixed:
  - 4: `skel.chain_line` helper instead of a conditional inside the list.
  - 5: a comment on why a layout trial's `spec.json` serves as the camera intrinsics. The layout tests build the footer from it.
  - 7: `tattoo_layout.LAYOUT_FPS` instead of a bare 10.0.
  - 9: `run_demo.py` drops `LAYOUT_NOTE` by value, not `notes[1:]`.
  - 10: `trial_segments` inlined.
  - 11: one `SHADED` pattern in `demo.html`.
- Not changed:
  - 6: `layout_stats` keeps `detected` and `slots`. They are true numbers and keep the `stats` keys the same for both kinds.
  - 8: no smoke test of `layout_demo`. It writes into `output/calibrated_kabsch/` (`paths.TRIALS`), and its parts are tested: `layout_trial`, `scene_from_layout`, `motion_phases`, the layout payload. It was run on SKEL above.
  - 12: `run_knee_bend.py` keeps `print`, like the rest of the script (a CLI entry point).
  - 13: the stand-in layout lede already says "stand-in mesh, not SKEL", and the page's scope line is the run label.
  - 14: no issue.
- After the fixes: the pages were rebuilt (`run_demo.py --layout ...`, `knee_viz report <layout run>`, `run_demo.py`), and the offline check again shows no console errors.

Commands and results (final code):
- `make check`: exit 0, 39.6 s wall.
  - `ruff check .`: "All checks passed!". `ruff format --check .`: "200 files already formatted".
  - calibrated_kabsch 631 passed, 0 skipped (26.30 s). marker_tracking 154 passed. viz 92 passed (12.28 s).
- Test counts:
  - calibrated_kabsch: 631 = 615 + 7 + 1 + 3 new tests + the 5 SKEL tests that used to skip.
  - viz: 92 = 86 + 2 + 4.
- `make regression`: 4 passed (2.74 s). `pytest viz/tests/viewers/test_golden.py`: 5 passed, no golden re-recorded.

CI (recorded in M4): `0a63ce1` (M3b), `gh run view 50020516083`: success, 1m16s.
- `ruff check .`: "All checks passed!". `ruff format --check .`: "200 files already formatted".
- calibrated_kabsch 626 passed, 5 skipped (34.23 s). marker_tracking 154 passed (0.45 s). viz 92 passed (18.56 s).
- The 5 skips are the SKEL tests: the runner has no SKEL exports, so CI runs on the stand-in, as planned. 626 + 5 = 631, the local count.

Open the rebuilt SKEL pages (from the repo root; synthetic, ASSUMED STA amplitudes, TRACKING-ONLY):
- demo: `open output/calibrated_kabsch/runs/demo_layout_skel6dof_exam_fixed_hip_male_right_seed0/oracle/viewer.html`
- skel: `open output/skel6dof/runs/layout_skel6dof_exam_fixed_hip_male_right_seed0/oracle/viewer.html`
- robust: `open output/robust_viewer/skel6dof_exam_male_right_seed0/robust_viewer.html`
- multi-pose: `open output/multi_pose_viewer/multi_pose_viewer.html`

Open issues:
- The skel page on SKEL has no camera images and no tracking error, because Blender is still not installed. The rendered path is covered only by the faked render folder in the tests, as before.
- The SKEL demo draws bones and skin as the simulated scene's simple shapes. The SKEL meshes are on the skel page. Its tracking error is `scenario.NOISE` on the true centres, with no occlusion, dropout or tracker.
- The skel page and the demo use `exam_fixed_hip`. The exam with the heel slide has no layout trial (deviation 8).
- Small wording: the skel page's tile still says "how far the femur moves during the bend" for an exam. The chain line says "SKEL npz" for a stand-in too, as before M3b.
- `exam_fixed_hip` on SKEL has a largest STA displacement of 38.62 mm (`check_export.py`). `docs/SKEL_6DOF.md` gives "about 24 mm (SKEL)" for the exam, which this run also gives (24.04 mm). The doc does not cover the fixed-hip file.
- Deferred from the Phase 1 review, unchanged: the run-folder format number (M4), `Calibration.reference_frame` (M11), the CI tolerance helper.

Next: M4 Dataset shards, with the deferred run-folder format number.

### Phase 1 review (2026-12-17)

Scope: everything since `a32a3b8`, Phase 0 and Phase 1 together (M0 to M3), reviewed at `d4df082`, as the user asked.

The user asked for three commits:
1. The `/code-review` fixes, as they were.
2. The two bugs the `/simplify` reviewers found.
3. The `/simplify` cleanups. Rule: an item that changes a viewer golden or the `make regression` output is dropped and noted here instead.

`/code-review` (level high, `a32a3b8..HEAD`) found 4 issues. All are fixed in `7da74e8`:
1. `diagnostics.rms_over_tattoos` counted NaN vectors in its denominator. A failed fit, a missing true bone frame or a tattoo without P0 gave 0 mm instead of NaN. Now it counts only finite vectors.
2. The multi-pose viewer raised a KeyError when no frame of a run had a first pass: `results_table` then leaves `flexion_first_pass_deg` out. The page now gets NaN.
3. A seen tattoo without P0 was reported as KEPT with weight 1. Now it has its own reason, NOT_CALIBRATED (code 6), and `detection_counts` leaves it out.
4. `pipeline.write` into an existing folder left the earlier run's tables behind (truth, error split, marker errors). `read()` then drew them as if they were current. Now `run_folder.remove_written_files` deletes the data files of an earlier run first. Figures stay until `knee_viz report` runs again.

Each has a test (`test_diagnostics.py`: 2, `test_run_folder.py`: 1, `test_multi_pose.py`: 1). The robust golden was re-recorded: only `payload_sha256` and the `reasons` digest changed, and the other three goldens are identical.

`/simplify`: four read-only review agents, one each for reuse, simplification, efficiency and altitude.

They found two bugs, fixed in `3c17c78`:
1. The robust page's weight heatmap still drew "no P0" tattoos as weight 0, because the template special-cased code 5 only. Now the weight is NaN for every tattoo the fit did not consider: not seen, not calibrated, or its segment fit failed. The page reads the NaN, so the code-number checks are gone. `detection_counts` counts tattoos with a finite weight and no longer takes the reason codes.
2. Tattoos of a failed segment fit were still KEPT with weight 1. Now they get reason FIT_FAILED (code 7) and weight NaN. The fit counts as failed where the fitted motion M is not finite.

The tests changed with them: `test_diagnostics.py` (failed fit, NaN weights) and `test_robust.py` (one short label per reason code, no code number in the template). The robust golden was re-recorded: only `reasons` changed. Its inputs have no unseen, uncalibrated or failed tattoos.

Cleanups applied in `2416c62`. None changed a golden or the regression, so the rule dropped nothing:
- Viewers:
  - `flat12`, the truth block, the tattoo block, the knee reference and the first run's trial and diagnostics are shared helpers in `viewers/payload.py`. They were copied between `robust.py` and `multi_pose.py`.
  - `dof_summary` uses `evaluation.metrics.summary`.
- Library instead of copies:
  - `sim/scenario.phase_spans` was in `run_demo.py` and copied into the golden inputs.
  - `data/skel.marker_vertex_indices` and `markers_from_vertices` were in `make_robust_viewer.py`. The golden copy had lost the exact-match check.
  - The golden inputs now hash with `page.payload_text`, and the `written` wrapper is gone.
- Scripts:
  - `make_robust_viewer.py` and `compare_robust.py` copy trials with `dataclasses.replace`. The field-by-field copy dropped `calib_snapshot`, `landmarks` and `calib_poses`.
  - `compare_multi_pose.py` uses `diagnostics.pose_spread`.
  - Both compare scripts use `metrics.summary`.
- Speed:
  - `diagnostics.pregate_changes_mm` handles all frames that share a set of seen tattoos at once, instead of frame by frame.
  - `payload.rounded` and `mat12_list` round once instead of per entry.
  - Test inputs write uncompressed npz files: `make_standin_npz` and `save_npz` take `compressed=`, default True.
  - I did not time these steps one by one.
- Tests: `test_payload.py` (5, new for `payload.py`), plus one test each for the pre-gate measure (bit-identical to core `median_distance_changes_mm` frame by frame, with unseen and uncalibrated tattoos), the vertex helpers, `phase_spans`, and the two `compressed=False` writers.
- How I checked that nothing changed:
  - All four goldens pass without a re-record, and `make regression` gives 4 passed.
  - On a small multi-pose run, I compared the old (`HEAD`) and new versions of `summary_table` (both scripts) and `calibration_summary`. The CSV and JSON text was identical.
  - `run_demo.py`: `viewer.html` and `web/data.json` have the same sha256 as before.
  - `make_robust_viewer.py` on the stand-in npz: the page data equals the page built at `3c17c78` in a temporary worktree, except one provenance note. That note prints the npz path relative to the repo, and in the worktree the npz lies outside that repo.

Not applied (not on the agreed list, or for a later milestone):
- Altitude:
  - The diagnostics re-derive which tattoos the fit used. Core could record per-segment weights or a status in `PoseResult` instead. For now a failed fit is read from M, which core already stores.
  - `results_table` could always write the first-pass column. That would change `estimates.csv` for multi-pose runs where every frame failed, so the viewer fallback stays.
  - Run folder: a file manifest or a format number in `run.json`, or clearing the whole folder (figures too) on a new write. Candidate for M4, which changes the run folder anyway.
  - One shared CI tolerance helper. Today the golden CI mode compares hashed leaves by size only, so CI checks viewer payloads only loosely; the exact check is local.
  - A `Calibration.reference_frame(seg)` method instead of the `isinstance` check in `diagnostics.reference_frames`. Needed when M11 adds a pose-dependent calibration; otherwise X and the absorbed slide would be wrong for it.
  - Viewers read a run folder several times. They could take the trial folder from the script and read each run once.
- Reuse:
  - `diagnostics.knee_pose_errors` repeats `metrics.pose_errors`.
  - `tracked_world` is in both `demo.py` and `skel.py`, and `demo.pose12` repeats `mat12`.
  - One phase-range helper in `motion_presets` for the two viewer scripts.
  - The stand-in, 6-DOF, STA, save chain appears in 5 places.
  - `skel.projected_axes` repeats the projection in `plots/rendered.py`.
  - Hard-coded hex colours in the compare scripts.
- Simplification:
  - The Makefile targets `data-smoke`, `exp-smoke`, `demo` and `demo-skel` call commands that M7 to M15 add. `CLAUDE.md` names `make demo`, so they stay.
  - The `[ -d viz ]` guards, and CI repeating the Makefile pins.
  - Unused fields in the golden input dataclasses.
  - Four AST import walkers in the architecture tests.
- Efficiency:
  - Two git subprocesses per `pipeline.write`.
  - `test_report.py` and `test_cli.py` draw the figures several times.
  - Payloads are rebuilt per test.
  - A batched `pose_weights` in core.

Checks on the final code (`2416c62`):
- `make check`: exit 0, 39.0 s wall.
  - `ruff check .`: "All checks passed!". `ruff format --check .`: "198 files already formatted".
  - calibrated_kabsch 615 passed, 5 skipped (26.56 s). marker_tracking 154 passed (0.40 s). viz 86 passed (11.35 s).
- `make check-fast`: exit 0, 38.3 s wall. calibrated_kabsch 615 passed, 5 skipped (25.52 s). marker_tracking 154 passed (0.42 s). viz 86 passed (11.67 s).
  - The machine had less load than at M3. Steam and the game showed 100.0 % and 26.6 % CPU in `ps` before the run.
- `make regression`: 4 passed (2.73 s).
- Test counts:
  - calibrated_kabsch: 615 = 607 + 3 (`7da74e8`) + 5 (`2416c62`).
  - viz: 86 = 80 + 1 (`7da74e8`) + 5 (`test_payload.py`).
- CI:
  - `d4df082` (M3), `gh run view 49914750194`: success. calibrated_kabsch 607 passed, 5 skipped (49.04 s). marker_tracking 154 passed. viz 80 passed (22.68 s).
  - `2416c62`, `gh run view 50013779682`: success. calibrated_kabsch 615 passed, 5 skipped (35.12 s). marker_tracking 154 passed (0.73 s). viz 86 passed (18.92 s).
  - Both suites stay under the 60 s fast-suite budget on the runner. That resolves the M3 open issue on the budget.

Open issues:
- M3 acceptance, the Wi-Fi-off human check: the user does it and reports back.
- Deferred items above, in particular the run-folder format (M4), `Calibration.reference_frame` (M11) and the CI tolerance helper.

Next: M4 Dataset shards.

### M3 Viewers, diagnostics, offline assets (2026-12-16)

Plan:
1. `.claude/settings.json` denies `gh pr create*`. Golden payloads first: `viz/tests/viewers/golden_inputs.py` builds small stand-in inputs (trial folders saved and read back, run folders). The unchanged `ck/report` builders record a digest of each of the four payloads into `viz/tests/viewers/golden/` before any viewer code moves.
2. `ck/evaluation/diagnostics.py` holds the viewer math: Q, P0, the fitted motion M, X = B @ inv(B0_used), skin motion against the frame where P0 was taken, fit residuals, robust weights and reasons, pose spread. `pipeline.write` writes `diagnostics.npz`; `data/run_folder.read_diagnostics` reads it.
3. `git mv` the viewers and templates to `viz/knee_viz/viewers/` and `viz/knee_viz/templates/`. Viewers read run folders, the trial folder named in `run.json`, and `diagnostics.npz`. Scripts save trial and run folders, then call the viewers. `knee_viz report` writes the skel viewer for rendered runs.
4. Vendor three.js 0.128.0 (with OrbitControls) and d3 7.9.0, each with its LICENSE, into `viz/knee_viz/static/vendor/`. Pages inline them; system fonts. `scripts/blender_import_knee.py` to `viz/blender/`. `ck/report/` is gone; tests and layer tables follow.
5. Acceptance: golden tests, `make check-fast`, `make regression`. Then the Phase 1 review (`/code-review`, `/simplify` on `a32a3b8..HEAD`), fixes, `make check`, `make regression`, tag `phase-1-done`.

What changed:
- `.claude/settings.json` denies `Bash(gh pr create*)`, next to `gh pr merge*`.
- Golden payloads, recorded before any viewer code moved:
  - `viz/tests/viewers/golden_inputs.py` builds small stand-in inputs for the four viewers.
    - demo: `scenario.simulate(fps=10, seed=0)`.
    - skel: a 16-frame knee bend with a fake render folder. Tracked points are centres plus N(0, 0.5 mm) with about 10 % dropped, seed 0.
    - robust: `random_motion(seed=0, n_frames=30)` with STA, three scenarios, four presets.
    - multi_pose: holds at 4 fps, a noisy copy of them, four variants.
    - Trials are saved and read back. The run folders are written by `pipeline.write`.
  - `golden/{demo,skel,robust,multi_pose}.json` store the sha256 of the exact payload text and a digest tree. Long strings and long lists become `{sha256, size}`, and everything else stays as values.
  - `test_golden.py` compares exactly and names the first key that differs. With `CI=true`, numbers compare at rtol 1e-9 and hashed leaves by size only, as in the regression test. So the exact guard is the local run.
  - `record_golden.py` (`make golden-record`) re-records with the new viewers.
- `ck/evaluation/diagnostics.py` (new) holds the viewer math. `compute(trial, calib, results)` returns:
  - Per frame and tattoo: `Q`, `P0`, `residual_mm`, robust `weight` and `reason` (codes in `REASONS`), `pregate_change_mm`.
  - Per segment: fitted motion `M_<seg>`, `B0_used_<seg> = inv(M) @ B`, `residual_rms_mm_<seg>`, `scale_mm_<seg>`.
  - With truth: skin motion against the frame where P0 was taken, `GP0`, slide `X_<seg> = B @ inv(B0_used)`, `absorbed_rms_mm_<seg>`, `rot_err_deg`, `trans_err_mm`.
  - Multi-pose: `pose_weights` and the pose spread.
  - The `B0` of a multi-pose calibration is the average frame. The reference frame comes from `poses.reference_frames`, as in the old viewer.
- `pipeline.write` also writes `diagnostics.npz`. `ck/data/run_folder.py` has `DIAGNOSTICS` and `read_diagnostics`. On a pre-M3 folder, `read_diagnostics` says to run the trial again. The existing run files are unchanged (`make regression`).
- Viewers moved with `git mv` from `ck/report/*_viewer.py` to `viz/knee_viz/viewers/{skel,demo,robust,multi_pose}.py`. The templates moved to `viz/knee_viz/templates/`.
  - New `viewers/page.py` writes the inline page, the web folder and the vendor copies. New `viewers/payload.py` holds the shared payload helpers.
  - The viewers read the run folder, `diagnostics.npz` and the trial folder named in `run.json`.
  - The milestone says "run folders and `diagnostics.npz` only". The viewers also read the trial folder: the trial name, truth, the `corrupted` extras and rendered frames. That is data, not computation. The robust viewer reads its presets from `run.json`.
  - `skel.write_viewer(run_dir)` replaces the in-memory call. `knee_viz report` now writes `viewer.html` and `web/` for rendered runs, and the M2 warning is gone.
- `ck/report/` no longer exists:
  - `report/__init__.py` is removed.
  - The `report` row is gone from `tests/test_architecture.py`.
  - The `calibrated_kabsch.report` package data is gone from `calibrated_kabsch/pyproject.toml`.
- Offline assets in `viz/knee_viz/static/vendor/`:
  - three.js 0.128.0 (`three.min.js`, `OrbitControls.js`) and d3 7.9.0 (`d3.min.js`), each with its `LICENSE` (MIT, ISC).
  - `README.md` gives the sources and the sha256s. The npm tarballs matched the registry's sha512 integrity. The files are byte-identical to the cdn.jsdelivr files the pages loaded before.
  - Templates load `vendor/...`. `page.py` inlines the scripts into `viewer.html` and copies them into `web/vendor/`.
  - The Google Fonts links are gone. The CSS already fell back to `system-ui`.
  - `viz/pyproject.toml` package-data covers the templates and the vendor files. A built wheel contained them.
- `scripts/blender_import_knee.py` moved to `viz/blender/`. `run_knee_bend.py`, `README.md` and the `export_take.py` docstring point to the new path.
- Scripts:
  - `make_rendered_trial.py` calls `write_report(out)`, which draws the figures and the viewer.
  - `run_demo.py` uses `knee_viz.viewers.demo`.
  - `make_robust_viewer.py` and `make_multi_pose_viewer.py` save trial folders and run folders under `output/<viewer>/`, then build the page from them. The runs still use the in-memory trials, so the numbers do not change.
- Docs:
  - `calibrated_kabsch/README.md`: layout and run folder.
  - `docs/ROBUST_FIT.md` and `docs/MULTI_POSE_CALIBRATION.md`: offline pages, run folders, code paths.
  - `CLAUDE.md` Commands has the golden line. The `Makefile` has `golden-record`.
- Tests:
  - `ckt/evaluation/test_diagnostics.py`: 10 tests.
  - `viz/tests/viewers/`: `test_golden` 5, `test_page` 10, `test_multi_pose` 6 (moved from `ckt/report/`), `test_robust` 5, `test_skel` 3, `test_demo` 3.
  - In `test_skel`, `knee_viz report` on a rendered run writes `dof.png`, `errors.png`, `detection.png`, `frames.png` and `viewer.html`.
  - `viz/tests/test_architecture.py` covers the 7 new modules.

Golden recording, before the move:
- At `b8784c0`, the working tree differed from HEAD only in `.claude/settings.json`, `PROGRESS.md` and the new `viz/tests/viewers/` builders. A scratchpad script called the unmoved `ck/report` builders on the golden inputs.
- Golden file / payload size: demo 8.2 kB / 0.24 MB, skel 16.1 kB / 1.37 MB, robust 67.2 kB / 4.14 MB, multi_pose 36.9 kB / 4.55 MB.
- A second recording into another folder gave identical files.
- After the move, all four goldens pass exactly (`pytest viz/tests/viewers/test_golden.py`: 5 passed).
- One deliberate re-record: the skel page footer now names `knee_viz report (viz/knee_viz/viewers/skel.py)`. In the golden diff only `payload_sha256` and the `footer` digest changed.
- Mutation check: `residual_mm` in `diagnostics.py` was scaled by 1000.0001. The robust golden failed at `payload.scenarios[0].runs.off.residual_mm`. The code was restored afterwards.

Offline check, an automated stand-in for the human Wi-Fi-off check:
- Headless Chrome with every host mapped to NOTFOUND and a dead proxy loaded five pages:
  - `viewer.html` and `web/index.html` from `run_demo.py`.
  - The skel and multi-pose pages from the golden inputs.
  - The page from `make_robust_viewer.py` on the stand-in npz.
- Each page built one WebGL canvas and its d3 SVGs (2, 2, 8, 5 and 6), with no console error.
- Control: a page that loads three.js from cdn.jsdelivr, run with the same flags, had no canvas and logged "Uncaught ReferenceError: THREE is not defined".

Scripts run (stand-in, synthetic, ASSUMED STA amplitudes, TRACKING-ONLY oracle calibration):
- `run_demo.py`: "errors.png, dof.png, viewer.html, web/ (no real-camera section: run make_rigid_trial.py first)". The run folder has `diagnostics.npz` (1.0 MB, 360 frames).
- `make_robust_viewer.py --npz output/skel6dof/skel6dof_exam_fixed_hip_standin_right_seed0.npz`:
  - 160 frames OK for each of the 8 presets in each of the 5 scenarios.
  - The page is 25.0 MB. The script took 27.8 s.
  - `trials/gross/trial.json` holds 54 corrupted pairs.
- `make_multi_pose_viewer.py` stopped: `output/skel6dof/skel6dof_calibration_holds_male_right_seed0.npz` is missing. It needs a SKEL export that this machine does not have, as before M3. The golden test and the offline check cover the multi-pose page.
- `make_rendered_trial.py` needs Blender. The fake render folder in the tests covers its viewer chain.

Commands and results (final code):
- `make check-fast`: exit 0, 150 s wall.
  - `ruff check .`: "All checks passed!". `ruff format --check .`: "197 files already formatted".
  - calibrated_kabsch 607 passed, 5 skipped (99.15 s). marker_tracking 154 passed (1.32 s). viz 80 passed (46.54 s).
- calibrated_kabsch has 607 tests, M2 had 614:
  - +10 `test_diagnostics.py`, +3 architecture cases for `diagnostics.py`.
  - -15 architecture cases for the five `report` modules, -5 moved multi-pose viewer tests.
- viz has 80 tests, M2 had 34: +32 viewer tests, +14 architecture cases.
- `make regression`: 4 passed (18.16 s).
- Timing: a game and Steam ran on the Mac during these runs, each at 40 to 60 % CPU in `ps`. A/B under the same load, with the M2 code in a detached worktree at `b8784c0`:
  - calibrated_kabsch fast suite: 102.20 s at M2, 104.63 s now.
  - viz fast suite: 30.14 s (34 tests) at M2, 55.93 s (80 tests) now.
  - `pytest viz/tests/viewers --durations=8`: robust golden 5.2 s, multi-pose golden 4.0 s, rendered-report test 3.5 s.
  - M2 ran without load: 29.67 s and 8.13 s. CI is the unloaded reference.

Review: the project `reviewer` agent found 1 blocking and 7 non-blocking issues.
- Fixed:
  1. Blocking: `calibrated_kabsch/pyproject.toml` still listed package data for `calibrated_kabsch.report`. Removed. A rebuilt wheel has 71 modules and no `report` or HTML file.
  8. `diagnostics.NAN_T` is now read-only.
- Recorded here instead of changed:
  2. The golden CI mode is weaker. See above. `make check-fast` runs locally without `CI`.
  3. The viewers also read the trial folder. See above.
  4. The human Wi-Fi-off check. The headless check is above, and the human check is an open issue below.
- Not changed:
  5. `calibrated_kabsch.report` still appears in a test fixture and in a docstring. The fixture must name a forbidden import, and the docstring describes pre-M2 code.
  6. `docs/plan/CODE_AUDIT.md` and `docs/SKEL_6DOF_CHANGES.md` name the old paths as history.
  7. The offline assert is only in `test_multi_pose`. `test_page.py::test_template_loads_nothing_from_the_network` already covers all four templates.

Open issues:
- Human acceptance check: open the pages with Wi-Fi off and turn the 3D view. I did not do it. The pages:
  - `output/calibrated_kabsch/runs/demo_scenario/oracle/viewer.html`
  - `output/robust_viewer/skel6dof_exam_fixed_hip_standin_right_seed0/robust_viewer.html`
  - `output/m3_offline_check/multi_pose_viewer.html`
  - `output/m3_offline_check/skel_inputs/standin_right/runs/oracle/viewer.html`
- Run folders written before M3 have no `diagnostics.npz`. The viewers refuse them with "run the trial again".
- `diagnostics.npz` is 1.0 MB for the 360-frame demo run and is written for every run.
- Fast-suite budget (60 s): over budget on this loaded machine. CI gives the unloaded time. If CI is over budget, mark the robust and multi-pose goldens `slow` or shrink their inputs.
- Blender is still not installed. The skel viewer was checked only with a fake render folder.

Next: Phase 1 review, then M4 Dataset shards.

### M2 viz package skeleton (2026-12-16)

Plan:
1. `viz/pyproject.toml` (package `knee_viz`) and `git mv` of `ck/report/{style,plots,rendered,write}.py` to `viz/knee_viz/{style.py, plots/run.py, plots/rendered.py, report.py}`. The four viewers stay in `ck/report/` until M3.
2. The run folder carries every number the figures draw. `pipeline.write` adds `truth.csv`, `marker_errors.csv`, `bone_frames.npz` and two `run.json` keys. New `ck/data/run_folder.py` holds the file names and a reader. The existing files stay byte-identical.
3. `cli.py run` writes data only (`--no-report` goes). `python -m knee_viz report <run_dir>` draws from the run folder, plus the trial folder for rendered trials. `make run TRIAL=<name>` calls both. Scripts that drew figures call `knee_viz.report.write_report`.
4. Architecture tests in both directions. The figure tests move to `viz/tests/`. CI and `make setup` already install `viz` when it exists.
5. Acceptance: the before/after file lists and PNG bytes of the stand-in runs recorded at `98570c5` (scratchpad), plus `make check-fast` and `make regression`.

What changed:
- `viz/` is a new package, `knee_viz` (`viz/pyproject.toml`; it depends on calibrated_kabsch, numpy, pandas, matplotlib and adds no new dependency).
  - Moved with `git mv`: `style.py`, `plots/run.py` (was `report/plots.py`), `plots/rendered.py` and `report.py` (was `report/write.py`).
  - New: `cli.py` and `__main__.py`. `python -m knee_viz report <run folder | trial/run>` writes into the run folder. An older run folder exits with "run the trial again".
  - `report.write_report(run_dir)` takes a folder, no longer a `RunResult`. `rendered.notes(segment_map, calibrated_ids)` replaces `notes(trial, calib)`.
- `ck/data/run_folder.py` (new) holds the file names of a run folder and `read()` / `read_bone_frames()`. CSVs are read with `float_precision='round_trip'`, so the floats come back exactly. `read` refuses a `run.json` without `trial_source`, which marks a run folder from before M2: there the missing `truth.csv` would otherwise look like "no truth".
- `pipeline.write` also writes what the figures draw:
  - `truth.csv`: frame, `knee_deg` when the trial has it, and the six true DOF.
  - `marker_errors.csv`: frame, `median_mm`, `max_mm`, only with the error split.
  - `bone_frames.npz`: `frame`, `B_F`, `B_T`, NaN where the status is not OK.
  - `run.json` keys `trial_source` and `tattoos_per_segment`. `trial_folder` is now stored absolute, so `knee_viz` finds it from any working directory.
  - New helpers `pipeline.truth_table` and `pipeline.bone_frames`. The existing files are written as before, now through the `run_folder` name constants.
- `cli.py`: `run_trial` lost `report` and `notes`, `--no-report` is gone, and `run` prints the `knee_viz` command. The layer table (`tests/test_architecture.py`) no longer allows `cli -> report`.
- Scripts: `make_synth_trial.py`, `make_dense_trial.py`, `make_skel6dof_trials.py` and `make_rendered_trial.py` call `knee_viz.report.write_report(run folder)` after the run. `compare_multi_pose.py` and `compare_robust.py` take `knee_viz.style`, `make_rigid_trial.py` and `run_demo.py` take `knee_viz.plots.run`.
- `make_rendered_trial.py` still calls `report.skel_viewer.write_viewer` with the in-memory result. The viewers stay in `ck/report/` until M3.
- `Makefile`: `make run TRIAL=<name> [RUN=oracle]`, default settings only. `CLAUDE.md` Commands lists it. `calibrated_kabsch/README.md`: setup, run commands, layout, layer table with the `knee_viz` row, run-folder files, and where a new figure goes. Docstrings in `report/__init__.py`, `evaluation/__init__.py` and the `skel_viewer` page footer are updated.
- Tests:
  - `ckt/test_architecture.py::test_never_imports_knee_viz`: every module of the package, AST check.
  - `viz/tests/test_architecture.py`: `knee_viz` imports only `calibrated_kabsch.core`, `.data`, `.evaluation` and `.paths`, the check is checked on a forbidden sample, and nothing prints except `cli.py`.
  - `ckt/data/test_run_folder.py` (10 tests): exact round trip, truth table, bone frames NaN on a failed frame, no truth, no true points, no `knee_deg`, older folder, absolute `trial_folder`.
  - `viz/tests/test_report.py` (9): includes `test_figures_equal_the_ones_drawn_from_memory`, where `dof.png` and `errors.png` from the files have the same bytes as when drawn from the `RunResult` the old way.
  - `viz/tests/test_cli.py` (5), `viz/tests/plots/test_rendered.py` (2).
  - Moved: `tests/report/test_plots.py` became `viz/tests/plots/test_run.py`, which gained a test for the rejected-count lines. `test_robust_cli.py::test_report_draws_with_rejected_counts` became `viz/tests/test_report.py::test_robust_run_draws`. The scenario has no outliers, so that run rejects nothing; the plot-level test draws non-zero counts.
  - `test_multi_pose_pipeline.py` lost `--no-report` and now asserts the CLI writes no PNG.

Acceptance (stand-in, synthetic, ASSUMED STA amplitudes, TRACKING-ONLY oracle calibration):
- Before, at `98570c5`, unchanged code:
  - `write_motion_preset.py exam --hip-per-knee 0 --out output/skel6dof/motion/exam_fixed_hip.csv`.
  - `make_standin_npz.py --motion output/skel6dof/motion/exam_fixed_hip.csv`.
  - `scripts/make_skel6dof.py --npz output/skel6dof/skel_export_exam_fixed_hip_standin_right.npz --motion output/skel6dof/motion/exam_fixed_hip.csv --sta configs/sta_default.json --seed 0`.
  - `make_skel6dof_trials.py --npz output/skel6dof/skel6dof_exam_fixed_hip_standin_right_seed0.npz`, which runs the dense and the layout trial.
  - `python -m calibrated_kabsch run --trial output/skel6dof/trials/layout_skel6dof_exam_fixed_hip_standin_right_seed0`.
  - All three run folders were copied to the scratchpad.
- After, final code: the same two run commands, then `python -m knee_viz report layout_skel6dof_exam_fixed_hip_standin_right_seed0/oracle`.
- Result:
  - Figure names are identical: dense `dof.png`; layout `dof.png`, `errors.png`; CLI `dof.png`, `errors.png`.
  - Compared with `cmp`, every PNG and every file that existed before is byte-identical, except `run.json`. There, `created` and `git_dirty` changed, `trial_folder` changed in the CLI run (now absolute), and `trial_source` and `tattoos_per_segment` were added.
  - New files: `truth.csv` and `bone_frames.npz` in all three runs, `marker_errors.csv` in the two layout runs.
  - After the CLI run alone the folder had no PNG.
- An earlier dense trial from `make_dense_trial.py --npz <scratchpad>/standin_male_right.npz` was labelled "SKEL male": `data/skel.gender_of` reads the gender from the file name. It was deleted and not used. Stand-in files must be named `..._standin_<side>.npz`.

Other checks:
- `make run` without `TRIAL` prints the usage and exits 2.
- `make_synth_trial.py --noise-mm 1.7`, then `make run TRIAL=synth_all_noise1.7mm RUN=make_check`: data, then `dof.png`. The trial has no true points, so there is no `errors.png`, as before.
- `run_demo.py` ran end to end and wrote "errors.png, dof.png, viewer.html, web/ (no real-camera section: run make_rigid_trial.py first)".
- `--help` of all 8 changed scripts: exit 0. `make_rendered_trial.py` (needs Blender), `make_rigid_trial.py` (needs a real recording) and the compare scripts (need SKEL exports) were not run in full.

Commands and results (final code):
- `make check-fast`: exit 0, 38.9 s wall. `ruff check .` "All checks passed!", `ruff format --check .` "183 files already formatted". calibrated_kabsch 614 passed, 5 skipped (29.67 s). marker_tracking 154 passed. viz 34 passed (8.13 s).
- calibrated_kabsch 614 vs M1's 537:
  - +69 architecture cases: 75 new `test_never_imports_knee_viz` cases, +2 layer and print cases for `run_folder.py`, -8 for the four modules that left the package.
  - +10 `test_run_folder.py`.
  - -2 moved tests.
- `make regression`: 4 passed.

Review: the project `reviewer` agent ran `make check-fast` (exit 0) and `make regression` (4 passed). Acceptance met, nothing blocking, 7 minor findings:
- Fixed:
  1. The CLI path gives no 3D viewer for rendered runs. `write_report` now logs a warning in that branch, and the open issue is below.
  2. A relative `trial_folder` silently skipped the rendered figures. It is now stored absolute, with a warning when the folder is gone and a test.
  3. Run folders from before M2 raised a bare KeyError. They are now refused with a clear message, with tests in data and cli.
  4. The rendered branch had no test. Added unit tests for `calibrated_ids`, `rendered.notes` and `plot_detection`, and a test that a non-rendered trial folder gives the generic figures without warnings. `plot_frames` stays untested: it needs rendered frames, which need Blender.
  6. The `truth_table` docstring now gives the units of `knee_deg`.
- Not changed:
  5. Docstring note on the viewer: covered by fix 1.
  7. The `make run` comment already says "default settings".

CI: run on `80dd18d` (`gh run view 49897239398`): success. `ruff check .` "All checks passed!", `ruff format --check .` "183 files already formatted", calibrated_kabsch 614 passed, 5 skipped (68.32 s on the runner), marker_tracking 154 passed, viz 34 passed (25.59 s), `pip install -e viz` included.

Open issues:
- Rendered trials: between M2 and M3 only `make_rendered_trial.py` writes `viewer.html`. `python -m calibrated_kabsch run` plus `knee_viz report` gives the figures without the viewer and logs a warning. M3 moves the skel viewer to `knee_viz/viewers/` and has it read `bone_frames.npz`.
- The rendered branch of `write_report` (`detection.png`, `frames.png`) was not run end to end: Blender is not installed.
- `calibrated_kabsch` tests import `compare_multi_pose.py`, which now imports `knee_viz.style`. So the calibrated_kabsch suite needs `viz` installed. `make setup` and CI install it.

Next: M3 viewers, diagnostics, offline assets.

### M1b Separate-branch policy (2026-12-16)

Policy (user decision): this branch stays fully separate. Nothing merges into `skel-6dof` or `main` until the user decides. No new PRs.

What changed:
- PR #1 (Phase 0 into `skel-6dof`): `gh pr ready 1 --undo` turned it into a draft. `gh pr comment 1` added "Review window only, not for merging during the sprint." Checked with `gh pr view 1 --json isDraft,state,comments`: `isDraft` true, `state` OPEN, the comment is listed.
- `.claude/settings.json`: `Bash(gh pr merge*)` added to `deny`. The file still parses (`json.load`).
- `CLAUDE.md` (Workflow step 7, Git), `docs/plan/MILESTONES.md` (header), `docs/plan/MASTER_PLAN.md` section 12, renamed "Branch and tag strategy": no new PRs and no merges. At each phase end, run `/code-review` and `/simplify`, record both here, then push an annotated tag `phase-<n>-done` on the last milestone commit of the phase.
- The phase ends are M1, M3, M7, M11, M14 and M15. The old section 12 list (M1, M3, M7, M11, M15) skipped M14, the last milestone of Phase 4 in `MILESTONES.md`. One tag per phase needs M14 as well, so it is in the list now.
- Tag `phase-0-done` (annotated) on `8b89a8d`, the last M1 commit, pushed with this commit. This log has no `/code-review` or `/simplify` run for Phase 0; M1 had the `reviewer` agent only. The tag was set at once, on the user's instruction.
- `.git-blame-ignore-revs`: not added. No M1 commit only reformats code. `60611f5` combines `ruff format` (148 files) with hand fixes: B905 `strict=True`, logging, `sim/multi_pose_study.py`, `pipeline.write`. `8b89a8d` touches only `ci.yml` and this file. Ignoring `60611f5` in blame would hide real changes.

Commands and results: `make check-fast`: exit 0, calibrated_kabsch 537 passed, 5 skipped (29.82 s), marker_tracking 154 passed. No code changed, so `make regression` was not rerun.

Next: M2 viz package skeleton.

### M1 Lint and hygiene (2026-12-16)

Plan:
1. Untrack the egg-info. Set ruff `src`, then `ruff check --fix` and `ruff format`; fix B905, B904, F401, F841 and the rest by hand. Drop the M0 `extend-ignore`, restore `ruff format --check` in `make lint`.
2. CI tolerance (user decision): `assert_allclose(rtol=1e-9, atol=1e-12)` with `CI=true`, byte-exact locally, in `test_regression.py` and `test_robust_estimate.py`.
3. Library prints to `logging` in `sim/standin.py`, `sim/tattoo_layout.py`, `marker_tracking/run.py`, `camera_to_world.py`, `check_take.py`; CLI output keeps prints.
4. Move the shared builders of `scripts/compare_multi_pose.py` into a package module; `make_multi_pose_viewer.py` imports that.
5. `pipeline.write`: `config_hash` and `git_dirty` in `run.json`, with tests. Then `make check-fast`, `make regression`, reviewer, commit, push, Phase 0 PR into `skel-6dof`.

What changed:
- Egg-info: `git rm -r --cached calibrated_kabsch/calibrated_kabsch.egg-info` (CA-02). `*.egg-info/` was already in `.gitignore` since M0.
- `pyproject.toml` (root): `src = [".", "calibrated_kabsch", "marker_tracking", "viz"]`, the M0 `extend-ignore` list removed. Added `[tool.ruff.lint.flake8-bugbear] extend-immutable-calls` for `RunConfig` and `MultiPoseConfig`, which are frozen dataclasses, so B008 does not apply. `Makefile lint` runs `ruff format --check .` again.
- Lint: with `src` set, `.venv/bin/ruff check . --no-cache --statistics` reported 85 findings: B905 38, I001 24, SIM115 4, F401 4, B008 3, B904 3, SIM300 3, E731 2, W292 2, SIM401 1, F841 1. The M0 count of 122 came from `--isolated`, which ignored `src`, so 37 of its I001 findings were wrong groupings. `ruff check --fix` and `ruff format` fixed I001, F401, SIM300 and W292, and reformatted 148 of 170 files. Fixed by hand:
  - B905: `strict=True` on 37 `zip` calls (the lengths are equal by construction). `itertools.pairwise` replaces the one intentionally uneven `zip(a, a[1:])`, in `core/calibration/multi_pose/modes/interpolated.py`.
  - B904: `from error` on the three `SystemExit` raises in `cli.py`.
  - E731: the two lambdas in `report/rendered.py` and `report/skel_viewer.py` became `def`s.
  - SIM401: `z.get('knee_deg')` in `data/trial.py`. Checked that `NpzFile.get` returns None for a missing key.
  - SIM115, F841: in `marker_tracking/blender/export_take.py`, `with open` plus a `write_json` helper, and dropped the unused `colour_view`. Not run: Blender is not installed.
- CI tolerance (user decision, replaces the M0 absolute 1e-9): with `CI=true`, numeric columns pass `np.testing.assert_allclose(rtol=1e-9, atol=1e-12)`. Locally the comparison stays byte-exact. Applies to `tests/regression/test_regression.py` and `tests/core/robust/test_robust_estimate.py` (`CI_RTOL`, `CI_ATOL`). The 1e-12 floor closes the M0 gap for values near zero.
- Logging (CA-10): `sim/standin.py` and `sim/tattoo_layout.py` use `logging.getLogger(__name__)`. The three scripts that call them (`make_standin_npz.py`, `make_rendered_trial.py`, `make_skel6dof_trials.py`) set `logging.basicConfig(level=INFO, format='%(message)s')`, so their output is unchanged. New guards: `test_architecture.py::test_no_print_in_library_modules` (AST, bare `print` calls, `cli.py` left out) and `sim/test_standin.py::test_written_file_is_logged_not_printed`.
- Shared builders (CA-09): new `sim/multi_pose_study.py` holds `CALIBRATION_NPZ`, `EVALUATION_NPZ`, `BANDWIDTHS`, `DOF_SCALES`, `build_variants`, `variant_name`, `build_trials` and `check_same_tattoos`. The `sim` layer is allowed core, data, sim and paths, which is everything these need, so no new layer. Library code now raises `ValueError` where the script raised `SystemExit`, and both scripts turn it back into `SystemExit(message)`. `compare_multi_pose.py` and `make_multi_pose_viewer.py` import the module, so no script imports a script any more. `build_trials` also rejects two trials with the same name, so `make_multi_pose_viewer.py` can pair names with paths safely. Tests: `tests/sim/test_multi_pose_study.py` (6 tests, stand-in npz files, synthetic).
- `pipeline.write` (CA-13): `run.json` gets `config_hash` (sha1 of `json.dumps(asdict(config), sort_keys=True, separators=(',', ':'))`, public `pipeline.config_hash`) and `git_dirty` (`git status --porcelain` non-empty, untracked files count, None outside git). Tests in `tests/test_pipeline.py` (3 new, the git one skips without a `git` binary).

Plan vs code (trusted the code, smallest change):
- `marker_tracking/run.py`, `camera_to_world.py` and `check_take.py` print only inside `main()` of their `python -m` entry points: CLI output, the same case as `cli.py`. They keep their prints. No library function in marker_tracking prints. `blender/export_take.py` (Blender entry script) and `examples/make_example.py` (script) also keep theirs.
- Nothing in the package changed numerically. `make regression` is byte-exact.

Commands and results:
- `make check-fast` (final, after the review fixes): exit 0. `ruff check .` "All checks passed!", `ruff format --check .` "172 files already formatted". calibrated_kabsch 537 passed, 5 skipped (30.58 s pytest, 31.4 s wall for the whole target). marker_tracking 154 passed. 537 = the 449 from M0, plus 77 print-guard cases (every module but `cli.py`), 1 layer case for the new module, and 10 new tests. The same 5 skips as the baseline. The acceptance text says "same pass count as the baseline": all 449 baseline tests pass, and the rest are new.
- `make check` (before the review fixes): 537 passed, 5 skipped (30.00 s), 154 passed.
- `make regression`: 4 passed. `CI=true make regression`: 4 passed. `CI=true .venv/bin/python -m pytest -q calibrated_kabsch/tests/core/robust/test_robust_estimate.py`: 20 passed.
- Mutation check of the new CI tolerance: backed up `data/exam/oracle/estimates.csv`, added 1e-7 to `flexion_deg` at row 50 (96.3065273151442), ran `CI=true .venv/bin/python -m pytest -q calibrated_kabsch/tests/regression`. Result: "1 failed, 3 passed", with "Max relative difference: 1.0383513e-09". Restored the file, `git diff --quiet` clean. The CI mode catches this change only just: a relative change below 1e-9 passes there. The M0 Linux difference (-1.417e-14 vs -7.70e-15) passes `assert_allclose(rtol=1e-9, atol=1e-12)` (checked with numpy).
- Smoke: `.venv/bin/python calibrated_kabsch/scripts/make_standin_npz.py --out <scratchpad>/standin_check.npz` logs "Wrote ...: 3906 skin verts, 790 bone verts, 46 poses (STAND-IN, not SKEL)". `compare_multi_pose.py --help` and `make_multi_pose_viewer.py --help` run. The full scripts need SKEL exports in `output/skel6dof/`, which do not exist here: not run.

Review: the project `reviewer` agent (`.claude/agents/reviewer.md`, now loaded) found the acceptance criteria met and nothing blocking. It ran `make check-fast` (537 passed, 5 skipped, 36.95 s) and `make regression` (4 passed). It reported 11 minor findings:
- Fixed:
  - Duplicate trial names in `build_trials` now raise, with a test.
  - Weak `git_dirty` assert in `test_pipeline.py`, and a `git` skip guard on the git test.
  - The print guard no longer counts `cli.py` as a pass, and its docstring states the scope.
  - `build_trials` return type is `dict[str, Trial]`.
  - The module docstring says the npz paths are script defaults.
  - Docstring and hints on `to_crop`.
  - Both `MultiPoseConfig` paths stay in `extend-immutable-calls`: removing either one brings back a B008 finding (`calibrate.py` imports from `.config`, the test data from the package). A comment now says so.
- Not changed:
  - Variant names hardcoded in the test: they are the scripts' presentation lists, and the viewers move to `knee_viz` in M2/M3.
  - `git_dirty` counting untracked files: deliberate, because an untracked module can change results; the docstring says so.
  - The `export_take.py` and CI-tolerance notes are already open issues.

CI:
- Run on `60611f5` (`gh run view 49888377575`): success. `ruff check .` "All checks passed!", calibrated_kabsch 537 passed, 5 skipped (71.88 s on the runner, regression and robust off-baseline tests included under the new tolerance), marker_tracking 154 passed.
- That workflow still lacked `ruff format --check .` and described the M0 tolerance. Fixed in `.github/workflows/ci.yml` in the follow-up commit.

Open issues:
- `export_take.py` changes are untested until Blender is installed.

### M0 Bootstrap (2026-12-16)

Plan:
1. Branch `prototype/learned-correction` from `origin/skel-6dof`, venv, baseline test run before any change.
2. Repo kit (CLAUDE.md, docs/plan, .claude settings, hooks, reviewer), `.gitignore` fix (CA-01), recovered docs.
3. Root ruff config with temporary ignores, Makefile, CI.
4. Regression guard: oracle and multi-pose runs on stand-in trials, references recorded on the Mac first.

What changed:
- `CLAUDE.md`, `docs/plan/{MASTER_PLAN,MILESTONES,PROGRESS,DEMO_SCRIPT,CODE_AUDIT}.md`, `.claude/settings.json`, `.claude/hooks/{format_py,stop_checks}.sh` (executable), `.claude/agents/reviewer.md`: from the repo kit, contents as in `REPO_KIT.md`.
- `docs/MULTI_POSE_CALIBRATION.md`, `docs/ROBUST_FIT.md`: copied from the old checkout. The README and `cli.py` links now resolve (CA-01).
- `.gitignore`: removed `*.md` and `!README.md`, added `notes/`, `*.local.md`, `*.egg-info/`, `.ruff_cache/`, `.pytest_cache/`.
- `pyproject.toml` (root): ruff config from the kit, plus a temporary `extend-ignore` of the 11 codes that fire on the unchanged code. M1 removes it. Counts: I001 61, B905 38, SIM115 4, F401 4, B008 3, B904 3, SIM300 3, E731 2, W292 2, SIM401 1, F841 1, 122 total, from `.venv/bin/ruff check . --no-cache --isolated --select E,F,W,I,B,UP,SIM --ignore E501 --line-length 120 --target-version py312 --extend-exclude output,models,.venv,calibrated_kabsch/tests/regression --statistics`. An earlier count of 124 included 2 I001 findings in the then-unformatted regression files.
- `calibrated_kabsch/pyproject.toml`, `marker_tracking/pyproject.toml`: `slow` marker registered.
- `Makefile`, `.github/workflows/ci.yml`: from the kit, with the deviations below.
- `calibrated_kabsch/tests/regression/`: `regression_cases.py` (the cases), `record.py` (`make regression-record`), `test_regression.py` (`make regression`), `data/<trial>/<run>/estimates.csv` (4 references).

Regression design:
- The cases mirror `calibrated_kabsch/scripts/compare_multi_pose.py` on the stand-in body, without SKEL and without `output/`. Each 6-DOF npz is made in a temp folder like `scripts/make_skel6dof.py` (`make_standin_npz` with the motion, `augment_to_6dof`, `apply_sta` with `configs/sta_default.json`, seed 0), then `dense_trial(n_per_segment=12)`.
- Trials: `holds` (`calibration_holds`, calibration only, `calib_poses` from `calibration_hold_frames()`), `exam` (hip flexes by half the knee), `exam_fixed_hip` (`exam(hip_per_knee=0)`).
- Runs per evaluation trial: `oracle` (default `RunConfig`) and `multi_pose_interp` (`multi_pose_oracle`, mode `interp`, calibrated on `holds`). Labels: synthetic stand-in, ASSUMED STA, TRACKING-ONLY.
- 4 runs, 160 frames each, all status OK. Command: `.venv/bin/python -c "import pandas as pd, glob; [print(f, len(d), d.status.value_counts().to_dict()) for f in sorted(glob.glob('calibrated_kabsch/tests/regression/data/*/*/estimates.csv')) for d in [pd.read_csv(f)]]"`. Output: `160 {'OK': 160}` for each of exam/oracle, exam/multi_pose_interp, exam_fixed_hip/oracle and exam_fixed_hip/multi_pose_interp.
- Tolerance switch (user decision): locally the new `estimates.csv` text must equal the reference byte for byte. With `CI=true` (GitHub Actions sets it) float columns may differ by at most 1e-9 absolute, and every other column must match exactly. Reason: Linux and macOS math libraries can differ in the last bits. The constant is `CI_ATOL` in `test_regression.py`.
- Limit of the CI mode (found in review): columns far below 1e-9 (`rms_*_mm` near 1e-14, off-diagonal rotation entries near 1e-16) can change by up to 1e-9 there unnoticed. The byte-exact local `make regression` is the real guard. This is documented in the test docstring.
- References recorded with `.venv/bin/python calibrated_kabsch/tests/regression/record.py` before any change to package code. Only test files existed at that point.
- Mutation check: I backed up `data/exam/oracle/estimates.csv` to the scratchpad and added 1e-7 to `flexion_deg` at row 50 (`d = pd.read_csv(p); d.loc[50, "flexion_deg"] += 1e-7; d.to_csv(p, index=False)`; the value was 96.3065273151442). Then I ran `.venv/bin/python -m pytest -q calibrated_kabsch/tests/regression` with and without `CI=true`. Both gave "1 failed, 3 passed" (CI mode: "Max absolute difference: 1.00000008e-07"). After restoring the backup: "4 passed".

Review: the reviewer instructions (`.claude/agents/reviewer.md`) ran through a general-purpose subagent on Sonnet. The project agent was not loaded, because this session started in the parent folder. No blocking findings. Six minor findings, all fixed:
- Pinned `make setup`.
- Corrected the lint count from 124 to 122, with its command.
- Documented the CI tolerance limit.
- Added commands next to the Python version, the status counts and the mutation check.
- Completed the deviations list.
The reviewer also ran the suites in a copy of the tracked and new files with `CI=true`: 449 passed and 5 skipped, 154 passed. `git add --dry-run` of the M0 paths lists 24 files, with no `models/`, `output/`, `.npz` or egg-info.

Commands and results:
- `make check-fast` (final, after the review fixes): exit 0. `ruff check .` "All checks passed!". calibrated_kabsch 449 passed, 5 skipped (30.51 s: baseline 445 plus 4 regression tests). marker_tracking 154 passed (0.41 s).
- `make regression` (final): exit 0, 4 passed (12.14 s).
- `CI=true make regression`: exit 0, 4 passed (5.44 s).

Plan vs code (trusted the code, smallest change):
- `pip install -e marker_tracking` fails, because `marker_tracking/pyproject.toml` has only pytest config and no `[project]` table ("Multiple top-level packages discovered: blender, marker_tracking"). Its tests run from its folder through `pythonpath = ["."]`. `make setup` and CI install `-r marker_tracking/requirements.txt` instead.
- The audit counts 216 and 102 test functions. pytest collects 450 and 154 tests (parametrization). Not a contradiction in substance.
- There is no `exam_fixed_hip` motion preset. `compare_multi_pose.py`'s fixed-hip file corresponds to `exam(hip_per_knee=0)`, so the regression cases use that.
- Ruff from the repo root does not reliably see `calibrated_kabsch` as first-party (`src` unset). In the regression files it put `from calibrated_kabsch import pipeline` into its own import group. M1 should set `src` before sorting imports repo-wide.
- `git checkout -b ... origin/skel-6dof` set `origin/skel-6dof` as upstream. Removed it with `git branch --unset-upstream`, so a bare `git push` can never target `skel-6dof`. The first push uses `-u origin prototype/learned-correction`.

Deviations from `REPO_KIT.md`:
- `Makefile lint`: `ruff check .` only, as the kit allows for M0. M1 restores `ruff format --check .`.
- `Makefile setup`: `-r requirements.txt` (torch, SKEL, exact pins) only when `models/skel` exists. Then `-e calibrated_kabsch -r marker_tracking/requirements.txt` with the same pins as CI (scipy 1.17.1, pandas 3.0.6, matplotlib 3.11.2, pytest 9.2.0, ruff 0.17.7, hypothesis unpinned), so a setup without models gets the baseline versions too. `pip install --dry-run` with that line: exit 0.
- `pyproject.toml` (root): the M0 `extend-ignore` list (see "What changed"). The kit has only `ignore = ["E501"]`.
- CI and setup: `hypothesis` stays unpinned (used by no test yet). `opencv-python-headless` comes from `marker_tracking/requirements.txt` (4.11.0.86) instead of a separate unpinned entry.
- CI pins the local baseline versions (numpy 1.26.4 and opencv 4.11.0.86 from `marker_tracking/requirements.txt`, scipy 1.17.1, pandas 3.0.6, matplotlib 3.11.2, pytest 9.2.0, ruff 0.17.7), so lint and numerics match the Mac. No torch in CI.

Dependencies: torch 2.15.0 and skel 1.0 are installed locally only, from the existing `requirements.txt`, because the licensed models are present. No new dependency in any package.

CI:
- First run on `de18f05` (`gh run view 49881157748`) failed. Install, `ruff check .` and the regression tests passed. The calibrated_kabsch step gave "3 failed, 446 passed, 5 skipped".
  - The 3 failures are the existing test `core/robust/test_robust_estimate.py::test_off_gives_the_old_output_bit_for_bit` (all 3 configs), which compares against the stored `data/off_baseline.npz` bit for bit.
  - On Linux, `flexion_deg` in frame 0 is -1.417e-14 instead of -7.70e-15, a difference of about 6e-15. The test docstring itself expects this ("another LAPACK build may differ in the last bit of the SVD").
- Fix: the same `CI=true` switch as the regression test. Byte-exact locally, absolute 1e-9 on the numeric columns in CI, `status` always exact.
  - This is a test-only change in `test_robust_estimate.py`, extending the user's tolerance decision to the one other bit-exact test that compares against a file recorded on another machine.
  - `.venv/bin/python -m pytest -q calibrated_kabsch/tests/core/robust/test_robust_estimate.py` with and without `CI=true`: 20 passed each.
- Second run on `36ceea4` (`gh run view 49882153738`): success. `ruff check .` "All checks passed!", calibrated_kabsch 449 passed, 5 skipped (68.14 s on the runner), marker_tracking 154 passed.
- Local `make check-fast` before that commit took 102.49 s (earlier runs: 27.06 s and 30.51 s), probably machine load. Check the timing again in M1 against the 60 s budget.

Open issues (for M1 unless noted):
- Remove the M0 `extend-ignore` list and fix the 124 findings. Set ruff `src` first.
- `calibrated_kabsch/calibrated_kabsch.egg-info/` is still tracked (CA-02), and `pip install -e` rewrites `SOURCES.txt`. Until M1 runs `git rm --cached`, restore it with `git checkout -- calibrated_kabsch/calibrated_kabsch.egg-info` before committing.
- `sim/standin.make_standin_npz` prints "Wrote ..." on every call (seen in `make regression-record`), part of CA-10.
- Blender path: not installed (user, 2026-12-16). Render chain skipped.
