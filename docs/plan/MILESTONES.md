# Milestones

Execute in order. One milestone per Claude Code context. Each milestone ends with: fast checks green, `PROGRESS.md` updated, one commit `M<n>: <title>`, push to `prototype/learned-correction`.

Each phase ends (after M1, M3, M7, M11, M14, M15) with: `/code-review` and `/simplify` run and recorded in `PROGRESS.md`, then an annotated tag `phase-<n>-done` on the last milestone commit of the phase, pushed. No new PRs and no merges into `skel-6dof` or `main` until the user decides. PR #1 stays a draft review window.

Global acceptance after every milestone up to M11: `make regression` passes (today's oracle and multi-pose results unchanged, bit for bit).

Paths: `ck` = `calibrated_kabsch/calibrated_kabsch`, `ckt` = `calibrated_kabsch/tests`.

---

## Phase 0: safety net

### M0 Bootstrap
Goal: a safe, reproducible base before any feature work.
Steps:
1. Branch `prototype/learned-correction` from `origin/skel-6dof`.
2. `python3.12 -m venv .venv`. Install: `pip install -e calibrated_kabsch -e marker_tracking` plus `numpy scipy pandas matplotlib pytest ruff hypothesis opencv-python-headless`. Torch and SKEL only if `models/skel/` exists.
3. Run the full test suite once. Record pass, fail and skip counts in `PROGRESS.md` as the baseline. Do not fix failures yet. List them.
4. Copy the repo kit: `CLAUDE.md`, `docs/plan/*`, `.claude/settings.json`, `.claude/hooks/*`, `.claude/agents/reviewer.md` (contents in `REPO_KIT.md`). `chmod +x` the hooks.
5. `.gitignore`: remove `*.md` and `!README.md`. Add `notes/`, `*.local.md`, `*.egg-info/`, `.ruff_cache/`, `.pytest_cache/`.
6. If the user's old checkout path is known and contains `docs/MULTI_POSE_CALIBRATION.md` and `docs/ROBUST_FIT.md`, copy them in. Else record the dead links in `PROGRESS.md`.
7. Root `pyproject.toml` (ruff and pytest config only), `Makefile`, `.github/workflows/ci.yml` (contents in `REPO_KIT.md`).
8. `make regression-record`: run oracle and multi-pose on two stand-in trials, store reference `estimates.csv` under `calibrated_kabsch/tests/regression/data/`.
Acceptance: `make check-fast` exits 0 (lint starts with ignores, see M1), `make regression` exits 0, CI green after push.
Commit: `M0: bootstrap sprint branch, repo kit, CI, regression baseline`.

### M1 Lint and hygiene
Steps:
1. `git rm -r --cached calibrated_kabsch/calibrated_kabsch.egg-info`.
2. `ruff check --fix` and `ruff format` in one commit-sized change. Fix B905 (`strict=True`), B904, F401, F841, W292 by hand where needed.
3. Library prints to `logging` (`cli.py` entry output keeps prints): `sim/standin.py`, `sim/tattoo_layout.py`, `marker_tracking/run.py`, `camera_to_world.py`, `check_take.py`.
4. Move shared builders out of `calibrated_kabsch/scripts/compare_multi_pose.py` into a package module, so `make_multi_pose_viewer.py` stops importing a script.
5. `pipeline.write`: add `config_hash` (sha1 of sorted JSON config) and `git_dirty` to `run.json`.
Acceptance: `ruff check .` clean with the root config, `make test-fast` green with the same pass count as the baseline, `make regression` green.

---

## Phase 1: visualization in one folder

### M2 viz package skeleton
Steps:
1. Create `viz/pyproject.toml` (package `knee_viz`, depends on `calibrated_kabsch`, matplotlib) and `viz/knee_viz/`.
2. Move `ck/report/style.py`, `plots.py`, `rendered.py`, `write.py` to `viz/knee_viz/` (plots under `plots/`).
3. `cli.py run` writes data only. `python -m knee_viz report <run_dir>` writes the figures. `make run TRIAL=<name>` calls both.
4. Architecture test: no file under `ck/` imports `knee_viz`. `viz/tests/test_architecture.py`: `knee_viz` imports only `calibrated_kabsch.core`, `.data`, `.evaluation`, `.paths`.
5. Update the layer table in `tests/test_architecture.py` (remove `report` once empty).
Acceptance: figures of one stand-in run identical in file list to before (names), architecture tests green, `make test-fast` green.

### M3 Viewers, diagnostics, offline assets
Steps:
1. Before moving: record the JSON payloads of the four viewers for one stand-in run as golden files.
2. Move the viewer math (robust decomposition, multi-pose slide `X = B @ inv(B0_used)`) to `ck/evaluation/diagnostics.py`. `pipeline` writes `diagnostics.npz` per run.
3. Move viewers and templates to `viz/knee_viz/viewers/` and `viz/knee_viz/templates/`. Viewers read run folders and `diagnostics.npz` only.
4. Vendor three.js 0.128 and d3 7.9 into `viz/knee_viz/static/vendor/`. Templates load local files. System font fallback.
5. Move `scripts/blender_import_knee.py` to `viz/blender/`. Update `run_knee_bend.py` path.
6. `ck/report/` no longer exists.
Acceptance: golden payload tests green, viewers open with Wi-Fi off (human check), `make regression` green.

### M3b SKEL visuals without Blender
Small milestone before M4 (user request, 2026-12-17).
Steps:
1. `run_knee_bend.py`: when Blender is not found, skip the Blender step with a clear log message instead of failing. `--no-blender` does the same on purpose. With Blender the behaviour is unchanged.
2. With the licensed models in `models/skel/`, generate the male right SKEL exports without Blender: the `knee_bend` export, and the 6-DOF `exam` and `exam_fixed_hip` files with `configs/sta_default.json` (`docs/SKEL_6DOF.md`). The multi-pose page also needs `calibration_holds` (`docs/MULTI_POSE_CALIBRATION.md`, "Data").
3. `make_skel6dof_trials.py` on those files, then rebuild the demo, skel, robust and multi-pose viewers on SKEL data instead of the stand-in. Without renders, the skel viewer builds from the layout trial (no camera images), and the demo viewer takes its scene from the layout trial.
4. Full test suite: report how many of the 5 SKEL tests now run instead of skipping.
SKEL outputs stay in `output/` (git-ignored). Never commit SKEL files or exports. The stand-in stays the default for tests and CI.
Acceptance: `make check` and `make regression` green, the four viewer goldens unchanged, the SKEL tests run locally and skip without exports, open commands for the rebuilt pages in `PROGRESS.md`.

---

## Phase 2: data at scale

### M4 Dataset shards
Steps: `ck/data/dataset.py` with `write_shard`, `read_shard`, `trial_from_shard`, `shard_from_trial`, `Manifest` (dataset.json plus manifest.csv), as in master plan section 5.
Acceptance: round-trip tests (Trial to shard to Trial equal, NaN preserved), manifest consistency test.

### M5 Body population
Steps:
1. Stand-in shape parameters: femur and tibia length, thigh and calf radii, sampled from a seeded range. Default stays bit-identical.
2. `scripts/knee_bend_export.py`: `--betas-seed`, `--betas-std`, `--gender`. Betas saved in the npz. Default stays zeros.
3. `ck/sim/population.py`: `sample_bodies(n, generator, seed)` returns body records. Anthropometrics from the pose-0 mesh: thigh length, shank length, thigh and calf girth.
Acceptance: stand-in population tests (seeded, distinct shapes, default unchanged). A SKEL test, skipped without models. Human: export 3 SKEL bodies locally, open one in Blender.

User decisions (2026-12-17), for M5 to M7:
- Anthropometrics, at pose 0, in metres, for stand-in and SKEL bodies: `height_m`, `thigh_length_m` (hip centre to knee centre), `shank_length_m` (knee centre to ankle centre), `thigh_girth_m` (mid-thigh), `calf_girth_m` (largest), `knee_width_m`, `tissue_thickness_thigh_m` and `tissue_thickness_shank_m` (mean distance from the tattoo patch region to the bone surface).
- SKEL betas: standard normal, clipped at +-2.5, both genders, seeded per body.
- The body record is designed now for one holds shard per body (M7): every shard of a body carries the same body record, linked by `body_id`, and the body seed is the root of the body's tissue (M6).
- Human check, changed by the user: export 3 SKEL bodies locally (one male, one female, one extreme within the clip), check them with `check_export.py`, and give the commands to open one of them in the skel viewer (Blender is not installed).

### M6 Artefact families
Steps: `ck/sim/artefacts/` with a registry. Wrap the existing STA components as `linear_rigid` and `press`. Add `nonlinear_flexion`, `hip_driven`, `hysteresis` (history dependent), `nonuniform`, `dropout`, `depth_noise_d456`, `frame_error_d0`, `hold_touch_noise`. One JSON config per family in `configs/artefacts/`. Every value labelled ASSUMED.
Acceptance: per family tests: zero at pose 0 (where defined), deterministic per seed, independent streams, bones untouched.

Design rules (user, 2026-12-17):
1. Families differ in functional form, not only in amplitude: `nonlinear_flexion` (a saturating curve of flexion), `hip_driven` (slide driven by the hip angle change), `hysteresis` (depends on motion direction and history, invisible to static holds), plus the other families above. Per-body curve parameters come from the body's tissue stream. Every amplitude stays labelled ASSUMED.
2. Amplitude linked to tissue thickness: a config switch, default off. When on, every output carries the label "ASSUMED tissue link". It exists only for an ablation run.
3. `depth_noise_d456`: noise along the camera ray, its standard deviation growing with depth squared, anchored at about 1 mm per pixel at 0.65 m, from the camera pose of the tattoo layout.
4. Tissue-seed test: a body's holds and motion shards see the same tissue (the same sliding coefficients), while the recording noise differs per shard.
Also in M6 (user): the body id in the skel viewer caption, and `python -m knee_viz artefacts <config>`: one PNG per family, the slide magnitude per segment against flexion (and the hip angle where relevant) for 3 bodies, with the synthetic and ASSUMED labels on every figure.

Tissue seed rule (user decision, 2026-12-17): artefact coefficients, the skin sliding behaviour of a body, are drawn from the body's seed (`Body.seed`, its `tissue` stream, `sim/population.body_rng`), so the holds and the motions of one body share the same tissue. Per-shard seeds draw only recording noise (camera noise, dropout). Extra acceptance test: two shards of one body with different shard seeds get the same artefact coefficients and different recording noise, and two bodies with the same shard seed get different coefficients.

### M7 Generate command
Steps: `python -m calibrated_kabsch generate --config configs/datasets/<name>.json` writes shards and manifest. `multiprocessing` over shards. Dataset configs: `smoke.json` (8 stand-in bodies, 2 motions, 3 families), `standin_pop64.json`, `skel_pop32.json`. Calibration holds come from `calibration_holds` in `sim/motion_presets.py`.
Acceptance: `make data-smoke` finishes in under 60 s and the manifest lists every shard. Slow test for `standin_pop64`.

User decisions (2026-12-17):
- Holds: one holds shard per body, motion name `calibration_holds`, linked to that body's motion shards by `body_id`. `check_manifest` already requires the same body record in every shard of a body (M5). M7 adds the check that every body has exactly one holds shard.
- Tissue seed rule, as in M6: the artefact coefficients come from the body's seed, so the holds shard and the motion shards of a body share the same tissue. Shard seeds draw only recording noise (camera noise, dropout).

---

## Phase 3: correction model

### M8 SE(3) and targets
Steps: `ck/core/correction/se3.py` (`se3_log`, `se3_exp`, stable near identity and near pi). `ck/learning/targets.py`: run Kabsch with the reference-hold calibration on a shard, return per frame and segment `y = se3_log(inv(K) @ B_true)`.
Acceptance: hypothesis property tests (round trip, inverse, composition). Target test: on a rigid trial without STA, targets are zero to 1e-9.

### M8b Learning slice
Added by the user (2026-12-17): a minimal end-to-end version of the learned correction, to see it work early. Small and replaceable; M9 to M11 harden it.
Steps:
1. Features: flexion from the first Kabsch pass only. Basis: cubic B-spline in flexion, knots 0, 30, 60, 90, 120 deg.
2. Population fit on the train bodies of `standin_pop64`: per-body ridge fit of the 6 target components per segment, population mean and covariance of the coefficients (Ledoit-Wolf shrinkage), residual noise.
3. Fine-tune: Gaussian posterior from K holds (K = 1, 3, 5) of one test body. Also a holds-only fit with a flat prior.
4. Apply offline: corrected bone pose = `K @ se3_exp(prediction)`, then the knee angles again. The estimator does not change yet.
5. `python -m knee_viz preview <dataset folder> --body <test body>` writes (a) the learned correction per segment and component against flexion: population mean with a band, the fine-tuned curve after 3 holds, the body's true targets as dots; (b) flexion error over the motion for plain Kabsch, prior plus 3 holds, and holds only. Synthetic and ASSUMED labels on each figure.
6. Run it for one test body of `linear_rigid` and one of `hysteresis`. Open commands and a 3-line reading with numbers from the run in `PROGRESS.md`.
Acceptance: B-spline partition of unity; the population fit recovers mean and covariance from synthetic linear-Gaussian bodies; the posterior equals the prior with no holds and least squares with a flat prior; the preview writes both PNGs from a dataset folder.

### M8c Population consistency, SKEL default
Added by the user (2026-12-18). Reasoning from M8b (user, 2026-12-18): the holds fixed most of the error, but the population prior added nothing and its mean alone was worse than plain Kabsch. Cause: the M6 families draw each body's slide direction at random, so the population mean is about zero by construction and pretraining has nothing to learn. Real tissue tends to share a sliding pattern across people, differing mainly in amount. Hysteresis is a known limit of static holds: recorded, no change.
Steps, one commit each (stop at half context after a step, next step named in `PROGRESS.md`):
1. SKEL as main dataset: `skel_pop32` is the default for every results config, every preview and `make demo-skel`. The stand-in stays for tests, CI and quick checks; `make demo` (stand-in) labels itself as the CI and no-licence fallback on every figure.
2. Population consistency: `population_consistency` in [0, 1] on the artefact families, drawn from the tissue stream, labelled ASSUMED. 0 = per-body random direction (today, bit-identical by default), 1 = one shared population pattern scaled per body, in between a blend. Tests: at 1 all bodies share the direction, at 0 the output equals today's bytes.
3. Holds: up to 6 holds per body (0, 15, 30, 60, 90, 110 deg) in the holds config. Regenerate the holds shards only.
4. Generate consistency variants 0, 0.5 and 0.9 of `skel_pop32` (main) and `standin_pop64` (comparison). Wall time and size per dataset in `PROGRESS.md`.
5. Extrapolation: beyond the training flexion range hold the edge value and flag the frame `OUT_OF_FLEX_BAND`. Shade that region in the figures.
   Exact rule (user, 2026-12-18; flag table in MASTER_PLAN 4.7, only `OUT_OF_FLEX_BAND` now). The band is the flexion range the correction was fitted on, per method: prior only, the training data's flexion range; holds only, the range of that body's holds used; prior plus holds, the union of both. A frame is flagged when its first-pass flexion lies outside the band (no margin), and the correction there holds the edge value. Write the flag per frame into the results. The step 6 table counts the flagged frames and reports errors with flagged frames included and excluded, both columns.
6. Results table: K = 1, 2, 3, 5 holds, test bodies of `linear_rigid` (family-stratified split), consistency 0, 0.5, 0.9, SKEL and stand-in side by side: median and p95 flexion and varus error for plain Kabsch, prior only, prior + K holds, holds only. CSV and Markdown in `output/`, the command, and a knee_viz figure "error vs K holds, one line per consistency level". A 5-line reading: when does the prior beat holds only, does body shape change the answer.
   Changed by the user (2026-12-18, after the first sanity failure): every method gets the 0 deg reference hold for free; K counts the extra holds (K = 0, 1, 2, 3, 5), added in the fixed order 90, 30, 60, 110, 15 deg; the reference hold is in every band. 4-fold split by body, stratified by family, every body tested once, the prior fitted once per fold and row, the 75 % win rule over all test bodies pooled. Main table `linear_rigid`; a secondary table in the same format, no reading, for the other three families (MASTER_PLAN 5.5).
   Changed by the user (2026-12-18, before the full run): K = 4 added, so K = 0 to 5; holds saved is one exact number.
   Added by the user (2026-12-18): a sanity row. At consistency 0 the prior must add nothing over holds only, as in M8b; if it does, stop and report before going further. The reading also states at which consistency level and which K the prior first beats holds only by a clear margin, with the numbers.
7. Previews: `knee_viz preview` on one SKEL test body at consistency 0.9.
   Changed by the user (2026-12-18): a learning viewer instead, done before step 6's full run. `learning` writes a predictions file per test body (npz and json: holds used, method, K, fold, config hash); `python -m knee_viz learning --dataset <skel c = 0.9 dataset> --out outputs/viz/learning_c09.html` reads only those files. SKEL leg mesh with skin and tattoo markers; femur and tibia for truth, Kabsch, holds only and prior plus holds (row A), each in its own colour with a legend; K 0 to 3, time slider with play; flexion and varus error panels with the hold poses marked; error magnifier x1 / x10, labelled; the median body of row A's per-body flexion improvement at K = 2 and a button for the worst, ids and ranks printed; banner SYNTHETIC, ASSUMED amplitudes, TRACKING-ONLY, not for clinical use; a smoke test, no golden.
8. CI time: `pytest --durations=15`, mark the slowest tests slow until the fast suite is clearly under 60 s on CI; they stay in `make check`.
All results synthetic, ASSUMED amplitudes, TRACKING-ONLY, labelled on every figure and table. Then `make check`, `make regression`, push. The step 6 table decides the focus of M9.
Acceptance: the step tests pass; `make regression` and the viewer goldens unchanged; consistency 0 reproduces today's dataset bytes; the step 6 table and figure exist with their labels.

### M9 Features and basis
MOVED to January and merged with M18 (user, 2026-12-18, after M8c; see M18). Skipped in the sprint: the next milestone after M8c is M10.
Steps: `ck/learning/features.py` builds observable features: first-pass flexion, femur cluster rotation change (hip proxy), body anthropometrics. An oracle variant with true hip angles. `ck/core/correction/basis.py`: cubic B-spline in flexion, optional linear hip terms.
Acceptance: basis partition-of-unity test, feature shapes, the hip proxy matches true hip change on a stand-in trial with still pelvis (tolerance stated in the test).

### M10 Correction model and population fit
Compressed path (user, 2026-12-18, after M8c): the M8b/M8c code already fits the prior (`learning/fit_population.py`, `core/correction/`). What M10 still needs is saving and loading the fitted correction: row A, tau per DOF and per K, and the band.
Steps: `ck/core/correction/model.py` (`CorrectionModel.predict`, `save`, `load`). `ck/learning/fit_population.py`: per-body ridge, mean, Ledoit-Wolf covariance, residual noise.
Acceptance: recovery test on synthetic linear-Gaussian bodies. Save and load round trip.

### M11 Holds, fine-tuning, estimator integration
Compressed path (user, 2026-12-18, after M8c): the core of M11 is `CorrectionCalibration` in the estimator, with row A and tau per DOF and per K. Steps already done in M8b/M8c count as done.
Steps:
1. `ck/data/holds.py`: `Hold` dataclass, `holds_from_shard` (simulator source).
2. `ck/core/correction/posterior.py`: Gaussian posterior.
3. `ck/core/estimate.py`: `EstimationContext`, `n_passes`, covariance fields. Defaults bit-identical.
4. `ck/core/correction/calibration.py`: `CorrectionCalibration`.
5. DOF uncertainty: sample 64 corrections, decompose, report std per DOF.
6. Preview command `python -m knee_viz preview <experiment or shard folder>` writes two PNGs: (a) the learned correction per segment and DOF against flexion, the population mean with a band, plus one fine-tuned held-out body; (b) flexion error with and without the correction on that body. Both carry the synthetic label.
Acceptance: posterior equals prior with zero holds, equals least squares with a flat prior. `make regression` green. On a `linear_rigid` stand-in trial the corrected flexion error drops below the plain Kabsch error (state numbers in `PROGRESS.md`, label synthetic). The preview command writes both PNGs from a stand-in folder.

---

## Phase 4: comparison bench

### M12 Methods, experiments, runner
Compressed path (user, 2026-12-18, after M8c): M12 and M13 do only their leftovers, coverage and matched-flexion change errors, next to what `learning/consistency.py` already does.
Steps: `ck/experiments/` with `methods.py` (registry from master plan 4.6), `config.py` (JSON schema as dataclasses, config hash), `splits.py` (leave-bodies-out, leave-family-out), `runner.py`, `results.py`. CLI: `train`, `evaluate`, `compare`.
Acceptance: `make exp-smoke` runs every method on the smoke dataset and writes `results.csv` with the columns of master plan 5.4.

User decision (2026-12-17): the leave-bodies-out split is stratified by artefact family, using the manifest's `family:` split tags (M7). No regeneration: the splits are drawn from the existing datasets.

User decision (2026-12-18, M8c): `skel_pop32` (and its consistency variants) is the default dataset of every results config; the stand-in datasets are for tests, CI and quick checks.

Rewritten by the user (2026-12-19, at the phase 3 close): the runner is built for E7 and E10. It replaces the steps and acceptance above.
1. Method registry `ck/experiments/methods/` (one file per method, one dict): `kabsch`, `holds_only`, `row_A`, `row_B`, `oracle_floor`, reusing the M8c code paths, no new maths. A slot for feature sets: knee angle only now; deformation and direction of motion in E10.
2. Experiment config, JSON under `configs/experiments/`: datasets, split type (`body_kfold`, `leave_family_out`, `cross_body_model`, `amplitude_shift`), K list, methods, feature set, seed. The config hash goes into every output.
3. Runner: `python -m calibrated_kabsch.experiments run configs/experiments/<name>.json` writes `outputs/experiments/<name>/<config_hash>/` with `table.csv`, `table.md` (median, p95, RMSE for flexion and varus, council flags) and `run.json`.
4. Port M8c as `configs/experiments/e0_consistency.json`; the runner reproduces the M8c table for `skel_pop32_c00` exactly.
5. Write and dry-run check, do not run: the E7 configs (leave one family out on `skel_pop32_c09` and `skel_pop32_c05`; stand-in to SKEL and back at c09; amplitude shift x1.5 on a new SKEL dataset) and the dataset config of the E10 rigid-slide control.
6. Tag `m12-done`.
Acceptance: step 4 reproduces the M8c `skel_pop32_c00` rows exactly; every E7 config and the E10 dataset config pass the dry-run check; `make check`, `make regression`, goldens unchanged.

### M13 Metrics and policy
Steps: `ck/evaluation/policy.py` (council per-DOF policy), `uncertainty.py` (coverage), matched-flexion change errors, `summary.csv`.
Added by the user (2026-12-19): error per knee-angle band (-5 to 15, 15 to 30, 30 to 45, 45 to 60, 60 to 75, 75 to 90, 90 to 105 deg) for every method next to the pooled numbers; an angle-space oracle floor (per body, the best curve over flexion fitted to the flexion and varus errors, CALIB_ORACLE).
Acceptance: unit tests per metric on hand-made inputs.

### M14 Comparison figures and dashboard
Compressed path (user, 2026-12-18, after M8c): the dashboard includes the learning viewer (M8c step 7) and the consistency figure (`knee_viz consistency`).
Steps: `viz/knee_viz/plots/compare.py` (error vs K holds per DOF and method, box plots per family, coverage plot), `viz/knee_viz/viewers/correction.py` (learned correction vs flexion with bands, per body), `viz/knee_viz/dashboard.py` (one offline HTML page from `results.csv`). `python -m knee_viz dashboard <experiment_dir>`.
Acceptance: dashboard builds from the smoke experiment, opens offline, every figure states the synthetic label.

---

## Phase 5: demo

### M15 Demo and release
Steps: `make demo` (smoke-sized population on the stand-in, train, evaluate, dashboard, opens the page). `make demo-skel` (SKEL bodies, local only). Fill `docs/plan/DEMO_SCRIPT.md`. README: quick start, results-are-synthetic box, CI badge, viewer screenshots. Tag `v0.2-xmas`.
Acceptance: fresh clone, `make setup && make demo` succeeds. Human dry run.

User decision (2026-12-18, M8c): `make demo-skel` uses `skel_pop32` and is the main demo. `make demo` (stand-in) says on every figure that it is the CI and no-licence fallback (the stand-in dataset labels already do; the demo's run figures take it from their label too, a deliberate golden change in this milestone).

---

## January

Changed by the user (2026-12-19, at the phase 3 close). January has four weeks (MASTER_PLAN section 9): week 1 E10 and E7; week 2 E11 recordings with M16, M17 and M19 cut to what E11 needs; week 3 E9 if CAMS-Knee has arrived, else more E11 volunteers, then the results freeze and M20; week 4 report and presentation. Cut to future work (reasons in MASTER_PLAN section 9): M18 bone-fixed targets, M21 X-ray stub, the hip proxy (only if week 1 ends early), a multi-patch estimator, skin-shape fitting, the OSSO body model.

### M16 Landmark calibration
Cut to what E11 needs (user, 2026-12-19): the touches contract and divot holds.
Touch file contract (`touches.csv`: time, divot id, tip position, pointer id), divot holds, bone frame from three divot regions, touch-noise model. `frame_source='landmarks'`, label END-TO-END. Follow council blueprint section on calibration holds.

### M17 D456 recording adapter
Cut to what E11 needs (user, 2026-12-19): tattoo and pointer streams to a Trial, holds from touches.
`marker_tracking` output to Trial and shards, time join between pointer and tattoo streams, holds from touches.

### M18 Alternative methods
CUT (user, 2026-12-19): bone-fixed targets go to future work; the hip proxy only if January week 1 ends early.
Hip-centre factor and bone-fixed printed targets as methods in the registry.
Merged with M9 (user, 2026-12-18, after M8c): the M9 steps (observable features, hip proxy, basis) belong to M18 now. Test: row A with the hip proxy must pass the clear-win rule (MASTER_PLAN 5.5) on hip_driven at K >= 1.
January experiments E7 (generator hold-out), E8 (layout shift) and E9 (real data, blocked on data access) are recorded in MASTER_PLAN section 9.

### M19 Physical test tooling
Cut to what E11 needs (user, 2026-12-19): the divot repeatability check before the first volunteer.
Scripts and reports for council week-1 tests W1-a to W1-f, divot repeatability first.

### M20 Paper figures and freeze
`knee_viz paper` command builds every paper figure from frozen result folders.

### M21 X-ray hold source
CUT (user, 2026-12-19): future work, no X-ray access in January.
Interface and file contract only: bead positions per image, bone pose from CT-to-X-ray registration as an input file.
