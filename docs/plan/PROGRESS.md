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
| M3 Viewers, diagnostics, offline assets | TODO | | |
| M4 Dataset shards | TODO | | |
| M5 Body population | TODO | | |
| M6 Artefact families | TODO | | |
| M7 Generate command | TODO | | |
| M8 SE(3) and targets | TODO | | |
| M9 Features and basis | TODO | | |
| M10 Correction model and population fit | TODO | | |
| M11 Holds, fine-tuning, estimator integration | TODO | | |
| M12 Methods, experiments, runner | TODO | | |
| M13 Metrics and policy | TODO | | |
| M14 Comparison figures and dashboard | TODO | | |
| M15 Demo and release | TODO | | |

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

Phase tags: `phase-0-done` on `8b89a8d` (M1).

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
