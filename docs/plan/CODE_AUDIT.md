# Code audit: Knee-Tattoos, branch skel-6dof

Snapshot: `skel-6dof` at commit `a32a3b8e762125c8e017140bdd5c56ce1c697449` (10 Dec 2026). Read-only local copy, hashes verified against the start manifest. Audit date: 16 Dec 2026.

Authorship: the audit agent stopped at the account usage limit (5-hour window) before writing findings. The PI wrote this audit from a direct read of the code plus static tools. No repository code was executed. Static tools ran from a separate venv in the scratchpad with caches off: ruff 0.17.7 (`--no-cache`), radon.

## 1. Summary

Verdict: a good prototype base. The method core is small, documented and guarded by an architecture test. The weak spots sit around the core: visualization mixed into the package, one-off scripts importing each other, missing repo hygiene (no CI, no lint config, tracked build files, docs lost to `.gitignore`), and estimator interfaces accepting only the knee pose.

Top 5 risks:
1. `.gitignore` ignores `*.md` except `README.md`. Two docs the README links to never reached GitHub. A new `CLAUDE.md` would be ignored too.
2. No CI and no lint configuration. 3104 ruff findings at default settings, mostly line length and math-style names.
3. `report/` lives inside the method package, and `cli.py` imports `report.write`. Viewers contain analysis math.
4. The pose-dependent calibration hook takes only the knee pose. Hip angles, body features and uncertainty have no path through the estimator.
5. HTML viewers load three.js and d3 from a CDN. An offline demo shows blank pages.

Top 5 strengths:
1. `core/` imports nothing else from the package, and `tests/test_architecture.py` enforces the layer table.
2. Clear, written conventions: `T_A_B`, metres and radians in code, NaN for missing data, clinical sign rules.
3. 318 test functions (216 in calibrated_kabsch, 102 in marker_tracking) and exact-truth tests for the 6-DOF generator.
4. Registries for fitters, multi-pose modes, distances, kernels and selectors already follow a one-file-per-variant pattern.
5. Honest labels: TRACKING-ONLY, ASSUMED STA amplitudes, synthetic labels on every output.

## 2. Scorecard

| Dimension | Grade | Reason |
|---|---|---|
| Readability | B+ | Short functions in core, good names, docstrings explain the math. Long lines and dense comments elsewhere. |
| Consistency | B | One transform convention throughout. Mixed style in root scripts (teammate code) and `marker_tracking`. |
| Documentation accuracy | C | Package README links to two missing docs. CLI docstring repeats the same broken links. |
| Test quality | B | Strong exactness tests for sim and core. No slow marker, no CI, no golden files for viewers. |
| Robustness | B | Segment fit returns a status (TOO_FEW, COLLINEAR) and NaN instead of crashing. No logging, 15 `print` calls in library modules. |
| Packaging and reproducibility | C | Two pyprojects with loose deps, a root `requirements.txt` with exact pins incl. torch, tracked `egg-info`, run metadata has git commit but no config hash. |
| Modularity | B | Good layers in the package. Scripts import each other, root scripts duplicate the SKEL path. |
| Extension readiness | C+ | Calibration hook exists, but no dataset format, no body sampling, no method registry, no uncertainty output. |
| Viz separation | D | Plots, viewers, templates and Blender code spread over `report/`, `scripts/`, the root, and `marker_tracking`. |
| Presentability | B- | Clean README story. Blank offline viewers and lint noise hurt a live demo and a code review. |

## 3. Findings

| ID | Severity | Location | Finding | Fix | Effort |
|---|---|---|---|---|---|
| CA-01 | blocker | `.gitignore` (lines `*.md`, `!README.md`) | All Markdown except README is ignored. `docs/MULTI_POSE_CALIBRATION.md` and `docs/ROBUST_FIT.md` are linked from `calibrated_kabsch/README.md` and `cli.py` docstring but absent from git. New docs and `CLAUDE.md` would vanish too. | Replace the rule with `notes/` and `*.local.md`. Recover the two docs from the local checkout, or remove the links. | S |
| CA-02 | major | `calibrated_kabsch/calibrated_kabsch.egg-info/` | Build artefact tracked in git (5 files). | `git rm -r --cached`, add `*.egg-info/` to `.gitignore`. | S |
| CA-03 | major | repo root | No CI, no ruff or pytest config at root. ruff default rules: 2657 E501, 226 N806, 77 I001, 70 N803, 38 B905, 4 F401, 3 B904, 2 E731. | Root `pyproject.toml` with ruff line length 120 and math names allowed (ignore N803, N806, N802, N815, N816). Fix I001, F401, B905, B904, W292. GitHub Actions on push. | M |
| CA-04 | major | `cli.py` imports `report.write.write_report`. `tests/test_architecture.py` allows `cli -> report`. | The method package depends on its figures. Moving viz out breaks the CLI. | CLI writes data only. `knee_viz` reads run folders. | M |
| CA-05 | major | `report/robust_viewer.py` (module docstring decomposition), `report/multi_pose_viewer.py` (`X = B @ inv(B0_used)`) | Analysis math lives inside viewers. Numbers on screen are computed nowhere else and have no tests of their own. | Move to `evaluation/diagnostics.py`, write `diagnostics.npz` into the run folder, viewers only read. | M |
| CA-06 | major | `core/estimate.py` `second_pass`, `core/calibration/base.py` `reference(seg, knee_pose)` | Only the first-pass knee pose reaches a pose-dependent calibration. One extra pass only. No covariance in `PoseResult`. | Add an `EstimationContext` (knee pose, femur orientation change, body features), `n_passes`, and per-frame covariance fields. Keep defaults bit-identical. | M |
| CA-07 | major | `report/templates/*.html` | three.js 0.128 and d3 7.9 from cdn.jsdelivr.net, fonts from Google. | Vendor the JS files under `viz/knee_viz/static/vendor/`, fall back to system fonts. | S |
| CA-08 | major | `scripts/knee_bend_export.py` lines 128 and 137 | `betas` are always zeros: one average body. | Body sampling with seeded betas and gender, saved in the npz. | M |
| CA-09 | minor | `calibrated_kabsch/scripts/make_multi_pose_viewer.py` | `from compare_multi_pose import ...  # same folder`: scripts import scripts. Fails when run from another folder. | Move shared builders into a package module. | S |
| CA-10 | minor | `cli.py`, `sim/standin.py`, `sim/tattoo_layout.py`, `marker_tracking/run.py`, `camera_to_world.py`, `check_take.py` | 15 `print` calls in library code, no `logging` anywhere. | `logging` in library modules, prints only in CLI entry points. | S |
| CA-11 | minor | radon: `report/skel_viewer.py write_viewer` E (32), `report/demo_viewer.py viewer_data` D (30), `core/estimate.py results_table` D (22), `cli.py main` C (18) | A few long functions. | Split during the viz move. `results_table`: build columns from a list of specs. | M |
| CA-12 | minor | `requirements.txt` vs `calibrated_kabsch/pyproject.toml` | Exact pins (torch 2.15.0, numpy 1.26.4, pandas 3.0.6) in one file, unpinned deps in the other. | One root `pyproject.toml` workspace or extras: `[skel]` with torch and skel, `[viz]`, `[dev]`. Keep a lock file. | M |
| CA-13 | minor | `pipeline.write` | `run.json` stores the git commit but no config hash and no dirty flag. | Add `config_hash` and `git_dirty`. | S |
| CA-14 | minor | `run_knee_bend.py` | Root script with Windows and macOS Blender search, subprocess chain. Works, but sits outside any package. | Keep as entry point, move Blender scene code to `viz/blender/`. | S |
| CA-15 | nit | ruff B905 (38) | `zip()` without `strict=`. | Add `strict=True`. | S |
| CA-16 | nit | `sim/sta_field.py` rigid component | Linear in the same angle changes the interp mode uses. Council finding: synthetic tests of interp on this field are circular. | New artefact families, leave-family-out splits. | covered in plan |

## 4. Visualization inventory

| Path | Shows | Imports | Computation inside | Move to |
|---|---|---|---|---|
| `calibrated_kabsch/calibrated_kabsch/report/style.py` | colours, axis style | matplotlib | no | `viz/knee_viz/style.py` |
| `report/plots.py` | DOF vs truth, error budget, noise floor | core.knee_angles, style | light | `viz/knee_viz/plots/run.py` |
| `report/rendered.py` | detection rates, overlay frames | data.rendered, data.trial | light | `viz/knee_viz/plots/rendered.py` |
| `report/write.py` | writes all run figures | report, evaluation | no | `viz/knee_viz/report.py` |
| `report/demo_viewer.py` + template | 3D demo viewer | core, evaluation.metrics | payload building | `viz/knee_viz/viewers/demo.py` |
| `report/skel_viewer.py` + template | 3D SKEL viewer of a rendered trial | core, data.io, data.rendered | payload building, E complexity | `viz/knee_viz/viewers/skel.py` |
| `report/robust_viewer.py` + template | robust fit comparison | core, core.robust | decomposition math (CA-05) | viewer to viz, math to evaluation |
| `report/multi_pose_viewer.py` + template | multi-pose comparison | core, multi_pose, robust_viewer, skel_viewer | slide math (CA-05) | same |
| `calibrated_kabsch/scripts/compare_multi_pose.py`, `compare_robust.py` | comparison figures | matplotlib, pipeline | runs plus plots in one file | runs to `experiments/`, plots to viz |
| `calibrated_kabsch/scripts/make_*_viewer.py`, `run_demo.py` | build viewers | pipeline, report | trial building | trial building to package, viewer call to viz CLI |
| `scripts/blender_import_knee.py` | Blender scene | bpy | no | `viz/blender/` |
| `scripts/knee_bend.py` | OBJ export test | torch, skel | no | delete or keep as SKEL smoke test |
| `marker_tracking/marker_tracking/check_take.py` | tracker QA overlays | cv2 | detection checks | stays in marker_tracking (tracker QA, not results viz) |

## 5. Extension readiness

| Item | Rating | Where | Change needed |
|---|---|---|---|
| a. post-Kabsch correction | needs adapter | `core/estimate.py`, `core/calibration/base.py` | Context object, n passes, covariance (CA-06). New `core/correction/`. |
| b. many bodies x motions x artefacts | needs refactor | `scripts/knee_bend_export.py`, `sim/standin.py`, `sim/sta_field.py` | Betas sampling, stand-in shape parameters, artefact registry. |
| c. dataset format | missing | `data/trial.py` is one folder per trial with CSV | Shard npz plus manifest. |
| d. pretrain and fine-tune | missing | none | `learning/` layer and `core/correction/posterior`. |
| e. comparison bench | needs refactor | `scripts/compare_*.py` | Method registry, experiment config, runner, results table. |
| f. calibration from touches | needs adapter | `FRAME_SOURCES` has 'landmarks', `Trial.landmarks` unused | Hold sources and a touch file contract. |
| g. real data path | needs adapter | `data/recording.py`, `marker_tracking/table.py` | D456 trial adapter and time join. |
| h. viz in one folder | needs refactor | section 4 | Phase 1 of the plan. |

## 6. Refactor list

- KEEP: `core/` (all), `data/trial.py`, `data/io.py`, `sim/skel6dof.py`, `sim/motion_*`, `evaluation/metrics.py`, `marker_tracking/`, `tests/test_architecture.py` (extend), the conventions section of the README.
- FIX: `.gitignore` (CA-01), CI and lint (CA-03), `core/estimate.py` context (CA-06), `pipeline.write` metadata (CA-13), prints (CA-10), `zip` strictness (CA-15).
- MOVE: `report/**` to `viz/knee_viz/`, `scripts/blender_import_knee.py` to `viz/blender/`, viewer math to `evaluation/diagnostics.py`, comparison runs to `experiments/`.
- DELETE: tracked `egg-info` (CA-02). Consider `scripts/knee_bend.py` once a SKEL smoke test covers the loader.

## 7. Presentability quick wins

1. Fix `.gitignore` and restore the two docs (CA-01).
2. Remove the tracked `egg-info` (CA-02).
3. Root ruff config plus `ruff check --fix` and `ruff format` in one commit.
4. GitHub Actions badge in the README.
5. Vendor three.js and d3 for offline viewers.
6. `make demo` as one command for the demo run.
7. README section "Results are synthetic" with the label rules, at the top.
8. Prints to logging.
9. `run.json` with config hash.
10. One screenshot per viewer in `docs/img/` for the README.

## 8. Rules for CLAUDE.md

- Transforms are 4x4 numpy arrays named `T_A_B` (B into A). Never pass bare R and t pairs across module borders.
- Metres and radians in code and files. Millimetres and degrees only in report text and in column names ending `_mm` or `_deg`.
- Missing data is NaN or absent, never 0.
- `core/` imports only `core/`. `core/` never sees `Trial` or `Truth`. Extend `tests/test_architecture.py` for every new layer.
- No module in `calibrated_kabsch` imports `knee_viz`. Viz reads saved files only.
- No `print` in library modules. Use `logging.getLogger(__name__)`.
- Every random draw takes an explicit seed or `np.random.Generator`.
- Every new module gets tests in the mirrored test folder. Slow tests carry `@pytest.mark.slow`.
- Every synthetic output keeps its label. Never present synthetic numbers as accuracy.
- Never commit `models/`, `output/`, recordings, or anything from a patient.
