# Knee-Tattoos: rules for Claude Code

Research prototype: knee kinematics (tibia relative to femur, 6 DOF) from skin tattoos tracked by a camera, for total knee arthroplasty. Academic work, not a medical device. Never present results as clinically valid.

## Where things are

- `docs/ARCHITECTURE.md`: data flow, packages, import rules, how to add things. Read it before changing the structure.
- `calibrated_kabsch/calibrated_kabsch/`: the method package. `core/` estimator, `data/` trials, datasets and configs, `sim/` synthetic data, `learning/` training, `evaluation/` metrics, `experiments/` methods, the one evaluation loop, runner and finished studies, `commands/` one file per command, `pipeline.py` one run.
- `viz/knee_viz/`: every figure, page, template and the Blender scene. Nothing else draws, except the calibration tab in `wand_calibration/`. `static/shared/` holds what several pages have in common.
- `wand_calibration/`: calibrates a leg from points touched on the bones, then tracks it. Own commands, local demo and tests. A package on top: nothing imports it.
- `marker_tracking/`: ArUco tracking from video. Change only when a milestone says so.
- `scripts/`: `make_trial.py <kind>`, SKEL export (needs torch and the licensed models in `models/skel/`), `studies/` comparison scripts. `run_knee_bend.py` runs the SKEL export.
- `configs/`: JSON configs; a dataset config may extend another one. `docs/plan/`: the plan, milestones, progress log, demo script. `docs/archive/`: old logs.

## Workflow

1. Read `docs/plan/PROGRESS.md` first. Continue the first milestone not marked DONE in `docs/plan/MILESTONES.md`.
2. Before coding, write a 3 to 6 line plan for the milestone into `PROGRESS.md`.
3. Work in small steps. Run `make check-fast` often.
4. Finish a milestone only when its acceptance criteria pass. Then update `PROGRESS.md` (status, what changed, commands run, results, open issues), commit `M<n>: <title>`, and push.
5. If a milestone stays blocked after two honest attempts, mark the milestone BLOCKED in `PROGRESS.md` with the reason, and continue with the next milestone without a dependency on the blocked one.
6. One milestone per context. After pushing, stop and say which milestone comes next.
7. Phase end (after M1, M3, M7, M11, M14, M15): run `/code-review` and `/simplify`, record both in `PROGRESS.md`, then push an annotated tag `phase-<n>-done` on the last milestone commit of the phase. No PR.
   A phase end may defer /simplify if the user records the reason in PROGRESS.md.

## Commands

- `make setup`: venv and editable installs.
- `make check-fast`: ruff plus fast tests. `make check`: everything.
- `make regression`: today's estimator outputs unchanged, bit for bit.
- Viewer payloads are guarded by golden files (`viz/tests/viewers/test_golden.py`). `make golden-record` only after a deliberate viewer change, with the golden diff checked.
- `make run TRIAL=<name>`: numbers (`python -m calibrated_kabsch run`), then figures (`python -m knee_viz report`).
- `make demo`: end-to-end demo on the stand-in body. `make demo-wand`: the calibration, live on this machine.

## Git

- Work on `prototype/learned-correction`. Never push to `main` or `skel-6dof`. Never force push. Never rewrite pushed history.
- This branch stays separate. Open no new PRs and merge nothing into `skel-6dof` or `main` until the user decides. PR #1 stays a draft, a review window only. `gh pr merge` is denied in `.claude/settings.json`.
- One commit per milestone. Small fix commits are fine. Messages start with the milestone id.

## Conventions (keep them)

- Transforms are 4x4 numpy arrays named `T_A_B` (maps frame B into frame A). `T_FT` is the tibia in femur coordinates. Never pass bare R and t pairs across module borders.
- Metres and radians in code and files. Millimetres and degrees only in report text and in column names ending `_mm` or `_deg`.
- Anatomical axes for both legs: X to the subject's right, Y anterior, Z proximal. Clinical signs: flexion, varus, internal rotation, lateral shift, anterior drawer, distraction positive.
- SKEL world: y up, x to the subject's left, z forward.
- Missing data is NaN or absent, never 0.
- The estimator keeps no state between frames. A failed frame gets NaN and a status.
- Every random draw takes an explicit seed or `np.random.Generator`.

## Architecture (enforced by tests)

- `core/` imports only `core/`. `core/` never sees `Trial` or `Truth`.
- `learning/` sees truth (training targets). `core/correction/` never does. Holds carry measured bone poses as arrays.
- No module in `calibrated_kabsch` imports `knee_viz` or `wand_calibration`. `knee_viz` reads saved files and imports only `calibrated_kabsch.core`, `.data`, `.evaluation`, `.paths`.
- New layer or package: extend `calibrated_kabsch/tests/test_architecture.py` in the same commit.
- Default behaviour of existing code stays bit-identical unless a milestone says otherwise. `make regression` guards this.

## Code style

- Python 3.12, type hints on public functions, dataclasses for configs.
- No `print` in library modules. Use `logging.getLogger(__name__)`. Prints only in `commands/` and scripts.
- Short docstrings: what and why, units, shapes. No narration of obvious code, no milestone numbers or dates (they belong in `PROGRESS.md`).
- One file per registry variant (fitters, modes, artefact families, methods, commands), registered in one dict.
- Config hashes and saved ids (`row_A`, `prior_A`) identify saved results. A new setting stays out of the hash at its default.
- No new heavy dependency without a line in `PROGRESS.md` explaining why. Torch stays optional.

## Tests

- Every new module gets tests in the mirrored test folder.
- Fast suite under 90 seconds in CI, checked at milestone close (user, 2026-12-19). Mark anything slower `@pytest.mark.slow`.
- Tests needing SKEL models skip cleanly without them.

## Data and honesty

- Never commit `models/`, `output/`, recordings, `.npz` datasets, or anything from a patient.
- SKEL model files are licensed: never copy them anywhere outside `models/skel/`.
- Every synthetic result keeps its label (synthetic, ASSUMED STA amplitudes, TRACKING-ONLY for oracle calibration, ORACLE-FEATURES for oracle features).
- Never invent numbers. Results in `PROGRESS.md` and docs come from commands you ran, with the command next to the number.
