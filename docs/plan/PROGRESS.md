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
| M15b Slimmer code, robustness experiment, interactive demo | IN PROGRESS, local branch `slim-down`, not pushed (user) | see `git log --grep '^M15b'` | 2026-12-24 |

Status values: TODO, IN PROGRESS, DONE, BLOCKED (with reason).

## Log

Newest entry on top. Per milestone: plan, what changed (files), commands run with results, open issues, next step.
Entries M0 to M15: `docs/archive/PROGRESS_M0_M15.md`.
