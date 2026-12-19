# M13b step 4: old layout against strict placement (E0)

Synthetic SKEL bodies, ASSUMED artefact amplitudes and population consistency, TRACKING-ONLY; the angle floor is CALIB_ORACLE (a reference, never a result). Strict placement: council report 02, A2.7, surface points, two cameras (MASTER_PLAN 9).

Run: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch.experiments run configs/experiments/e0_strict.json` at `7666445` (clean), 871 s, output `outputs/experiments/e0_strict/b9c6340ecefcd3a10ffbbda9755f129d4c09eedd/`. Table: `.venv/bin/python outputs/logs/m13b_old_vs_strict.py outputs/experiments/e0_strict/b9c6340ecefcd3a10ffbbda9755f129d4c09eedd/errors.csv outputs/logs/m13b_old_vs_strict.md`. 4-fold split by body, seed 0; test bodies only; every frame (flagged frames included), as table.csv. Median and RMSE of the error, deg, exam and random only (both unchanged between the layouts); screw_home_supine on its own at the end. Datasets: skel_pop32_cXX (old) and skel_pop32_strict_cXX.

## Old against strict, exam and random only

| dataset | family | method | flexion median, old / strict | flexion RMSE, old / strict | varus median, old / strict | varus RMSE, old / strict |
|---|---|---|---|---|---|---|
| c00 | hip_driven | Kabsch | 0.92 / 1.74 | 2.50 / 4.77 | 1.19 / 1.80 | 3.90 / 5.28 |
| c00 | hip_driven | holds only K=1 | 0.22 / 0.42 | 0.52 / 0.67 | 0.27 / 0.63 | 0.75 / 1.21 |
| c00 | hip_driven | row A K=0 | 0.58 / 1.36 | 1.77 / 3.09 | 0.93 / 1.22 | 4.02 / 3.49 |
| c00 | hip_driven | row A K=1 | 0.22 / 0.38 | 0.52 / 0.64 | 0.28 / 0.61 | 0.76 / 1.20 |
| c00 | hip_driven | angle floor | 0.31 / 0.30 | 0.57 / 0.57 | 0.44 / 0.58 | 1.13 / 1.12 |
| c00 | hysteresis | Kabsch | 0.97 / 1.98 | 2.83 / 4.83 | 1.57 / 2.06 | 2.86 / 5.62 |
| c00 | hysteresis | holds only K=1 | 0.46 / 0.60 | 2.09 / 2.17 | 0.62 / 0.86 | 2.27 / 2.90 |
| c00 | hysteresis | row A K=0 | 0.65 / 1.26 | 2.30 / 3.18 | 1.48 / 1.89 | 2.77 / 4.18 |
| c00 | hysteresis | row A K=1 | 0.40 / 0.57 | 2.08 / 2.14 | 0.61 / 0.88 | 2.27 / 2.90 |
| c00 | hysteresis | angle floor | 0.44 / 0.50 | 2.02 / 2.11 | 0.94 / 0.92 | 2.30 / 2.83 |
| c00 | linear_rigid | Kabsch | 1.02 / 2.17 | 3.55 / 5.99 | 0.82 / 2.30 | 3.45 / 5.99 |
| c00 | linear_rigid | holds only K=1 | 0.25 / 0.42 | 0.55 / 0.72 | 0.30 / 0.64 | 1.06 / 1.22 |
| c00 | linear_rigid | row A K=0 | 0.92 / 1.35 | 2.99 / 3.24 | 0.73 / 1.26 | 3.41 / 3.28 |
| c00 | linear_rigid | row A K=1 | 0.23 / 0.36 | 0.55 / 0.68 | 0.31 / 0.62 | 1.07 / 1.21 |
| c00 | linear_rigid | angle floor | 0.31 / 0.32 | 0.61 / 0.63 | 0.48 / 0.61 | 1.20 / 1.15 |
| c00 | nonlinear_flexion | Kabsch | 1.31 / 1.88 | 2.70 / 5.97 | 1.19 / 2.91 | 4.24 / 6.54 |
| c00 | nonlinear_flexion | holds only K=1 | 0.52 / 0.63 | 0.94 / 1.14 | 0.37 / 0.80 | 0.69 / 1.23 |
| c00 | nonlinear_flexion | row A K=0 | 1.79 / 2.04 | 3.06 / 4.50 | 1.15 / 1.90 | 4.16 / 4.52 |
| c00 | nonlinear_flexion | row A K=1 | 0.52 / 0.63 | 0.90 / 1.08 | 0.38 / 0.78 | 0.70 / 1.23 |
| c00 | nonlinear_flexion | angle floor | 0.35 / 0.35 | 0.65 / 0.61 | 0.40 / 0.57 | 0.78 / 0.91 |
| c05 | hip_driven | Kabsch | 0.62 / 1.34 | 1.73 / 3.50 | 1.42 / 0.99 | 4.74 / 2.04 |
| c05 | hip_driven | holds only K=1 | 0.22 / 0.44 | 0.55 / 0.72 | 0.28 / 0.61 | 0.83 / 1.00 |
| c05 | hip_driven | row A K=0 | 0.73 / 0.81 | 1.39 / 1.97 | 1.16 / 1.07 | 3.70 / 2.34 |
| c05 | hip_driven | row A K=1 | 0.20 / 0.39 | 0.54 / 0.66 | 0.28 / 0.58 | 0.83 / 0.96 |
| c05 | hip_driven | angle floor | 0.28 / 0.28 | 0.60 / 0.56 | 0.54 / 0.53 | 1.23 / 0.89 |
| c05 | hysteresis | Kabsch | 0.93 / 1.94 | 2.51 / 4.81 | 0.78 / 1.20 | 2.27 / 2.90 |
| c05 | hysteresis | holds only K=1 | 0.49 / 0.58 | 1.81 / 1.74 | 0.45 / 0.81 | 1.81 / 2.03 |
| c05 | hysteresis | row A K=0 | 0.64 / 0.67 | 1.94 / 2.02 | 1.18 / 1.18 | 3.40 / 2.39 |
| c05 | hysteresis | row A K=1 | 0.44 / 0.54 | 1.79 / 1.71 | 0.45 / 0.85 | 1.81 / 2.05 |
| c05 | hysteresis | angle floor | 0.48 / 0.45 | 1.78 / 1.68 | 0.69 / 0.82 | 1.83 / 1.94 |
| c05 | linear_rigid | Kabsch | 1.07 / 2.81 | 3.12 / 6.40 | 1.14 / 1.37 | 3.71 / 2.83 |
| c05 | linear_rigid | holds only K=1 | 0.25 / 0.38 | 0.56 / 0.65 | 0.29 / 0.62 | 1.07 / 1.23 |
| c05 | linear_rigid | row A K=0 | 0.77 / 0.89 | 2.40 / 2.61 | 0.90 / 0.86 | 3.40 / 2.22 |
| c05 | linear_rigid | row A K=1 | 0.25 / 0.35 | 0.58 / 0.63 | 0.29 / 0.59 | 1.07 / 1.23 |
| c05 | linear_rigid | angle floor | 0.30 / 0.31 | 0.57 / 0.58 | 0.48 / 0.58 | 1.21 / 1.13 |
| c05 | nonlinear_flexion | Kabsch | 1.07 / 2.04 | 2.26 / 5.90 | 3.44 / 4.05 | 5.55 / 5.90 |
| c05 | nonlinear_flexion | holds only K=1 | 0.41 / 0.55 | 0.76 / 0.89 | 0.90 / 1.22 | 1.38 / 1.98 |
| c05 | nonlinear_flexion | row A K=0 | 1.19 / 1.63 | 2.33 / 3.18 | 4.08 / 2.82 | 7.00 / 4.81 |
| c05 | nonlinear_flexion | row A K=1 | 0.43 / 0.53 | 0.77 / 0.84 | 0.90 / 1.06 | 1.37 / 1.72 |
| c05 | nonlinear_flexion | angle floor | 0.34 / 0.34 | 0.65 / 0.58 | 0.44 / 0.53 | 0.78 / 0.86 |
| c09 | hip_driven | Kabsch | 0.63 / 1.28 | 1.47 / 2.91 | 1.41 / 0.89 | 5.35 / 1.92 |
| c09 | hip_driven | holds only K=1 | 0.22 / 0.50 | 0.59 / 0.82 | 0.28 / 0.59 | 0.92 / 0.93 |
| c09 | hip_driven | row A K=0 | 0.52 / 1.40 | 1.43 / 1.99 | 1.59 / 1.06 | 5.43 / 2.21 |
| c09 | hip_driven | row A K=1 | 0.22 / 0.42 | 0.59 / 0.75 | 0.29 / 0.55 | 0.92 / 0.87 |
| c09 | hip_driven | angle floor | 0.26 / 0.30 | 0.65 / 0.65 | 0.56 / 0.51 | 1.36 / 0.81 |
| c09 | hysteresis | Kabsch | 0.83 / 1.84 | 2.11 / 4.75 | 1.25 / 1.10 | 2.55 / 2.43 |
| c09 | hysteresis | holds only K=1 | 0.51 / 0.58 | 1.35 / 1.24 | 0.66 / 0.79 | 2.20 / 1.96 |
| c09 | hysteresis | row A K=0 | 0.66 / 0.58 | 1.55 / 1.31 | 1.42 / 1.19 | 2.70 / 2.49 |
| c09 | hysteresis | row A K=1 | 0.52 / 0.54 | 1.35 / 1.19 | 0.67 / 0.82 | 2.19 / 1.99 |
| c09 | hysteresis | angle floor | 0.54 / 0.45 | 1.38 / 1.14 | 1.03 / 0.77 | 2.19 / 1.86 |
| c09 | linear_rigid | Kabsch | 0.83 / 2.61 | 2.52 / 6.00 | 1.11 / 0.90 | 4.23 / 1.64 |
| c09 | linear_rigid | holds only K=1 | 0.24 / 0.38 | 0.55 / 0.59 | 0.29 / 0.60 | 1.07 / 1.16 |
| c09 | linear_rigid | row A K=0 | 0.45 / 0.63 | 1.49 / 1.75 | 1.14 / 0.73 | 4.25 / 1.61 |
| c09 | linear_rigid | row A K=1 | 0.24 / 0.33 | 0.55 / 0.56 | 0.29 / 0.56 | 1.08 / 1.16 |
| c09 | linear_rigid | angle floor | 0.27 / 0.29 | 0.53 / 0.52 | 0.49 / 0.56 | 1.24 / 1.06 |
| c09 | nonlinear_flexion | Kabsch | 0.81 / 2.13 | 1.87 / 5.47 | 4.49 / 4.47 | 5.83 / 5.28 |
| c09 | nonlinear_flexion | holds only K=1 | 0.32 / 0.44 | 0.67 / 0.70 | 1.16 / 1.62 | 1.73 / 2.39 |
| c09 | nonlinear_flexion | row A K=0 | 0.66 / 0.73 | 1.49 / 1.90 | 4.35 / 4.29 | 6.11 / 5.33 |
| c09 | nonlinear_flexion | row A K=1 | 0.32 / 0.43 | 0.67 / 0.65 | 1.15 / 1.36 | 1.72 / 2.08 |
| c09 | nonlinear_flexion | angle floor | 0.33 / 0.33 | 0.64 / 0.54 | 0.44 / 0.51 | 0.77 / 0.85 |

## M8c checks (RMSE differences, deg; range over the four families)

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

## screw_home_supine on its own (strict only; RMSE flexion / varus, deg, range over families)

- c00: Kabsch 5.22-6.68 / 5.61-7.06; holds only K=1 0.51-1.92 / 0.80-2.45; row A K=0 3.13-5.03 / 3.14-4.65; row A K=1 0.44-1.87 / 0.79-2.46; angle floor 0.47-1.86 / 0.75-2.43
- c05: Kabsch 3.97-7.12 / 2.05-6.64; holds only K=1 0.45-1.52 / 0.78-1.88; row A K=0 1.78-3.51 / 2.10-5.14; row A K=1 0.42-1.48 / 0.78-1.68; angle floor 0.45-1.47 / 0.74-1.63
- c09: Kabsch 3.30-6.78 / 1.66-6.00; holds only K=1 0.42-1.09 / 0.77-2.29; row A K=0 1.13-2.08 / 1.45-5.86; row A K=1 0.41-1.01 / 0.77-1.94; angle floor 0.45-1.00 / 0.73-1.52