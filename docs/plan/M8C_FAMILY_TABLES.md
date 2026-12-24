# M8c step 1 (rerun request): compact tables per family, run of 2026-12-18 (before tau per DOF)

Synthetic: SKEL bodies, SKEL skinning; ASSUMED artefact amplitudes and ASSUMED population consistency; oracle reference-hold calibration and simulator holds: TRACKING-ONLY. The oracle floor is CALIB_ORACLE, never a result; it is a least-squares fit, so compare against it on p95 (RMSE from the next run on), not the median.

The script `scripts/family_tables.py` named below was removed after this extraction (last version: tag `v0.2-xmas`).

Source: `output/calibrated_kabsch/consistency/table.md` of the step 6 run at `8ecc830` (`python -m calibrated_kabsch consistency`, six datasets, K = 0 to 5). Extracted, nothing recomputed: `.venv/bin/python scripts/family_tables.py output/calibrated_kabsch/consistency/table.md --dataset skel_pop32_c00 --dataset skel_pop32_c09 --max-k 3`.

Rows: holds only; row A (residual prior, all families, one tau per K); row B (residual prior, same family, one tau per K, upper bound); oracle floor (independent of K). K counts the extra holds (90, 30, 60 deg), the 0 deg reference hold is always included. Cells: median / p95 of |error| in deg, all frames, flagged included.

The test families are the four skin families of the mixes. `nonuniform` and `press` are in every mix (with `depth_noise_d456` and `dropout`), so they have no table of their own.

### linear_rigid

|deg|, median / p95, all frames, flagged included.

| K | method | skel_pop32_c00 flexion | skel_pop32_c00 varus | skel_pop32_c09 flexion | skel_pop32_c09 varus |
|---|---|---|---|---|---|
| 0 | holds only | 1.09 / 9.15 | 0.83 / 8.11 | 0.89 / 5.28 | 1.19 / 9.94 |
| 0 | row A | 1.06 / 8.17 | 0.90 / 7.63 | 0.50 / 3.22 | 1.30 / 8.69 |
| 0 | row B | 1.05 / 9.13 | 0.85 / 8.09 | 0.53 / 2.88 | 0.82 / 8.16 |
| 1 | holds only | 0.28 / 1.67 | 0.35 / 4.27 | 0.27 / 1.25 | 0.33 / 4.02 |
| 1 | row A | 0.27 / 1.69 | 0.35 / 4.26 | 0.27 / 1.25 | 0.33 / 4.03 |
| 1 | row B | 0.26 / 1.70 | 0.35 / 4.31 | 0.24 / 1.27 | 0.33 / 4.05 |
| 2 | holds only | 0.27 / 1.61 | 0.35 / 4.17 | 0.24 / 1.15 | 0.32 / 3.90 |
| 2 | row A | 0.26 / 1.62 | 0.35 / 4.20 | 0.25 / 1.21 | 0.33 / 3.83 |
| 2 | row B | 0.25 / 1.61 | 0.34 / 4.19 | 0.24 / 1.16 | 0.32 / 3.95 |
| 3 | holds only | 0.27 / 1.59 | 0.33 / 4.37 | 0.24 / 1.15 | 0.31 / 4.14 |
| 3 | row A | 0.24 / 1.55 | 0.34 / 4.33 | 0.23 / 1.18 | 0.31 / 3.98 |
| 3 | row B | 0.25 / 1.60 | 0.34 / 4.42 | 0.24 / 1.15 | 0.31 / 4.17 |
| any | oracle floor (CALIB_ORACLE) | 0.33 / 1.25 | 0.53 / 2.91 | 0.27 / 1.06 | 0.53 / 2.76 |

### nonlinear_flexion

|deg|, median / p95, all frames, flagged included.

| K | method | skel_pop32_c00 flexion | skel_pop32_c00 varus | skel_pop32_c09 flexion | skel_pop32_c09 varus |
|---|---|---|---|---|---|
| 0 | holds only | 1.32 / 5.76 | 1.16 / 10.64 | 0.91 / 5.24 | 4.36 / 10.04 |
| 0 | row A | 1.45 / 6.43 | 1.16 / 10.77 | 0.60 / 3.86 | 4.63 / 11.45 |
| 0 | row B | 1.32 / 5.89 | 1.00 / 9.48 | 0.64 / 3.52 | 0.67 / 3.57 |
| 1 | holds only | 0.57 / 2.33 | 0.43 / 3.26 | 0.39 / 2.51 | 1.28 / 3.43 |
| 1 | row A | 0.58 / 2.22 | 0.43 / 3.24 | 0.39 / 2.49 | 1.27 / 3.42 |
| 1 | row B | 0.58 / 2.34 | 0.43 / 3.21 | 0.41 / 2.09 | 0.50 / 2.55 |
| 2 | holds only | 0.37 / 1.97 | 0.31 / 3.35 | 0.31 / 2.30 | 0.43 / 3.09 |
| 2 | row A | 0.38 / 1.87 | 0.32 / 3.30 | 0.33 / 2.25 | 0.43 / 3.09 |
| 2 | row B | 0.37 / 1.96 | 0.31 / 3.32 | 0.31 / 2.19 | 0.42 / 2.95 |
| 3 | holds only | 0.35 / 1.93 | 0.30 / 3.53 | 0.30 / 2.25 | 0.39 / 3.37 |
| 3 | row A | 0.34 / 1.93 | 0.30 / 3.54 | 0.31 / 2.22 | 0.37 / 3.39 |
| 3 | row B | 0.35 / 1.93 | 0.31 / 3.49 | 0.30 / 2.21 | 0.39 / 3.30 |
| any | oracle floor (CALIB_ORACLE) | 0.38 / 1.58 | 0.44 / 2.40 | 0.40 / 1.75 | 0.46 / 2.27 |

### hip_driven

|deg|, median / p95, all frames, flagged included.

| K | method | skel_pop32_c00 flexion | skel_pop32_c00 varus | skel_pop32_c09 flexion | skel_pop32_c09 varus |
|---|---|---|---|---|---|
| 0 | holds only | 1.04 / 6.22 | 1.29 / 8.77 | 0.70 / 3.50 | 1.48 / 12.58 |
| 0 | row A | 0.61 / 4.66 | 0.95 / 8.85 | 0.49 / 3.05 | 1.48 / 11.71 |
| 0 | row B | 0.51 / 3.96 | 0.82 / 9.47 | 0.70 / 2.60 | 0.98 / 10.48 |
| 1 | holds only | 0.25 / 1.69 | 0.32 / 4.92 | 0.26 / 2.30 | 0.34 / 5.17 |
| 1 | row A | 0.24 / 1.69 | 0.32 / 4.98 | 0.25 / 2.30 | 0.34 / 5.16 |
| 1 | row B | 0.24 / 1.71 | 0.34 / 4.93 | 0.25 / 2.24 | 0.34 / 5.16 |
| 2 | holds only | 0.26 / 1.70 | 0.30 / 5.08 | 0.26 / 2.28 | 0.32 / 5.38 |
| 2 | row A | 0.23 / 1.69 | 0.30 / 5.12 | 0.24 / 2.15 | 0.33 / 5.42 |
| 2 | row B | 0.23 / 1.68 | 0.30 / 5.01 | 0.25 / 2.24 | 0.33 / 5.36 |
| 3 | holds only | 0.24 / 1.69 | 0.30 / 5.12 | 0.24 / 2.17 | 0.31 / 5.53 |
| 3 | row A | 0.22 / 1.76 | 0.30 / 5.13 | 0.23 / 2.14 | 0.32 / 5.57 |
| 3 | row B | 0.23 / 1.71 | 0.29 / 5.14 | 0.24 / 2.16 | 0.31 / 5.52 |
| any | oracle floor (CALIB_ORACLE) | 0.33 / 1.33 | 0.52 / 3.21 | 0.29 / 1.80 | 0.65 / 3.61 |

### hysteresis

|deg|, median / p95, all frames, flagged included.

| K | method | skel_pop32_c00 flexion | skel_pop32_c00 varus | skel_pop32_c09 flexion | skel_pop32_c09 varus |
|---|---|---|---|---|---|
| 0 | holds only | 1.18 / 5.67 | 1.55 / 5.44 | 0.94 / 4.93 | 1.36 / 5.02 |
| 0 | row A | 0.74 / 4.70 | 1.51 / 5.42 | 0.74 / 3.56 | 1.43 / 6.58 |
| 0 | row B | 0.85 / 4.28 | 0.99 / 5.22 | 0.62 / 3.17 | 1.28 / 5.15 |
| 1 | holds only | 0.50 / 4.15 | 0.81 / 5.37 | 0.56 / 2.92 | 0.86 / 5.32 |
| 1 | row A | 0.46 / 4.07 | 0.81 / 5.35 | 0.56 / 2.90 | 0.86 / 5.33 |
| 1 | row B | 0.50 / 4.16 | 0.80 / 5.36 | 0.56 / 2.90 | 0.86 / 5.29 |
| 2 | holds only | 0.50 / 4.17 | 0.81 / 5.48 | 0.55 / 2.89 | 0.84 / 5.43 |
| 2 | row A | 0.46 / 4.13 | 0.79 / 5.47 | 0.55 / 2.87 | 0.84 / 5.32 |
| 2 | row B | 0.50 / 4.16 | 0.80 / 5.49 | 0.55 / 2.88 | 0.83 / 5.41 |
| 3 | holds only | 0.50 / 4.19 | 0.81 / 5.54 | 0.55 / 2.89 | 0.84 / 5.43 |
| 3 | row A | 0.46 / 4.12 | 0.79 / 5.57 | 0.55 / 2.85 | 0.84 / 5.38 |
| 3 | row B | 0.50 / 4.18 | 0.80 / 5.51 | 0.55 / 2.87 | 0.84 / 5.38 |
| any | oracle floor (CALIB_ORACLE) | 0.48 / 3.96 | 1.06 / 4.90 | 0.56 / 2.78 | 1.18 / 4.67 |

## Reading (3 lines)

1. Row A from K = 1 on: a gain above 0.03 deg only in hysteresis at c00 (flexion 0.46 against 0.50 median at K = 1 to 3, p95 4.07 to 4.13 against 4.15 to 4.19); in every other family and at c09, row A is within 0.03 deg of holds only in median flexion and varus.
2. Row B (upper bound) from K = 1 on: one gain, nonlinear_flexion at c09, K = 1 (varus 0.50 / 2.55 against holds only 1.28 / 3.43, flexion p95 2.09 against 2.51), gone by K = 2 (varus 0.42 / 2.95 against 0.43 / 3.09); elsewhere within 0.03 deg in median.
3. Gap to the oracle floor (p95 at K = 3): all four families, larger in varus than in flexion: hip_driven varus 5.12 / 5.53 against 3.21 / 3.61 (c00 / c09), linear_rigid 4.37 / 4.14 against 2.91 / 2.76, nonlinear_flexion 3.53 / 3.37 against 2.40 / 2.27; hysteresis is the smallest (varus 5.54 / 5.43 against 4.90 / 4.67, flexion 4.19 / 2.89 against 3.96 / 2.78); flexion p95 gaps are 0.09 to 0.50 deg.

# Same tables for the rerun with tau per DOF and per K (rows A and B), 2026-12-18

Source: `output/calibrated_kabsch/consistency_dof/table.md` of `python -m calibrated_kabsch consistency --dataset output/calibrated_kabsch/datasets/skel_pop32_c00 --dataset output/calibrated_kabsch/datasets/skel_pop32_c05 --dataset output/calibrated_kabsch/datasets/skel_pop32_c09 --out output/calibrated_kabsch/consistency_dof` at `3f71173`. Extracted by `.venv/bin/python scripts/family_tables.py output/calibrated_kabsch/consistency_dof/table.md --dataset skel_pop32_c00 --dataset skel_pop32_c09 --max-k 3`. Cells: median / p95 / RMSE of |error| in deg, all frames, flagged included. Same labels as above (synthetic, ASSUMED, TRACKING-ONLY; the oracle floor is CALIB_ORACLE, compared on RMSE and p95).

### linear_rigid

|deg|, median / p95 / RMSE, all frames, flagged included.

| K | method | skel_pop32_c00 flexion | skel_pop32_c00 varus | skel_pop32_c09 flexion | skel_pop32_c09 varus |
|---|---|---|---|---|---|
| 0 | holds only | 1.09 / 9.15 / 3.46 | 0.83 / 8.11 / 3.29 | 0.89 / 5.28 / 2.50 | 1.19 / 9.94 / 4.13 |
| 0 | row A | 0.95 / 7.20 / 2.86 | 0.77 / 8.32 / 3.27 | 0.43 / 2.94 / 1.42 | 1.23 / 10.42 / 4.16 |
| 0 | row B | 0.91 / 7.81 / 3.03 | 0.98 / 8.36 / 3.41 | 0.51 / 2.67 / 1.32 | 0.80 / 8.29 / 3.41 |
| 1 | holds only | 0.28 / 1.67 / 0.75 | 0.35 / 4.27 / 1.65 | 0.27 / 1.25 / 0.63 | 0.33 / 4.02 / 1.70 |
| 1 | row A | 0.26 / 1.68 / 0.75 | 0.36 / 4.32 / 1.66 | 0.27 / 1.25 / 0.63 | 0.33 / 4.03 / 1.71 |
| 1 | row B | 0.26 / 1.70 / 0.75 | 0.36 / 4.37 / 1.66 | 0.24 / 1.27 / 0.61 | 0.33 / 4.04 / 1.70 |
| 2 | holds only | 0.27 / 1.61 / 0.72 | 0.35 / 4.17 / 1.66 | 0.24 / 1.15 / 0.58 | 0.32 / 3.90 / 1.73 |
| 2 | row A | 0.26 / 1.64 / 0.73 | 0.35 / 4.20 / 1.66 | 0.24 / 1.15 / 0.58 | 0.33 / 3.87 / 1.73 |
| 2 | row B | 0.25 / 1.62 / 0.72 | 0.35 / 4.11 / 1.65 | 0.24 / 1.16 / 0.58 | 0.33 / 3.94 / 1.72 |
| 3 | holds only | 0.27 / 1.59 / 0.72 | 0.33 / 4.37 / 1.69 | 0.24 / 1.15 / 0.58 | 0.31 / 4.14 / 1.75 |
| 3 | row A | 0.24 / 1.52 / 0.71 | 0.33 / 4.39 / 1.69 | 0.24 / 1.19 / 0.59 | 0.32 / 3.96 / 1.75 |
| 3 | row B | 0.25 / 1.59 / 0.72 | 0.33 / 4.36 / 1.69 | 0.23 / 1.17 / 0.58 | 0.31 / 4.16 / 1.74 |
| any | oracle floor (CALIB_ORACLE) | 0.33 / 1.25 / 0.65 | 0.53 / 2.91 / 1.41 | 0.27 / 1.06 / 0.54 | 0.53 / 2.76 / 1.47 |

### nonlinear_flexion

|deg|, median / p95 / RMSE, all frames, flagged included.

| K | method | skel_pop32_c00 flexion | skel_pop32_c00 varus | skel_pop32_c09 flexion | skel_pop32_c09 varus |
|---|---|---|---|---|---|
| 0 | holds only | 1.32 / 5.76 / 2.76 | 1.16 / 10.64 / 3.96 | 0.91 / 5.24 / 2.16 | 4.36 / 10.04 / 5.56 |
| 0 | row A | 1.68 / 6.41 / 2.99 | 1.13 / 10.62 / 3.92 | 0.60 / 3.48 / 1.50 | 4.32 / 11.22 / 5.84 |
| 0 | row B | 1.26 / 5.73 / 2.75 | 1.08 / 8.10 / 3.32 | 0.73 / 3.59 / 1.58 | 0.67 / 3.54 / 1.53 |
| 1 | holds only | 0.57 / 2.33 / 1.10 | 0.43 / 3.26 / 1.24 | 0.39 / 2.51 / 1.03 | 1.28 / 3.43 / 1.87 |
| 1 | row A | 0.58 / 2.22 / 1.08 | 0.44 / 3.26 / 1.25 | 0.39 / 2.45 / 1.02 | 1.27 / 3.39 / 1.86 |
| 1 | row B | 0.60 / 2.34 / 1.12 | 0.45 / 3.13 / 1.21 | 0.39 / 2.35 / 0.98 | 0.47 / 2.66 / 1.09 |
| 2 | holds only | 0.37 / 1.97 / 0.87 | 0.31 / 3.35 / 1.19 | 0.31 / 2.30 / 0.95 | 0.43 / 3.09 / 1.16 |
| 2 | row A | 0.38 / 1.84 / 0.84 | 0.31 / 3.33 / 1.19 | 0.31 / 2.29 / 0.95 | 0.43 / 3.06 / 1.14 |
| 2 | row B | 0.37 / 1.96 / 0.87 | 0.32 / 3.31 / 1.18 | 0.31 / 2.24 / 0.94 | 0.41 / 2.91 / 1.11 |
| 3 | holds only | 0.35 / 1.93 / 0.87 | 0.30 / 3.53 / 1.23 | 0.30 / 2.25 / 0.94 | 0.39 / 3.37 / 1.23 |
| 3 | row A | 0.33 / 1.92 / 0.86 | 0.30 / 3.55 / 1.24 | 0.30 / 2.20 / 0.93 | 0.38 / 3.41 / 1.23 |
| 3 | row B | 0.34 / 1.89 / 0.85 | 0.31 / 3.48 / 1.21 | 0.30 / 2.22 / 0.93 | 0.41 / 3.20 / 1.18 |
| any | oracle floor (CALIB_ORACLE) | 0.38 / 1.58 / 0.78 | 0.44 / 2.40 / 1.04 | 0.40 / 1.75 / 0.84 | 0.46 / 2.27 / 1.03 |

### hip_driven

|deg|, median / p95 / RMSE, all frames, flagged included.

| K | method | skel_pop32_c00 flexion | skel_pop32_c00 varus | skel_pop32_c09 flexion | skel_pop32_c09 varus |
|---|---|---|---|---|---|
| 0 | holds only | 1.04 / 6.22 / 2.45 | 1.29 / 8.77 / 3.55 | 0.70 / 3.50 / 1.64 | 1.48 / 12.58 / 4.84 |
| 0 | row A | 0.49 / 4.45 / 1.63 | 1.04 / 9.31 / 3.67 | 0.42 / 3.51 / 1.29 | 1.59 / 12.76 / 4.92 |
| 0 | row B | 0.50 / 3.96 / 1.54 | 0.77 / 9.67 / 3.68 | 0.58 / 3.23 / 1.44 | 1.03 / 9.73 / 4.20 |
| 1 | holds only | 0.25 / 1.69 / 0.73 | 0.32 / 4.92 / 1.88 | 0.26 / 2.30 / 0.95 | 0.34 / 5.17 / 2.11 |
| 1 | row A | 0.25 / 1.67 / 0.72 | 0.34 / 4.88 / 1.88 | 0.25 / 2.30 / 0.94 | 0.35 / 5.12 / 2.11 |
| 1 | row B | 0.23 / 1.73 / 0.72 | 0.32 / 4.93 / 1.89 | 0.24 / 2.15 / 0.90 | 0.34 / 5.16 / 2.11 |
| 2 | holds only | 0.26 / 1.70 / 0.72 | 0.30 / 5.08 / 1.90 | 0.26 / 2.28 / 0.94 | 0.32 / 5.38 / 2.13 |
| 2 | row A | 0.24 / 1.67 / 0.71 | 0.31 / 5.02 / 1.89 | 0.25 / 2.26 / 0.93 | 0.33 / 5.43 / 2.13 |
| 2 | row B | 0.22 / 1.72 / 0.72 | 0.31 / 5.12 / 1.93 | 0.23 / 2.16 / 0.90 | 0.33 / 5.35 / 2.13 |
| 3 | holds only | 0.24 / 1.69 / 0.72 | 0.30 / 5.12 / 1.91 | 0.24 / 2.17 / 0.92 | 0.31 / 5.53 / 2.16 |
| 3 | row A | 0.22 / 1.76 / 0.72 | 0.29 / 5.13 / 1.92 | 0.22 / 2.11 / 0.90 | 0.31 / 5.59 / 2.15 |
| 3 | row B | 0.23 / 1.71 / 0.73 | 0.31 / 5.22 / 1.95 | 0.24 / 2.14 / 0.90 | 0.31 / 5.51 / 2.16 |
| any | oracle floor (CALIB_ORACLE) | 0.33 / 1.33 / 0.62 | 0.52 / 3.21 / 1.58 | 0.29 / 1.80 / 0.81 | 0.65 / 3.61 / 1.82 |

### hysteresis

|deg|, median / p95 / RMSE, all frames, flagged included.

| K | method | skel_pop32_c00 flexion | skel_pop32_c00 varus | skel_pop32_c09 flexion | skel_pop32_c09 varus |
|---|---|---|---|---|---|
| 0 | holds only | 1.18 / 5.67 / 2.97 | 1.55 / 5.44 / 2.74 | 0.94 / 4.93 / 2.27 | 1.36 / 5.02 / 2.53 |
| 0 | row A | 0.74 / 4.62 / 2.30 | 1.48 / 5.12 / 2.66 | 0.72 / 3.07 / 1.53 | 1.46 / 5.39 / 2.64 |
| 0 | row B | 0.87 / 4.50 / 2.38 | 0.99 / 5.21 / 2.47 | 0.68 / 3.33 / 1.59 | 1.20 / 5.56 / 2.51 |
| 1 | holds only | 0.50 / 4.15 / 2.06 | 0.81 / 5.37 / 2.47 | 0.56 / 2.92 / 1.37 | 0.86 / 5.32 / 2.43 |
| 1 | row A | 0.46 / 4.09 / 2.05 | 0.80 / 5.43 / 2.47 | 0.56 / 2.89 / 1.36 | 0.86 / 5.30 / 2.42 |
| 1 | row B | 0.50 / 4.15 / 2.06 | 0.94 / 5.24 / 2.43 | 0.55 / 2.91 / 1.37 | 1.17 / 4.84 / 2.33 |
| 2 | holds only | 0.50 / 4.17 / 2.06 | 0.81 / 5.48 / 2.47 | 0.55 / 2.89 / 1.36 | 0.84 / 5.43 / 2.44 |
| 2 | row A | 0.46 / 4.13 / 2.04 | 0.79 / 5.48 / 2.47 | 0.55 / 2.87 / 1.36 | 0.84 / 5.33 / 2.43 |
| 2 | row B | 0.50 / 4.16 / 2.06 | 0.89 / 5.40 / 2.44 | 0.55 / 2.91 / 1.37 | 1.02 / 4.87 / 2.33 |
| 3 | holds only | 0.50 / 4.19 / 2.06 | 0.81 / 5.54 / 2.48 | 0.55 / 2.89 / 1.36 | 0.84 / 5.43 / 2.45 |
| 3 | row A | 0.46 / 4.12 / 2.06 | 0.78 / 5.57 / 2.49 | 0.54 / 2.85 / 1.35 | 0.84 / 5.39 / 2.46 |
| 3 | row B | 0.50 / 4.18 / 2.06 | 0.97 / 5.48 / 2.46 | 0.54 / 2.88 / 1.37 | 0.90 / 5.06 / 2.36 |
| any | oracle floor (CALIB_ORACLE) | 0.48 / 3.96 / 1.98 | 1.06 / 4.90 / 2.39 | 0.56 / 2.78 / 1.31 | 1.18 / 4.67 / 2.30 |

