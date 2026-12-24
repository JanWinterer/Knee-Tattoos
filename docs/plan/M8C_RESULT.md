# M8c result: population consistency on SKEL bodies

> **SYNTHETIC. ASSUMED artefact amplitudes and ASSUMED population consistency, not measured. TRACKING-ONLY (oracle reference-hold calibration, simulator holds with true bone poses). Not clinically valid.** The oracle floor is CALIB_ORACLE: a reference, never a result.

**Source.** `output/calibrated_kabsch/consistency_dof/` (`table.csv`, `holds_saved.csv`), from `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m calibrated_kabsch consistency --dataset output/calibrated_kabsch/datasets/skel_pop32_c00 --dataset output/calibrated_kabsch/datasets/skel_pop32_c05 --dataset output/calibrated_kabsch/datasets/skel_pop32_c09 --out output/calibrated_kabsch/consistency_dof` at `3f71173`. 32 SKEL bodies per dataset, 4-fold split by body (stratified by family), every body tested once. Each method gets the 0 deg reference hold for free, and K counts the extra holds (90, 30, 60, 110, 15 deg, in that order). Row A is the population prior trained on all families, with tau per DOF and per K. Errors are pooled over the test bodies and motions, all frames included. The full log is in `docs/archive/PROGRESS_M0_M15.md` (M8c).

## Verdict

- **No clear win for the population prior.** At K = 0, row A recovers 18 to 73 % of the first extra hold's flexion gain in 10 of 12 family and consistency pairs.
- Row A is worse than holds only in nonlinear_flexion at c00 and c05.
- From K = 1 on, row A is within 0.05 deg of holds only in every family and consistency.
- Holds only is 0.04 to 0.11 deg flexion RMSE above the oracle floor from K = 3 on (0.06 to 0.33 at K = 1). So a flexion-only correction has no room left once a few holds are taken.
- The room left is the varus tail (p95 0.47 to 1.92 deg above the oracle at K = 3) and hip_driven, where the gap is largest.
- **Varus at K = 0 carries QUALIFY.** Row A's varus median is above holds only in 5 of 12 pairs (hip_driven c09, linear_rigid c09, hysteresis c05 and c09, nonlinear_flexion c05).
- The flexion correction leaks into varus through the joint-angle decomposition. Tau per DOF scales twist components and not the clinical angles, so it cannot separate the two.

## K = 0: fraction of the first hold's flexion gain

(holds only K0 - row K0) / (holds only K0 - holds only K1), median |flexion error|, unrounded (`holds_saved.csv`). Negative means worse than holds only with the reference hold alone. Row B is the same-family prior, an upper bound.

| family | c00 A / B | c05 A / B | c09 A / B |
|---|---|---|---|
| linear_rigid | 18 % / 22 % | 42 % / 41 % | 73 % / 61 % |
| hysteresis | 65 % / 46 % | 70 % / 77 % | 58 % / 68 % |
| hip_driven | 69 % / 68 % | 21 % / -10 % | 64 % / 26 % |
| nonlinear_flexion | -48 % / 8 % | -14 % / 12 % | 59 % / 34 % |

## Gap of holds only to the oracle floor

The table shows holds only minus oracle floor, in deg, from `table.csv`. The comparison is on RMSE and p95, since the oracle is a least-squares fit.

| family | c | flexion RMSE, K = 1 / K = 3 | varus RMSE, K = 3 | varus p95, K = 3 |
|---|---|---|---|---|
| linear_rigid | c00 / c05 / c09 | 0.10 / 0.07, 0.09 / 0.05, 0.08 / 0.04 | 0.27, 0.27, 0.27 | 1.46, 1.42, 1.37 |
| hysteresis | c00 / c05 / c09 | 0.09 / 0.08, 0.07 / 0.07, 0.06 / 0.05 | 0.10, 0.16, 0.16 | 0.64, 0.47, 0.77 |
| hip_driven | c00 / c05 / c09 | 0.10 / 0.09, 0.12 / 0.09, 0.14 / 0.11 | 0.33, 0.33, 0.34 | 1.91, 1.75, 1.92 |
| nonlinear_flexion | c00 / c05 / c09 | 0.33 / 0.09, 0.22 / 0.10, 0.19 / 0.10 | 0.19, 0.19, 0.20 | 1.13, 1.11, 1.10 |

## Caveats

- **SYNTHETIC.** These are SKEL bodies with simulated skin artefacts, not recordings. Real tissue may share more or less pattern across people than any level tested here.
- **ASSUMED amplitudes.** The artefact amplitudes and the population consistency (0, 0.5, 0.9) are assumptions, not measurements. The gains scale with them.
- **TRACKING-ONLY.** Calibration is the oracle at the reference hold, and the holds carry true bone poses. Real holds (touches, X-ray) add their own noise. That may favour the prior more than shown here, but this was not tested.
- **SKEL skinning pattern at c00.** SKEL skinning gives every body a shared flexion pattern, even at consistency 0. So c00 on SKEL is not "no shared pattern", and part of the row A gain at c00 (e.g. hip_driven 69 %) likely comes from the skinning, not from the artefact families. Evidence: with STA off, row A prior only gave 0.44 deg against 0.80 for Kabsch (PROGRESS, M8c step 6 reading).
- Small numbers: 32 bodies per dataset, 8 per family. From K = 1 on the differences are 0.01 to 0.05 deg, below anything a hold count can resolve.

## What follows

- M9 (hip proxy) moves to January and merges with M18. Test: row A with the hip proxy must pass the clear-win rule on hip_driven at K >= 1.
- The Christmas path is M10 to M15 (MASTER_PLAN section 9), with row A and tau per DOF and K as the correction in the estimator.
