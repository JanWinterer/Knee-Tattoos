"""Consistency study: how much must knees have in common before the population prior beats holds only, and with how
many holds?

Datasets that differ only in population consistency (the share of the artefact that all bodies have in common) go
through the standard evaluation loop (4 folds by body, evaluate.py) with these rows:

    A          residual prior, bodies of every skin family (the realistic row; method id row_A)
    B          residual prior, bodies of the test body's family only (an upper bound; row_B)
    A-spline   spline prior, tuned (prior_spline)
    A-untuned  spline prior as fitted (prior_spline_untuned), in the CSV files only

next to holds only, plain Kabsch and the oracle floor (a reference, never a result, never in a verdict). The skin
family MAIN_FAMILY gets the reading, the others are secondary.

Clear margin: a row beats holds only with the same K when, for flexion and for varus, (a) its median |error| is at most
MARGIN x holds only, (b) its p95 is not larger, and (c) its per-body median is lower in at least WIN_SHARE of the test
bodies. Bodies and motions are pooled, flagged frames included.

Sanity row: at an explicit consistency of 0 (the key population_consistency in the dataset's config file) the prior must
not win, because the bodies share nothing.

Holds saved: for rows A and B at K = 0 and 1, the smallest K at which holds only's median |flexion error| is at most the
row's. At K = 0 also the share of the first hold's gain: (holds only K0 - row) / (holds only K0 - holds only K1).

Files in <out>/ (errors in deg):
    errors.csv        dataset, generator, consistency, family, fold, body_id, motion, method, row, holds, frame,
                      flags, first_pass_flexion_deg, flexion_deg, varus_deg
    per_body.csv      dataset .. family, method, row, holds, body_id, dof, median_abs
    table.csv         dataset, generator, consistency, family, method, row, holds, dof, median_abs, p95_abs,
                      rmse_abs, n_frames, median_abs_in_band, p95_abs_in_band, rmse_abs_in_band, n_in_band,
                      n_flagged
    verdicts.csv      dataset, generator, consistency, family, row, holds, dof, median_abs,
                      reference_median_abs, ratio, p95_abs, reference_p95_abs, rmse_abs, reference_rmse_abs,
                      wins, n_bodies, median_ok,
                      p95_ok, wins_ok, clear, clear_both (flexion and varus); the reference is holds only
    kabsch_verdicts.csv  the same against plain Kabsch, every family pooled (family 'all')
    holds_saved.csv   dataset, generator, consistency, family, row, holds, median_abs, rmse_abs (flexion, deg),
                      holds_only_needs (K, NaN if none), holds_only_needs_text, holds_saved (that K minus holds),
                      fraction_of_first_hold (K = 0 rows; NaN else)
    tau.csv           dataset, generator, consistency, fold, row, family, holds (the K of a per-K tau; empty for
                      A-spline), dof (rows A and B; empty for A-spline), tuned, tau, noise_scale, median (the
                      DOF's inner median at its tau), median_assembled, objective (rows A, B: the assembled
                      prior's), objective_uniform, tau_uniform, objective_untuned, tau_at_edge, noise_at_edge,
                      at_grid_edge, n_bodies
    table.md          the tables and verdicts in Markdown (main family, then the secondary ones, the tau per fold
                      with the grid-edge counts, against plain Kabsch), with the labels; rows TABLE_ROWS only
    consistency.json  labels, command settings, datasets (folds, fits, tuning grids), sanity, first clear wins

Synthetic data, ASSUMED artefact amplitudes and population consistency, oracle calibration and simulator holds:
TRACKING-ONLY.
"""

from __future__ import annotations

from calibrated_kabsch.experiments.studies.consistency.run import DEFAULT_DATASETS, run_consistency

__all__ = ['DEFAULT_DATASETS', 'run_consistency']
