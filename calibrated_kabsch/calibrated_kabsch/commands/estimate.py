"""The estimator with the learned correction on one trial (correction_run.py): a saved model (fit), the oracle calibration
of the holds shard and K extra holds. Writes estimates.csv, bones.npz, calibration.json, estimate.json, and errors.csv
when the trial has truth. Synthetic holds from ground truth: CALIB_ORACLE, TRACKING-ONLY."""

from __future__ import annotations

import argparse
from pathlib import Path

from calibrated_kabsch import correction_run

HELP = 'estimator with the learned correction (synthetic holds, CALIB_ORACLE)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--trial', required=True, help='dataset shard (.npz) or saved trial folder')
    parser.add_argument('--model', required=True, help='fitted correction folder (model.json, model.npz)')
    parser.add_argument('--holds', required=True, help="the body's holds shard (.npz)")
    parser.add_argument('--out', required=True, help='output folder')
    parser.add_argument(
        '--k',
        type=int,
        default=correction_run.DEFAULT_K,
        help='extra holds besides the reference (default %(default)s)',
    )


def run(a: argparse.Namespace) -> None:
    record = correction_run.run_estimate(a.trial, a.model, a.holds, a.out, a.k)
    print(f'Wrote {Path(a.out).resolve()}')
    print(correction_run.summary_line(record))
