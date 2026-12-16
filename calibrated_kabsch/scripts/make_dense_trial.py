"""Make a trial from SKEL skin vertices (no rendering, no tracker), and run it.

    python calibrated_kabsch/scripts/make_dense_trial.py --npz output/knee_bend/knee_bend_anim_male_right.npz
        [--n-per-segment 12] [--band-above-mm 100] [--band-below-mm 50] [--seed 0]

This is a test case, not a proposed tattoo layout. Its error comes from SKEL's skin deformation.
"""

import argparse

from calibrated_kabsch import paths
from calibrated_kabsch.cli import run_trial
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.skel import dense_trial
from knee_viz.report import write_report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--npz', required=True)
    ap.add_argument('--side')
    ap.add_argument('--n-per-segment', type=int, default=12)
    ap.add_argument('--band-above-mm', type=float, default=100.0)
    ap.add_argument('--band-below-mm', type=float, default=50.0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    trial = dense_trial(a.npz, a.side, a.n_per_segment, a.band_above_mm, a.band_below_mm, a.seed)
    folder = trial_io.save(trial, paths.TRIALS / trial.name)
    _, out = run_trial(trial, folder)
    write_report(out)


if __name__ == '__main__':
    main()
