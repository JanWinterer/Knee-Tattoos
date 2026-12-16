"""Make a synthetic rigid trial with known motion, and run it.

    python calibrated_kabsch/scripts/make_synth_trial.py [--dof all|flexion_deg|...] [--noise-mm 0]

With zero noise, every DOF must come out with zero error.
"""

import argparse

from calibrated_kabsch import paths
from calibrated_kabsch.cli import run_trial
from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.sim import synth
from knee_viz.report import write_report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dof', default='all', choices=('all',) + knee_angles.DOF)
    ap.add_argument('--noise-mm', type=float, default=0.0)
    a = ap.parse_args()
    trial = synth.rigid_trial(a.dof, a.noise_mm)
    folder = trial_io.save(trial, paths.TRIALS / trial.name)
    _, out = run_trial(trial, folder)
    write_report(out)


if __name__ == '__main__':
    main()
