"""Run the estimator on a 6-DOF npz (scripts/make_skel6dof.py) with two trials, and write the reports.

    python calibrated_kabsch/scripts/make_skel6dof_trials.py --npz output/skel6dof/skel6dof_exam_standin_right_seed0.npz
        [--n-per-segment 12] [--layout-per-segment 8]

1. dense:  skin vertices outside the knee band as perfect markers (data/skel.dense_trial).
2. layout: the tattoo sites and camera that sim/tattoo_layout.py chooses for a rendered trial, with the
           true tattoo centres as markers (no rendering, no tracker). For the full render-and-track chain
           use make_rendered_trial.py on the same npz (needs Blender).

Both use the oracle calibration (TRACKING-ONLY). The error comes from the skin moving against the bones:
SKEL's (or the stand-in's) skinning plus the ASSUMED STA field. It is a test of the estimator, not a
measurement of real soft tissue.

Output: output/skel6dof/trials/<trial>/ and output/skel6dof/runs/<trial>/oracle/ (tables and figures).
"""

import argparse
import logging
from pathlib import Path

from calibrated_kabsch import pipeline
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.skel import dense_trial
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.tattoo_layout import layout_trial
from knee_viz.report import write_report

OUTPUT = REPO / 'output' / 'skel6dof'


def run_and_report(trial: Trial, trial_folder: Path) -> Path:
    """Save the trial, run the estimator (oracle calibration), write the tables and figures.

    Returns:
        The run folder.
    """
    trial_io.save(trial, trial_folder)
    result = pipeline.run(trial)
    run_folder = OUTPUT / 'runs' / trial.name / 'oracle'
    pipeline.write(result, run_folder, trial_folder)
    figures = write_report(run_folder)
    print(result.label)
    columns = [c for c in result.summary.columns if c[1] in ('median', 'max')]
    print(result.summary[columns].round(3).to_string())
    print(f'Wrote {run_folder} ({len(figures)} figures)\n')
    return run_folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--npz', required=True, help='6-DOF npz from scripts/make_skel6dof.py')
    parser.add_argument('--n-per-segment', type=int, default=12, help='dense trial: markers per segment')
    parser.add_argument('--layout-per-segment', type=int, default=8, help='layout trial: tattoos per segment')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')  # library progress messages
    npz_path = Path(args.npz).resolve()

    dense = dense_trial(npz_path, n_per_segment=args.n_per_segment)
    run_and_report(dense, OUTPUT / 'trials' / dense.name)

    layout_folder = OUTPUT / 'trials' / f'layout_{npz_path.stem}'
    try:
        trial = layout_trial(npz_path, layout_folder, args.layout_per_segment)
    except ValueError as error:
        # sim/tattoo_layout.py keeps its camera fixed and needs every tattoo visible in every frame
        print(
            f'Layout trial not possible for this motion: {error}. The layout camera is fixed at the pose-0 '
            'knee; motions that move the hip far (e.g. the exam heel slide) take the thigh out of view. '
            'Try the exam with the hip still: scripts/write_motion_preset.py exam --hip-per-knee 0.'
        )
        return
    run_and_report(trial, layout_folder)


if __name__ == '__main__':
    main()
