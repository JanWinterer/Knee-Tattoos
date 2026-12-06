"""Simulate a knee exam, run the estimator on it, and write the error-budget figure and 3D viewer.

    python calibrated_kabsch/scripts/run_demo.py [--seed 0] [--real timer_rigid]

The scene is described in sim/scenario.py. If the rigid-object run from make_rigid_trial.py exists, the
viewer also shows its real-camera numbers.
"""
import argparse

import numpy as np
import pandas as pd

from calibrated_kabsch import paths, pipeline
from calibrated_kabsch.cli import run_trial
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.report import demo_viewer, plots
from calibrated_kabsch.sim import scenario

NOTES = ['How to read this', '',
         'Estimation error: the estimator gets the',
         'perfect skin points. What is left is skin',
         'drifting against bone, which a rigid fit',
         'cannot see. It grows away from the',
         'calibration pose (knee straight).', '',
         'Tracking error: the same estimator on the',
         "camera's points, compared with its own",
         'result on perfect points.']


def phase_spans(motion):
    spans = []
    for k, (name, *_rest) in enumerate(scenario.PHASES):
        idx = np.flatnonzero(motion.phase == k)
        if len(idx):
            spans.append((name, motion.t[idx[0]], motion.t[idx[-1]] + 1 / 30))
    return spans


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--real', default='timer_rigid', help='trial name of the rigid-scene run for the viewer')
    a = ap.parse_args()
    sim = scenario.simulate(seed=a.seed)
    trial = scenario.to_trial(sim)
    folder = trial_io.save(trial, paths.TRIALS / trial.name)
    # 'all': the demo's estimation run uses every true skin point, also the ones the camera cannot see
    result, out = run_trial(trial, folder, pipeline.RunConfig(clean_points='all'), run_name='oracle', report=False)

    t, spans = sim.motion.t, phase_spans(sim.motion)
    med, mx = result.marker_err_mm
    est = result.estimates
    plots.plot_error_budget(t, 'time (s)', result.errors, med, mx, est['n_markers_femur'], est['n_markers_tibia'],
                            out / 'errors.png', 'Where the knee-pose error comes from: skin drift vs camera tracking',
                            result.label, context=('The simulated exam: knee flexion (true)',
                                                   sim.motion.dof['flexion_deg'], 'deg'), spans=spans, notes=NOTES)
    plots.plot_dof(est, pd.DataFrame(sim.motion.dof), out / 'dof.png', label=result.label, x=t, xlabel='time (s)')
    real = demo_viewer.load_real(paths.run_dir(a.real, 'oracle'))
    data = demo_viewer.viewer_data(sim, result.results, est, result.errors, med, spans, real, result.label,
                                   scenario.FEMUR_LEN, scenario.TIBIA_LEN)
    demo_viewer.write_viewer(data, out)
    print(f'Marker tracking error: median {np.nanmedian(med):.2f} mm per tattoo')
    print(f'Wrote {out}/: errors.png, dof.png, viewer.html, web/' + ('' if real else ' (no real-camera section: run make_rigid_trial.py first)'))


if __name__ == '__main__':
    main()
