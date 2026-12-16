"""Measure the real camera's noise floor from a recording of markers on one rigid object.

    python calibrated_kabsch/scripts/make_rigid_trial.py --markers <markers_camera.csv> [--name timer_rigid]

Nothing moves, so every reported angle and shift is tracking error (see data/recording.py). Besides the
usual run folder this writes pair_distances.csv and real_noise.png. run_demo.py shows the result.
"""

import argparse
from pathlib import Path

import numpy as np

from calibrated_kabsch import paths
from calibrated_kabsch.cli import run_trial
from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.recording import rigid_scene_trial
from calibrated_kabsch.evaluation.tracker import pair_distance_stats
from calibrated_kabsch.report.plots import plot_rigid_noise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--markers', required=True)
    ap.add_argument('--name', default='timer_rigid')
    a = ap.parse_args()
    trial = rigid_scene_trial(a.markers, a.name)
    folder = trial_io.save(trial, paths.TRIALS / trial.name)
    result, out = run_trial(trial, folder, report=False)

    pairs = pair_distance_stats(trial.markers)
    pairs.to_csv(out / 'pair_distances.csv', index=False)
    dev = np.array(
        [
            np.linalg.norm(fr[ia] - fr[ib]) * 1000 - med
            for ia, ib, med in zip(pairs.id_a, pairs.id_b, pairs.median_mm, strict=True)
            for fr in trial.markers.values()
            if ia in fr and ib in fr
        ]
    )
    sigma = np.median(pairs.sd_mm) / np.sqrt(2)
    table = result.summary['total']
    g1, g2 = trial.extras['groups']
    print(
        f'Marker-level tracking noise: pair-distance SD median {np.median(pairs.sd_mm):.2f} mm '
        f'-> about {sigma:.2f} mm per marker; worst single deviation {np.abs(dev).max():.1f} mm'
    )
    plot_rigid_noise(
        result.estimates,
        table.loc[list(knee_angles.DOF)],
        dev,
        sigma,
        out / 'real_noise.png',
        f'{Path(a.markers).parent.parent.name} take, {len(result.estimates)} frames, {len(g1)}+{len(g2)} '
        'markers on a table, 0.3-0.7 m. Not a knee: angles are relative-pose noise of two marker groups.',
    )
    print(f'Wrote {out}/pair_distances.csv and real_noise.png')


if __name__ == '__main__':
    main()
