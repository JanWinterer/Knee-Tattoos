"""Make a trial, run the estimator on it, and draw its report.

    python scripts/make_trial.py synth [--dof all|flexion_deg|...] [--noise-mm 0]
        a rigid synthetic leg with known motion; without noise every DOF must come out exact
    python scripts/make_trial.py dense --npz output/knee_bend/knee_bend_anim_male_right.npz
        skin vertices as perfect markers; the error is the model's skin deformation (a test case, not a tattoo layout)
    python scripts/make_trial.py skel6dof --npz output/skel6dof/skel6dof_exam_standin_right_seed0.npz
        two trials of a 6-DOF npz (scripts/make_skel6dof.py): dense, and the true tattoo centres of a rendered layout
    python scripts/make_trial.py rendered --npz <npz> [--name <trial>] [--blender <path>]
        renders the leg in Blender and tracks the tattoos in the images (needs Blender and OpenCV)
    python scripts/make_trial.py rigid --markers <markers_camera.csv> [--name timer_rigid]
        the camera's noise floor from a recording of markers on one rigid object
    python scripts/make_trial.py standin-npz [--motion exam] [--side right]
        no trial: a SKEL-shaped stand-in npz, the input of the kinds above without the SKEL models

Trials go to output/calibrated_kabsch/trials/, runs to output/calibrated_kabsch/runs/<trial>/oracle/ (skel6dof: both
under output/skel6dof/). Calibration is the oracle: TRACKING-ONLY.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from calibrated_kabsch import paths, pipeline
from calibrated_kabsch.commands.run import run_trial
from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.data import rendered
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.recording import rigid_scene_trial
from calibrated_kabsch.data.skel import dense_trial
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.evaluation.tracker import pair_distance_stats
from calibrated_kabsch.sim import synth, tattoo_layout
from calibrated_kabsch.sim.motion_presets import load_motion
from calibrated_kabsch.sim.standin import make_standin_npz
from knee_viz.plots.run import plot_rigid_noise
from knee_viz.report import write_report

SKEL6DOF = paths.REPO / 'output' / 'skel6dof'
DEFAULT_BLENDER = Path.home() / 'Applications/Blender.app/Contents/MacOS/Blender'


def save_run_report(trial: Trial) -> tuple:
    """Save the trial, run it with the default settings, draw the report. Returns (RunResult, run folder)."""
    folder = trial_io.save(trial, paths.TRIALS / trial.name)
    result, out = run_trial(trial, folder)
    write_report(out)
    return result, out


def make_synth(a: argparse.Namespace) -> None:
    save_run_report(synth.rigid_trial(a.dof, a.noise_mm))


def make_dense(a: argparse.Namespace) -> None:
    save_run_report(dense_trial(a.npz, a.side, a.n_per_segment, a.band_above_mm, a.band_below_mm, a.seed))


def make_skel6dof(a: argparse.Namespace) -> None:
    """The dense and the layout trial of a 6-DOF npz. The error comes from the skin moving against the bones: the
    model's skinning plus the ASSUMED STA field."""

    def run_and_report(trial: Trial, trial_folder: Path) -> None:
        trial_io.save(trial, trial_folder)
        result = pipeline.run(trial)
        run_folder = SKEL6DOF / 'runs' / trial.name / 'oracle'
        pipeline.write(result, run_folder, trial_folder)
        figures = write_report(run_folder)
        print(result.label)
        columns = [c for c in result.summary.columns if c[1] in ('median', 'max')]
        print(result.summary[columns].round(3).to_string())
        print(f'Wrote {run_folder} ({len(figures)} figures)\n')

    npz_path = Path(a.npz).resolve()
    dense = dense_trial(npz_path, n_per_segment=a.n_per_segment)
    run_and_report(dense, SKEL6DOF / 'trials' / dense.name)
    layout_folder = SKEL6DOF / 'trials' / f'layout_{npz_path.stem}'
    try:
        trial = tattoo_layout.layout_trial(npz_path, layout_folder, a.layout_per_segment)
    except ValueError as error:
        # sim/tattoo_layout.py keeps its camera fixed and needs every tattoo visible in every frame
        print(
            f'Layout trial not possible for this motion: {error}. The layout camera is fixed at the pose-0 '
            'knee; motions that move the hip far (e.g. the exam heel slide) take the thigh out of view. '
            'Try the exam with the hip still: scripts/write_motion_preset.py exam --hip-per-knee 0.'
        )
        return
    run_and_report(trial, layout_folder)


def make_rendered(a: argparse.Namespace) -> None:
    """Tattoo layout and camera, Blender scene and frames, marker_tracking, then the trial from its detections."""

    def sh(cmd: list, cwd: Path = paths.REPO) -> None:
        print('$', ' '.join(str(c) for c in cmd), flush=True)
        subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)

    npz = Path(a.npz).resolve()
    if not npz.exists():
        raise SystemExit(
            f'{a.npz} not found. For SKEL: put skel_male.pkl / skel_female.pkl in models/skel/ and run '
            'run_knee_bend.py first. For the stand-in: scripts/make_trial.py standin-npz'
        )
    stem = npz.stem.removeprefix('knee_bend_anim_')
    folder = paths.TRIALS / (a.name or (f'skel_{stem}' if not stem.startswith('standin') else stem))
    tattoo_layout.prepare(npz, folder, n_per_segment=a.n_per_segment)
    scene, render = folder / 'scene.blend', folder / rendered.RENDER_DIR
    blender = [a.blender, '-b']
    sh([*blender, '--python', paths.REPO / 'viz/blender/blender_import_knee.py', '--', npz, scene, '--force'])
    export = [scene, '--python', paths.REPO / 'marker_tracking/blender/export_take.py', '--']
    sh([*blender, *export, '--spec', folder / rendered.SPEC_FILE, '--out', render])
    track = [sys.executable, '-m', 'marker_tracking.run', '--take', render, '--out', folder / rendered.TRACKED_DIR]
    sh(track, cwd=paths.REPO / 'marker_tracking')
    _, out = run_trial(rendered.build_trial(folder), folder)
    write_report(out)


def make_rigid(a: argparse.Namespace) -> None:
    """Nothing moves, so every reported angle and shift is tracking error. Also writes pair_distances.csv and
    real_noise.png."""
    trial = rigid_scene_trial(a.markers, a.name)
    folder = trial_io.save(trial, paths.TRIALS / trial.name)
    result, out = run_trial(trial, folder)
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
    g1, g2 = trial.extras['groups']
    print(
        f'Marker-level tracking noise: pair-distance SD median {np.median(pairs.sd_mm):.2f} mm '
        f'-> about {sigma:.2f} mm per marker; worst single deviation {np.abs(dev).max():.1f} mm'
    )
    plot_rigid_noise(
        result.estimates,
        result.summary['total'].loc[list(knee_angles.DOF)],
        dev,
        sigma,
        out / 'real_noise.png',
        f'{Path(a.markers).parent.parent.name} take, {len(result.estimates)} frames, {len(g1)}+{len(g2)} '
        'markers on a table, 0.3-0.7 m. Not a knee: angles are relative-pose noise of two marker groups.',
    )
    print(f'Wrote {out}/pair_distances.csv and real_noise.png')


def write_standin_npz(a: argparse.Namespace) -> None:
    """The stand-in in its own knee bend, or posed with a motion table (flexion and hip angles only, like SKEL)."""
    motion, out = None, a.out
    if a.motion:
        motion, name = load_motion(a.motion, a.seed)
        out = out or SKEL6DOF / f'skel_export_{name}_standin_{a.side}.npz'
    rigid_beyond_m = a.rigid_beyond_mm / 1000.0 if a.rigid_beyond_mm is not None else None
    make_standin_npz(a.side, out, motion=motion, rigid_beyond_m=rigid_beyond_m)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kinds = parser.add_subparsers(dest='kind', required=True, metavar='kind')

    def kind(name: str, make) -> argparse.ArgumentParser:
        sub = kinds.add_parser(name, help=make.__doc__)
        sub.set_defaults(make=make)
        return sub

    p = kind('synth', make_synth)
    p.add_argument('--dof', default='all', choices=('all', *knee_angles.DOF))
    p.add_argument('--noise-mm', type=float, default=0.0)
    p = kind('dense', make_dense)
    p.add_argument('--npz', required=True)
    p.add_argument('--side')
    p.add_argument('--n-per-segment', type=int, default=12)
    p.add_argument('--band-above-mm', type=float, default=100.0)
    p.add_argument('--band-below-mm', type=float, default=50.0)
    p.add_argument('--seed', type=int, default=0)
    p = kind('skel6dof', make_skel6dof)
    p.add_argument('--npz', required=True, help='6-DOF npz from scripts/make_skel6dof.py')
    p.add_argument('--n-per-segment', type=int, default=12, help='dense trial: markers per segment')
    p.add_argument('--layout-per-segment', type=int, default=8, help='layout trial: tattoos per segment')
    p = kind('rendered', make_rendered)
    p.add_argument('--npz', required=True)
    p.add_argument('--name', help='trial name (default from the npz, e.g. skel_male_right)')
    p.add_argument('--n-per-segment', type=int, default=8)
    p.add_argument('--blender', default=os.environ.get('BLENDER', str(DEFAULT_BLENDER)))
    p = kind('rigid', make_rigid)
    p.add_argument('--markers', required=True)
    p.add_argument('--name', default='timer_rigid')
    p = kind('standin-npz', write_standin_npz)
    p.add_argument('--side', choices=['right', 'left'], default='right')
    p.add_argument('--out')
    p.add_argument('--motion', help='motion preset name or motion CSV (sim/motion_presets.py)')
    p.add_argument('--seed', type=int, default=0, help='seed of the random motion preset')
    p.add_argument('--rigid-beyond-mm', type=float, help='skin further than this from the knee gets weight 0 or 1')
    a = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    a.make(a)


if __name__ == '__main__':
    main()
