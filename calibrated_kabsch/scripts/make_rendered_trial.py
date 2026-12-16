"""Render a SKEL knee bend in Blender, track it with marker_tracking, and run the estimator on it.

    python calibrated_kabsch/scripts/make_rendered_trial.py --npz output/knee_bend/knee_bend_anim_male_right.npz
        [--name skel_male_right] [--n-per-segment 8] [--blender <path>]

Needs Blender ($BLENDER or ~/Applications/Blender.app) and OpenCV. Steps:
    1. sim/tattoo_layout.py places the tattoos and the camera
    2. viz/blender/blender_import_knee.py builds scene.blend from the npz
    3. marker_tracking/blender/export_take.py renders colour and depth frames into render/
    4. marker_tracking.run detects the tattoos and writes tracked/
    5. data/rendered.py builds the Trial, which is then run
    6. python -m knee_viz report draws the figures and the 3D viewer from the run folder
To re-run only the estimator: python -m calibrated_kabsch run --trial <name>, then
python -m knee_viz report <name>/oracle for the figures and the viewer.
"""

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

from calibrated_kabsch import paths
from calibrated_kabsch.cli import run_trial
from calibrated_kabsch.data import rendered
from calibrated_kabsch.sim import tattoo_layout
from knee_viz.report import write_report

DEFAULT_BLENDER = Path.home() / 'Applications/Blender.app/Contents/MacOS/Blender'


def sh(cmd: list, cwd: Path = paths.REPO) -> None:
    print('$', ' '.join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--npz', required=True)
    ap.add_argument('--name', help='trial name (default from the npz, e.g. skel_male_right)')
    ap.add_argument('--n-per-segment', type=int, default=8)
    ap.add_argument('--blender', default=os.environ.get('BLENDER', str(DEFAULT_BLENDER)))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')  # library progress messages
    npz = Path(a.npz).resolve()
    if not npz.exists():
        raise SystemExit(
            f'{a.npz} not found. For SKEL: put skel_male.pkl / skel_female.pkl in models/skel/ and run '
            'run_knee_bend.py first. For the stand-in: calibrated_kabsch/scripts/make_standin_npz.py'
        )
    stem = npz.stem.removeprefix('knee_bend_anim_')
    name = a.name or (f'skel_{stem}' if not stem.startswith('standin') else stem)
    folder = paths.TRIALS / name

    tattoo_layout.prepare(npz, folder, n_per_segment=a.n_per_segment)
    sh(
        [
            a.blender,
            '-b',
            '--python',
            paths.REPO / 'viz/blender/blender_import_knee.py',
            '--',
            npz,
            folder / 'scene.blend',
            '--force',
        ]
    )
    sh(
        [
            a.blender,
            '-b',
            folder / 'scene.blend',
            '--python',
            paths.REPO / 'marker_tracking/blender/export_take.py',
            '--',
            '--spec',
            folder / rendered.SPEC_FILE,
            '--out',
            folder / rendered.RENDER_DIR,
        ]
    )
    sh(
        [
            sys.executable,
            '-m',
            'marker_tracking.run',
            '--take',
            folder / rendered.RENDER_DIR,
            '--out',
            folder / rendered.TRACKED_DIR,
        ],
        cwd=paths.REPO / 'marker_tracking',
    )
    trial = rendered.build_trial(folder)
    _, out = run_trial(trial, folder)
    write_report(out)  # figures and the 3D viewer


if __name__ == '__main__':
    main()
