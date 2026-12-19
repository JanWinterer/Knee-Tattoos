"""
Knee-bend pipeline: SKEL export -> check -> Blender scene, for one or all cases.

    python run_knee_bend.py female left
    python run_knee_bend.py all --force    (all four cases, overwrite existing files)

Output goes to output/knee_bend/.

6-DOF generator (see docs/SKEL_6DOF.md): with --motion (a preset name or a motion CSV), SKEL is posed with
the motion's flexion and hip angles, scripts/make_skel6dof.py adds the other five knee values and the
optional skin artefact field (--sta, ASSUMED amplitudes), then the result is checked and imported into
Blender. Output goes to output/skel6dof/.

    python run_knee_bend.py male right --motion exam --sta configs/sta_default.json

Without Blender (not installed, or --no-blender), the Blender scene step is skipped with a message and the
npz files are still written and checked.

    python run_knee_bend.py male right --motion exam --sta configs/sta_default.json --no-blender

Body shape (M5): --betas-seed K [--betas-std S] or --betas b0,b1,... [--body-id NAME] export another body
than the average one (scripts/knee_bend_export.py). Its name (default b<K>) goes into every file name before
the gender, e.g. output/knee_bend/knee_bend_anim_b7_female_right.npz.

    python run_knee_bend.py female right --betas-seed 7 --no-blender
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from typing import NamedTuple

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join('output', 'knee_bend')
SKEL6DOF_DIR = os.path.join('output', 'skel6dof')
MOTION_PRESETS = ('knee_bend', 'exam', 'screw_home', 'random')  # calibrated_kabsch/sim/motion_presets.py


class BodyOptions(NamedTuple):
    """The body to export: its name in the file names ('' for SKEL's average body) and the export arguments."""

    name: str
    export_args: list[str]


AVERAGE_BODY = BodyOptions('', [])


def find_blender():
    """Path of the Blender executable: $BLENDER, then the PATH, then the usual install folder. None if not found."""
    if os.environ.get('BLENDER'):
        return os.environ['BLENDER']
    if shutil.which('blender'):
        return shutil.which('blender')
    if sys.platform == 'darwin':
        candidates = ['/Applications/Blender.app/Contents/MacOS/Blender']
    elif sys.platform == 'win32':
        # newest version last, e.g. C:\Program Files\Blender Foundation\Blender 5.3\blender.exe
        candidates = sorted(glob.glob(r'C:\Program Files\Blender Foundation\Blender*\blender.exe'))[::-1]
    else:
        candidates = []
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def run(step, cmd):
    """Run one step; stop everything if it fails."""
    print(f'--- {step}', flush=True)
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        sys.exit(f'FAILED at: {step}')


def build_scene(step, blender, npz, blend, force):
    """The Blender scene step, or a skip message when there is no Blender (blender None)."""
    if blender is None:
        print(f'--- {step}: skipped, no Blender. {npz} is written and checked; no {blend}.', flush=True)
        return
    run(
        step,
        [blender, '-b', '--python', os.path.join('viz', 'blender', 'blender_import_knee.py'), '--', npz, blend]
        + (['--force'] if force else []),
    )


def body_options(args):
    """BodyOptions of --betas-seed, --betas-std, --betas and --body-id.

    The name goes into the file names before the gender: --body-id, else b<seed>. Only the naming rules are
    checked here; scripts/knee_bend_export.py checks the rest (one of seed or betas, the clip).
    """
    given = [('--betas-seed', args.betas_seed), ('--betas-std', args.betas_std), ('--betas', args.betas)]
    export = [item for flag, value in given if value is not None for item in (flag, str(value))]
    if not export:
        if args.body_id:
            sys.exit('--body-id only works together with --betas-seed or --betas.')
        return AVERAGE_BODY
    if args.betas_seed is None and not args.body_id:
        sys.exit('Without --betas-seed, give --body-id: it names the files, so the average body files stay.')
    name = args.body_id or f'b{args.betas_seed}'
    return BodyOptions(name, export + ['--body-id', name])


def body_part(body):
    """The body's part of a file name: '<name>_' before the gender, or '' for the average body."""
    return f'{body.name}_' if body.name else ''


def run_case(gender, side, blender, force, body=AVERAGE_BODY):
    npz = os.path.join(OUT_DIR, f'knee_bend_anim_{body_part(body)}{gender}_{side}.npz')
    blend = os.path.join(OUT_DIR, f'knee_bend_{body_part(body)}{gender}_{side}.blend')
    print(f'\n===== {gender} {side}')
    # Check this first, so nothing is regenerated when the scene would not be saved anyway.
    if blender is not None and os.path.exists(os.path.join(ROOT, blend)) and not force:
        sys.exit(f'{blend} already exists (maybe edited by a teammate). Use --force to overwrite it.')
    # sys.executable = the Python running this script, i.e. the project's .venv
    run(
        '1/3 export SKEL',
        [sys.executable, os.path.join('scripts', 'knee_bend_export.py'), '--gender', gender, '--side', side]
        + body.export_args,
    )
    run('2/3 check export', [sys.executable, os.path.join('scripts', 'check_export.py'), npz])
    build_scene('3/3 build Blender scene', blender, npz, blend, force)


def motion_csv_and_name(motion, seed):
    """The motion CSV to export with, and the motion's short name. Presets are written to a CSV first."""
    if motion in MOTION_PRESETS:
        csv = os.path.join(SKEL6DOF_DIR, 'motion', f'{motion}.csv')
        run(
            f'0/5 write motion preset {motion}',
            [
                sys.executable,
                os.path.join('scripts', 'write_motion_preset.py'),
                motion,
                '--seed',
                str(seed),
                '--out',
                csv,
            ],
        )
        return csv, motion
    if not os.path.exists(os.path.join(ROOT, motion)):
        sys.exit(f'--motion {motion!r} is neither a preset {MOTION_PRESETS} nor an existing CSV file.')
    return motion, os.path.splitext(os.path.basename(motion))[0]


def sta_seed(sta, seed):
    """The seed that ends up in the 6-DOF file name: --seed if given, else the config's, else 0."""
    if seed is not None:
        return seed
    if sta:
        with open(os.path.join(ROOT, sta)) as f:
            return int(json.load(f).get('seed', 0))
    return 0


def run_case_6dof(gender, side, blender, force, motion, sta, seed, body=AVERAGE_BODY):
    """SKEL export posed with the motion -> 6-DOF correction and STA -> check -> Blender scene."""
    seed = sta_seed(sta, seed)
    print(
        f'\n===== {gender} {side}, motion {motion}, 6-DOF, seed {seed}' + (f', body {body.name}' if body.name else '')
    )
    csv, motion_name = motion_csv_and_name(motion, seed)
    stem = f'{motion_name}_{body_part(body)}{gender}_{side}'
    export = os.path.join(SKEL6DOF_DIR, f'skel_export_{stem}.npz')
    npz = os.path.join(SKEL6DOF_DIR, f'skel6dof_{stem}_seed{seed}.npz')
    blend = os.path.splitext(npz)[0] + '.blend'
    if blender is not None and os.path.exists(os.path.join(ROOT, blend)) and not force:
        sys.exit(f'{blend} already exists. Use --force to overwrite it.')
    run(
        '1/5 export SKEL with the motion',
        [
            sys.executable,
            os.path.join('scripts', 'knee_bend_export.py'),
            '--gender',
            gender,
            '--side',
            side,
            '--motion',
            csv,
            '--out',
            export,
        ]
        + body.export_args,
    )
    # the preset name (not its CSV) is passed on, so the output records that its amplitudes are ASSUMED
    make = [
        sys.executable,
        os.path.join('scripts', 'make_skel6dof.py'),
        '--npz',
        export,
        '--motion',
        motion,
        '--seed',
        str(seed),
        '--out',
        npz,
    ]
    run('2/5 add the 6-DOF knee motion and the STA field', make + (['--sta', sta] if sta else []))
    run('3/5 check export (6-DOF mode)', [sys.executable, os.path.join('scripts', 'check_export.py'), npz])
    build_scene('4/5 build Blender scene', blender, npz, blend, force)
    print(f'--- 5/5 done: {npz}')


def blender_or_skip(no_blender):
    """The Blender executable, or None (with a message) when --no-blender is set or Blender is not found."""
    if no_blender:
        print('--no-blender: the Blender scene step is skipped.', flush=True)
        return None
    blender = find_blender()
    if blender is None:
        print(
            'Blender not found ($BLENDER, PATH, the usual install folder): the Blender scene step is skipped. '
            'Set BLENDER to the blender executable to build the scenes.',
            flush=True,
        )
    return blender


def main(argv=None):
    parser = argparse.ArgumentParser(description='SKEL knee bend -> Blender, for one or all cases.')
    parser.add_argument('gender', choices=['male', 'female', 'all'])
    parser.add_argument('side', nargs='?', choices=['right', 'left'], default='right')
    parser.add_argument('--force', action='store_true', help='overwrite existing .blend files')
    parser.add_argument(
        '--no-blender', action='store_true', help='skip the Blender scene step (as when Blender is not found)'
    )
    parser.add_argument('--motion', help=f'6-DOF generator: motion preset {MOTION_PRESETS} or motion CSV')
    parser.add_argument('--sta', help='6-DOF generator: STA config JSON, e.g. configs/sta_default.json (default: off)')
    parser.add_argument(
        '--seed',
        type=int,
        help='6-DOF generator: STA seed and random-preset seed (default: the seed in the STA config, or 0)',
    )
    parser.add_argument('--betas-seed', type=int, help='body shape: draw the SKEL betas from this body seed')
    parser.add_argument('--betas-std', type=float, help='body shape: std of the drawn betas before the +-2.5 clip')
    parser.add_argument('--betas', help='body shape: comma-separated SKEL betas, the rest 0 (needs --body-id)')
    parser.add_argument('--body-id', help='body shape: name in the file names (default b<seed>)')
    args = parser.parse_args(argv)
    if (args.sta or args.seed is not None) and not args.motion:
        sys.exit('--sta and --seed only work together with --motion.')
    body = body_options(args)

    blender = blender_or_skip(args.no_blender)

    if args.gender == 'all':
        cases = [(g, s) for g in ('male', 'female') for s in ('right', 'left')]
    else:
        cases = [(args.gender, args.side)]
    for gender, side in cases:
        if args.motion:
            run_case_6dof(gender, side, blender, args.force, args.motion, args.sta, args.seed, body)
        else:
            run_case(gender, side, blender, args.force, body)
    print(
        f'\nDone: {len(cases)} case(s) in {SKEL6DOF_DIR if args.motion else OUT_DIR}'
        + ('' if blender else ' (no Blender scenes)')
    )


if __name__ == '__main__':
    main()
