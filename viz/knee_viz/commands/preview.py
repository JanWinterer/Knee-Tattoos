"""Learning slice figures of test bodies: correction.png and flexion_error.png per body. python -m calibrated_kabsch
preview fits on the train bodies and applies the correction to the test body; --saved draws the saved numbers only."""

from __future__ import annotations

import argparse
from pathlib import Path

from calibrated_kabsch import paths
from knee_viz.commands.common import compute, print_written
from knee_viz.plots.preview import write_preview_figures

HELP = 'learning slice figures of test bodies (synthetic, TRACKING-ONLY)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        'dataset', nargs='?', default=str(paths.MAIN_DATASET), help='dataset folder (default %(default)s, SKEL bodies)'
    )
    parser.add_argument('--body', action='append', required=True, help='test body id (body:test); repeat for more')
    parser.add_argument('--out', help=f'folder of the numbers and PNGs (default {paths.PREVIEW}/<dataset>)')
    parser.add_argument('--holds', type=int, nargs='+', help='K holds (default: calibrated_kabsch preview default)')
    parser.add_argument('--saved', action='store_true', help='draw the saved numbers in <out>/<body>, compute nothing')


def run(a: argparse.Namespace) -> None:
    out = Path(a.out or paths.PREVIEW / Path(a.dataset).name)
    if not a.saved:
        bodies = [arg for body in a.body for arg in ('--body', body)]
        compute('preview', '--dataset', a.dataset, '--out', out, *bodies, *(['--holds', *a.holds] if a.holds else []))
    for body in a.body:
        print_written(write_preview_figures(out / body))
