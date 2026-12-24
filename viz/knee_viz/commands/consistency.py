"""error_vs_k_<family>.png from the saved results of python -m calibrated_kabsch consistency (about 20 min, so this
command never starts it)."""

from __future__ import annotations

import argparse

from calibrated_kabsch import paths
from knee_viz.commands.common import print_written
from knee_viz.plots.consistency import write_consistency_figures

HELP = 'error against K holds from saved consistency results (synthetic, TRACKING-ONLY)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('folder', nargs='?', default=str(paths.CONSISTENCY), help='results (default %(default)s)')


def run(a: argparse.Namespace) -> None:
    print_written(write_consistency_figures(a.folder))
