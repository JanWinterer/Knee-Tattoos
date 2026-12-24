"""One figure per artefact family (synthetic, ASSUMED amplitudes). python -m calibrated_kabsch artefacts computes the
figure data (curves.csv, artefacts.json); --curves <folder> draws saved data without computing it again."""

from __future__ import annotations

import argparse
from pathlib import Path

from calibrated_kabsch import paths
from knee_viz.commands.common import compute, print_written
from knee_viz.plots.artefacts import write_artefact_figures

HELP = 'one PNG per artefact family (synthetic, ASSUMED amplitudes)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('config', nargs='*', help='family config(s) or folder(s) of them, e.g. configs/artefacts')
    parser.add_argument('--out', default=str(paths.ARTEFACTS), help='folder for data and PNGs (default %(default)s)')
    parser.add_argument('--bodies', type=int, default=3, help='stand-in bodies (default %(default)s)')
    parser.add_argument('--seed', type=int, default=0, help='population seed (default %(default)s)')
    parser.add_argument('--curves', help='draw the saved figure data in this folder, compute nothing')


def run(a: argparse.Namespace) -> None:
    if a.curves and a.config:
        raise ValueError('give family configs (to compute and draw) or --curves <folder> (to draw), not both')
    if not a.curves and not a.config:
        raise ValueError('give a family config or folder (e.g. configs/artefacts), or --curves <folder>')
    folder = Path(a.curves or a.out)
    if not a.curves:
        compute('artefacts', *a.config, '--out', folder, '--bodies', a.bodies, '--seed', a.seed)
    print_written(write_artefact_figures(folder))
