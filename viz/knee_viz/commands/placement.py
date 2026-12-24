"""The strict tattoo placement on the SKEL mesh, from a dataset's saved layout files (synthetic)."""

from __future__ import annotations

import argparse

from knee_viz.commands.common import print_written
from knee_viz.plots.placement import write_placement_figures

HELP = 'strict placement on the SKEL mesh from saved layout files (synthetic)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('folder', help="folder of layout files <body_id>.npz (a dataset's layout/ folder)")
    parser.add_argument('--out', required=True, help='folder for placement_femur.png and placement_tibia.png')


def run(a: argparse.Namespace) -> None:
    print_written(write_placement_figures(a.folder, a.out))
