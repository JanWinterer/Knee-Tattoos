"""Figures of one run, written into its folder. Make the run first: python -m calibrated_kabsch run --trial <trial>."""

from __future__ import annotations

import argparse
from pathlib import Path

from calibrated_kabsch import paths
from calibrated_kabsch.data.run_folder import RUN_JSON
from knee_viz.commands.common import print_written
from knee_viz.report import write_report

HELP = 'figures of one run folder'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('run', help='run folder, or <trial>/<run> under output/calibrated_kabsch/runs')


def resolve_run(arg: str) -> Path:
    """A run folder given as a path, or as <trial>/<run> under paths.RUNS."""
    for folder in (Path(arg), paths.RUNS / arg):
        if (folder / RUN_JSON).exists():
            return folder
    raise ValueError(f'no run at {arg!r} or {paths.RUNS / arg} (no {RUN_JSON}); see python -m calibrated_kabsch list')


def run(a: argparse.Namespace) -> None:
    folder = resolve_run(a.run)
    written = write_report(folder)
    if not written:
        print(f'{folder}: no ground truth, so no figures')
    print_written(written)
