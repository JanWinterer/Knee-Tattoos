"""Command line for the figures of saved runs.

    python -m knee_viz report <run folder>     figures of one run, written into its folder
    python -m knee_viz report <trial>/<run>     the same, for a run under output/calibrated_kabsch/runs/

Make the run first: python -m calibrated_kabsch run --trial <trial> (numbers only).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from calibrated_kabsch import paths
from calibrated_kabsch.data.run_folder import RUN_JSON
from knee_viz.report import write_report


def resolve_run(arg: str) -> Path:
    """A run folder given as a path, or as <trial>/<run> under paths.RUNS."""
    for folder in (Path(arg), paths.RUNS / arg):
        if (folder / RUN_JSON).exists():
            return folder
    raise SystemExit(f'no run at {arg!r} or {paths.RUNS / arg} (no {RUN_JSON}); see python -m calibrated_kabsch list')


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog='python -m knee_viz', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('report', help='figures of one run folder')
    r.add_argument('run', help='run folder, or <trial>/<run> under output/calibrated_kabsch/runs')
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')  # library warnings
    folder = resolve_run(a.run)
    try:
        written = write_report(folder)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if not written:
        print(f'{folder}: no ground truth, so no figures')
    for path in written:
        print(f'Wrote {path}')
