"""Command line for the figures of saved runs.

    python -m knee_viz report <run folder>     figures of one run, written into its folder
    python -m knee_viz report <trial>/<run>     the same, for a run under output/calibrated_kabsch/runs/
    python -m knee_viz artefacts <config>       one PNG per artefact family (synthetic, ASSUMED amplitudes)

Make the run first: python -m calibrated_kabsch run --trial <trial> (numbers only).

artefacts takes a family config or a folder of them (configs/artefacts). It runs
python -m calibrated_kabsch artefacts <config> as its own process, which saves the figure data
(curves.csv, artefacts.json), and draws the saved files; knee_viz itself never simulates.
--curves <folder> draws already saved figure data without computing it again.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from calibrated_kabsch import paths
from calibrated_kabsch.data.run_folder import RUN_JSON
from knee_viz.plots.artefacts import write_artefact_figures
from knee_viz.report import write_report


def resolve_run(arg: str) -> Path:
    """A run folder given as a path, or as <trial>/<run> under paths.RUNS."""
    for folder in (Path(arg), paths.RUNS / arg):
        if (folder / RUN_JSON).exists():
            return folder
    raise SystemExit(f'no run at {arg!r} or {paths.RUNS / arg} (no {RUN_JSON}); see python -m calibrated_kabsch list')


def artefact_figures(a: argparse.Namespace) -> None:
    """The artefacts command: compute the figure data in a separate process unless --curves, then draw."""
    if a.curves and a.config:
        raise SystemExit('give family configs (to compute and draw) or --curves <folder> (to draw), not both')
    folder = Path(a.curves or a.out)
    if not a.curves:
        if not a.config:
            raise SystemExit('give a family config or folder (e.g. configs/artefacts), or --curves <folder>')
        command = [sys.executable, '-m', 'calibrated_kabsch', 'artefacts', *a.config, '--out', str(folder)]
        command += ['--bodies', str(a.bodies), '--seed', str(a.seed)]
        if subprocess.run(command).returncode != 0:
            raise SystemExit('python -m calibrated_kabsch artefacts failed')
    try:
        written = write_artefact_figures(folder)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    for path in written:
        print(f'Wrote {path}')


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog='python -m knee_viz', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('report', help='figures of one run folder')
    r.add_argument('run', help='run folder, or <trial>/<run> under output/calibrated_kabsch/runs')
    f = sub.add_parser('artefacts', help='one PNG per artefact family (synthetic, ASSUMED amplitudes)')
    f.add_argument('config', nargs='*', help='family config(s) or folder(s) of them, e.g. configs/artefacts')
    f.add_argument('--out', default=str(paths.ARTEFACTS), help='folder for the data and PNGs (default %(default)s)')
    f.add_argument('--bodies', type=int, default=3, help='stand-in bodies (default %(default)s)')
    f.add_argument('--seed', type=int, default=0, help='population seed (default %(default)s)')
    f.add_argument('--curves', help='draw the saved figure data in this folder, compute nothing')
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')  # library warnings
    if a.cmd == 'artefacts':
        artefact_figures(a)
        return
    folder = resolve_run(a.run)
    try:
        written = write_report(folder)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if not written:
        print(f'{folder}: no ground truth, so no figures')
    for path in written:
        print(f'Wrote {path}')
