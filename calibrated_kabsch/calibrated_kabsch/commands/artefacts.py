"""The figure data of artefact families (sim/artefacts/curves.py): curves.csv and artefacts.json. Synthetic, ASSUMED
amplitudes. python -m knee_viz artefacts draws them."""

from __future__ import annotations

import argparse

from calibrated_kabsch import paths
from calibrated_kabsch.sim.artefacts.curves import write_curves

HELP = 'figure data of artefact families (synthetic, ASSUMED amplitudes)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('config', nargs='+', help='family config(s) or folder(s) of them, e.g. configs/artefacts')
    parser.add_argument('--out', default=str(paths.ARTEFACTS), help='output folder (default %(default)s)')
    parser.add_argument('--bodies', type=int, default=3, help='stand-in bodies (default %(default)s)')
    parser.add_argument('--seed', type=int, default=0, help='population seed (default %(default)s)')


def run(a: argparse.Namespace) -> None:
    for path in write_curves(a.config, a.out, a.bodies, a.seed):
        print(f'Wrote {path}')
