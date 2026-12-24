"""The consistency study (experiments/studies/consistency): prior against holds only on datasets that differ in how much
the bodies have in common. python -m knee_viz consistency draws it. Synthetic, TRACKING-ONLY."""

from __future__ import annotations

import argparse
import json

from calibrated_kabsch import paths, pipeline
from calibrated_kabsch.experiments.studies.consistency import DEFAULT_DATASETS, run_consistency
from calibrated_kabsch.learning.folds import HOLDS
from calibrated_kabsch.sim.dataset_config import check_config_hash

HELP = 'study: prior against holds only by population consistency (synthetic, TRACKING-ONLY)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--dataset', action='append', help='dataset folder; repeat (default: the six variants)')
    parser.add_argument('--out', help=f'output folder (default {paths.CONSISTENCY})')
    parser.add_argument(
        '--holds',
        type=int,
        nargs='+',
        default=list(HOLDS),
        help='K extra holds besides the reference hold (default %(default)s)',
    )


def run(a: argparse.Namespace) -> None:
    folders = a.dataset or [str(f) for f in DEFAULT_DATASETS]
    for folder in folders:
        check_config_hash(folder)
    written = run_consistency(
        folders,
        a.out or paths.CONSISTENCY,
        tuple(a.holds),
        command=a.command_line,
        git_commit=pipeline.git_commit(),
        git_dirty=pipeline.git_dirty(),
    )
    record = json.loads((written / paths.CONSISTENCY_JSON).read_text())
    print(record['label'])
    family = record['family']
    s = record['sanity']
    if s['ok'] is not None:  # only datasets with an explicit consistency of 0
        print(f'Sanity ({family}, explicit consistency 0, no clear win): {"passed" if s["ok"] else "FAILED"}')
    for generator, rows in record['first_clear'].items():
        for row, hit in rows.items():
            where = 'never' if hit is None else f'consistency {hit["consistency"]}, K = {hit["holds"]}'
            print(f'First clear win, {family}, {generator}, row {row}: {where}')

    def per_k(rec: dict) -> str:  # per DOF: flexion / varus (all six in tau.csv)
        def text(tau) -> str:
            return f'{tau[0]:g}/{tau[1]:g}' if isinstance(tau, list) else f'{tau:g}'

        return ', '.join(f'K{k} {text(t["tau"])}' for k, t in rec['per_k'].items())

    for d in record['datasets']:
        for f in d['folds']:
            a, sp, b = f['tuning']['A'], f['tuning']['A-spline'], f['tuning']['B'].get(family)
            line = f'{d["name"]} fold {f["fold"]}: tau A ({per_k(a)})'
            line += f', tau A-spline {sp["tau"]:g} (noise scale {sp["noise_scale"]:g})'
            if b is not None:
                line += f', tau B {family} ({per_k(b)})'
            print(line)
    for row, c in record['grid_edges'].items():
        print(f'Grid edge, row {row}: tau {c["tau_at_edge"]}, noise scale {c["noise_at_edge"]} of {c["choices"]}')
    print(f'Wrote {written}')
