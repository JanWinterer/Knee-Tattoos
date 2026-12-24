"""The learning viewer, one offline page. python -m calibrated_kabsch learning computes its files (held-out predictions
of every body, meshes of the median and the worst body); --saved builds the page from saved files."""

from __future__ import annotations

import argparse
from pathlib import Path

from calibrated_kabsch import paths
from knee_viz.commands.common import compute
from knee_viz.viewers.learning import learning_payload, write_learning_viewer

HELP = 'learning viewer: truth, Kabsch, holds only, prior + holds (synthetic)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--dataset', default=str(paths.MAIN_DATASET), help='dataset folder (default %(default)s)')
    parser.add_argument('--out', required=True, help='the HTML page to write')
    parser.add_argument('--files', help=f'folder of the learning files (default {paths.LEARNING}/<dataset>)')
    parser.add_argument('--motion', default='exam', help='motion shown (default %(default)s)')
    parser.add_argument('--rank-k', type=int, default=2, help='K of the body ranking (default %(default)s)')
    parser.add_argument('--saved', action='store_true', help='build the page from the saved files, compute nothing')


def run(a: argparse.Namespace) -> None:
    files = Path(a.files or paths.LEARNING / Path(a.dataset).name)
    if not a.saved:
        compute('learning', '--dataset', a.dataset, '--out', files, '--motion', a.motion, '--rank-k', a.rank_k)
    payload = learning_payload(files)
    if payload['rank_holds'] != a.rank_k:
        raise ValueError(f'{files}: ranked at K = {payload["rank_holds"]}, --rank-k {a.rank_k}; run without --saved')
    out = write_learning_viewer(files, a.out)
    for which in ('median', 'worst'):
        c = payload['bodies'][which]['which']
        print(f'{which} body: {c["body_id"]}, rank {c["rank"]} of {c["of"]} at K = {a.rank_k} ({c["family"]})')
    print(f'Wrote {out.resolve()}')
    print(f'Open it: open "{out.resolve()}"')
