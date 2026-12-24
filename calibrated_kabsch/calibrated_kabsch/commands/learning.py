"""The files the 3D viewer reads: predictions of every body, each held out in its fold (experiments/viewer_predictions.py),
and the skin and bone meshes of one motion for the median and the worst body (sim/body_view.py; SKEL bodies need the
licensed models). python -m knee_viz learning builds the page. Synthetic, TRACKING-ONLY."""

from __future__ import annotations

import argparse
from pathlib import Path

from calibrated_kabsch import paths
from calibrated_kabsch.data.dataset import resolve_dataset
from calibrated_kabsch.experiments import viewer_predictions
from calibrated_kabsch.sim.body_view import write_body_view
from calibrated_kabsch.sim.dataset_config import check_config_hash, load_dataset_config

HELP = 'files of the 3D viewer (synthetic, TRACKING-ONLY)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--dataset', default=str(paths.MAIN_DATASET), help='dataset (default %(default)s)')
    parser.add_argument('--out', help=f'output folder (default {paths.LEARNING}/<dataset>)')
    parser.add_argument('--motion', default='exam', help='motion of the meshes (default %(default)s)')
    parser.add_argument(
        '--holds',
        type=int,
        nargs='+',
        default=list(viewer_predictions.HOLDS),
        help='K extra holds besides the reference hold (default %(default)s; must include --rank-k)',
    )
    parser.add_argument(
        '--rank-k', type=int, default=viewer_predictions.RANK_HOLDS, help='K of the body ranking (default %(default)s)'
    )


def run(a: argparse.Namespace) -> None:
    folder = resolve_dataset(a.dataset)
    out = Path(a.out) if a.out else paths.LEARNING / folder.name
    config_file = paths.DATASET_CONFIGS / f'{folder.name}.json'
    if check_config_hash(folder) is None:
        raise ValueError(f'{folder}: no config file {config_file}; the mesh needs it')
    config = load_dataset_config(config_file)
    index = viewer_predictions.write_predictions(folder, out / 'predictions', tuple(a.holds), rank_holds=a.rank_k)
    for which in ('median', 'worst'):
        write_body_view(config, folder, index[which]['body_id'], a.motion, out / 'mesh')
    print(index['label'])
    for which in ('median', 'worst'):
        b = index[which]
        print(
            f'{which} body: {b["body_id"]} ({b["family"]}), rank {b["rank"]} of {b["of"]}; median |flexion error| '
            f'holds only {b["holds_only_median_abs_deg"]:.2f}, prior + holds {b["prior_A_median_abs_deg"]:.2f} deg '
            f'at K = {index["rank_holds"]}'
        )
    print(f'Wrote {out}')
