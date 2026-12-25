"""The files of the explorer page: predictions of every body on every motion, each held out in its fold
(experiments/viewer_predictions.py), and the skin and bone meshes (sim/body_view.py; SKEL bodies need the licensed
models). python -m knee_viz explorer builds the page. Synthetic, TRACKING-ONLY."""

from __future__ import annotations

import argparse
from pathlib import Path

from calibrated_kabsch import paths
from calibrated_kabsch.data.dataset import HIP_MOTION, read_manifest, resolve_dataset
from calibrated_kabsch.experiments import viewer_predictions
from calibrated_kabsch.sim.body_view import write_views
from calibrated_kabsch.sim.dataset_config import check_config_hash, load_dataset_config

HELP = 'files of the explorer page (synthetic, TRACKING-ONLY)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--dataset', default=str(paths.MAIN_DATASET), help='dataset (default %(default)s)')
    parser.add_argument('--out', help=f'output folder (default {paths.VIEWER}/<dataset>)')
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
    parser.add_argument('--workers', type=int, help='bodies meshed at a time (default: cores, at most 8; 2 for SKEL)')
    parser.add_argument(
        '--hip', help='dataset of the same bodies with the hip moved on its own: also the methods that know it'
    )
    parser.add_argument('--only', choices=['predictions', 'mesh', 'hip-mesh'], help='write only these files')


def run(a: argparse.Namespace) -> None:
    folder = resolve_dataset(a.dataset)
    out = Path(a.out) if a.out else paths.VIEWER / folder.name
    if check_config_hash(folder) is None:
        raise ValueError(f'{folder}: no config file for {folder.name} in {paths.DATASET_CONFIGS}; the meshes need it')
    config = load_dataset_config(paths.DATASET_CONFIGS / f'{folder.name}.json')
    hip = resolve_dataset(a.hip) if a.hip else None
    if a.only in (None, 'predictions'):
        index = viewer_predictions.write_predictions(
            folder, out / 'predictions', tuple(a.holds), rank_holds=a.rank_k, hip_folder=hip
        )
        print(index['label'])
        for which in ('median', 'worst'):
            b = index[which]
            print(
                f'{which} body: {b["body_id"]} ({b["family"]}), rank {b["rank"]} of {b["of"]}; median |flexion error| '
                f'holds only {b["holds_only_median_abs_deg"]:.2f}, prior + holds {b["prior_A_median_abs_deg"]:.2f} deg '
                f'at K = {index["rank_holds"]}'
            )
    bodies = sorted(read_manifest(folder).shards['body_id'].unique())
    if a.only in (None, 'mesh'):
        write_views(config, folder, bodies, out / 'mesh', workers=a.workers)
        print(f'meshes of {len(bodies)} bodies')
    if hip and a.only in (None, 'hip-mesh'):
        config = load_dataset_config(paths.DATASET_CONFIGS / f'{hip.name}.json')
        write_views(config, hip, bodies, out / 'mesh', motions=[HIP_MOTION], workers=a.workers)
        print(f'meshes of {len(bodies)} bodies in the motion {HIP_MOTION}')
    print(f'Wrote {out}')
