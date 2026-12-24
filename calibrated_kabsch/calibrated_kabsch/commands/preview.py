"""The preview study on test bodies of a dataset (experiments/studies/preview.py). python -m knee_viz preview draws it.
Synthetic, TRACKING-ONLY."""

from __future__ import annotations

import argparse
import json

from calibrated_kabsch import paths, pipeline
from calibrated_kabsch.data.dataset import resolve_dataset
from calibrated_kabsch.experiments.studies.preview import HOLDS, run_preview

HELP = 'study: the correction on single test bodies (synthetic, TRACKING-ONLY)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--dataset', default=str(paths.MAIN_DATASET), help='dataset (default %(default)s)')
    parser.add_argument('--body', action='append', required=True, help='test body id (body:test); repeat for more')
    parser.add_argument('--out', help=f'output folder (default {paths.PREVIEW}/<dataset>)')
    parser.add_argument(
        '--holds',
        type=int,
        nargs='+',
        default=list(HOLDS),
        help='K extra holds besides the reference hold (default %(default)s)',
    )


def run(a: argparse.Namespace) -> None:
    folder = resolve_dataset(a.dataset)
    written = run_preview(
        folder,
        a.body,
        a.out or paths.PREVIEW / folder.name,
        tuple(a.holds),
        git_commit=pipeline.git_commit(),
        git_dirty=pipeline.git_dirty(),
    )
    for body_folder in written:
        meta = json.loads((body_folder / paths.PREVIEW_JSON).read_text())
        print(meta['label'])
        if meta['holds_k'] != sorted(set(meta['holds_k_asked'])):
            print(
                f'{meta["body_id"]}: {len(meta["holds"]) - 1} extra holds, so K = {meta["holds_k"]} '
                f'(asked {meta["holds_k_asked"]})'
            )
        print(f'Wrote {body_folder}')
