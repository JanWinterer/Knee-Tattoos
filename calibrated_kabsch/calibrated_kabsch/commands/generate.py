"""A synthetic dataset from its config (sim/generate.py): dataset.json, manifest.csv, shards/ and generate.json. Bodies are
stand-ins or SKEL (needs the licensed models); artefact amplitudes are ASSUMED."""

from __future__ import annotations

import argparse
import json

from calibrated_kabsch import paths, pipeline
from calibrated_kabsch.sim.dataset_config import load_dataset_config
from calibrated_kabsch.sim.generate import GENERATE_JSON, generate

HELP = 'dataset shards and manifest from a dataset config (synthetic)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--config', required=True, help='dataset config, e.g. configs/datasets/smoke.json')
    parser.add_argument('--out', help=f'dataset folder (default {paths.DATASETS}/<name>)')
    parser.add_argument('--workers', type=int, help='worker processes (default: cores, at most 8; 2 for SKEL)')
    parser.add_argument('--overwrite', action='store_true', help='replace an existing dataset folder')


def run(a: argparse.Namespace) -> None:
    config = load_dataset_config(a.config)
    folder = generate(
        config,
        a.out or paths.DATASETS / config.name,
        a.workers,
        a.overwrite,
        git_commit=pipeline.git_commit(),
        git_dirty=pipeline.git_dirty(),
    )
    log = json.loads((folder / GENERATE_JSON).read_text())
    print(f'{config.label}')
    print(
        f'Wrote {folder}: {log["n_shards"]} shards of {log["n_bodies"]} bodies, '
        f'{log["shard_bytes"] / 1e6:.1f} MB, {log["wall_s"]:.1f} s with {log["workers"]} workers'
    )
