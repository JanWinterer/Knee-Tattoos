"""An experiment from its config in configs/experiments/ (experiments/runner.py). run writes
outputs/experiments/<name>/<config_hash>/; dry-run checks the config and lists the datasets and folds without fitting
(exit 1 on a problem). Synthetic, TRACKING-ONLY."""

from __future__ import annotations

import argparse
import time

from calibrated_kabsch import pipeline
from calibrated_kabsch.experiments import config, runner
from calibrated_kabsch.paths import EXPERIMENTS

HELP = 'run or check an experiment config (synthetic, TRACKING-ONLY)'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('action', choices=['run', 'dry-run'])
    parser.add_argument('config', help='configs/experiments/<name>.json')
    parser.add_argument('--out', default=str(EXPERIMENTS), help='output root (default %(default)s)')
    parser.add_argument('--workers', type=int, help='worker processes of a stress test (default: cores, at most 6)')


def run(a: argparse.Namespace) -> None:
    experiment = config.load(a.config)
    if a.action == 'dry-run':
        check = runner.dry_run(experiment)
        print('\n'.join(check['lines']))
        if not check['ok']:
            print(f'dry run: {len(check["problems"])} problem(s)')
            raise SystemExit(1)
        print('dry run ok')
        return
    start = time.time()
    git = {'git_commit': pipeline.git_commit(), 'git_dirty': pipeline.git_dirty()}
    out = runner.run(experiment, a.out, command=a.command_line, git=git, workers=a.workers)
    print(f'Wrote {out} ({time.time() - start:.1f} s)')
