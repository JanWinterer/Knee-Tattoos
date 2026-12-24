"""The saved trials and their runs."""

from __future__ import annotations

import argparse

from calibrated_kabsch import paths

HELP = 'list trials and their runs'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    pass


def run(a: argparse.Namespace) -> None:
    for t in sorted(paths.TRIALS.glob('*/trial.json')):
        runs = sorted(p.name for p in (paths.RUNS / t.parent.name).glob('*') if (p / 'run.json').exists())
        print(f'{t.parent.name:32s} runs: {", ".join(runs) or "-"}')
