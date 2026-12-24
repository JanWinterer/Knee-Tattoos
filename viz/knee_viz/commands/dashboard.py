"""One offline page from saved results: the learning viewer and the comparison figures. It computes nothing. The runner
folders are the newest <hash>/ under outputs/experiments/<name>, or the folder given."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from calibrated_kabsch import paths
from knee_viz.dashboard import DashboardInputs, latest, write_dashboard

HELP = 'one offline page from saved results (synthetic, TRACKING-ONLY)'
STORY = paths.REPO / 'docs' / 'plan' / 'STORY.md'
PAGE = paths.REPO / 'outputs' / 'viz' / 'dashboard.html'


def add_arguments(parser: argparse.ArgumentParser) -> None:
    runner = 'runner folder or experiment name'
    parser.add_argument('--dataset', default=paths.MAIN_DATASET.name, help='dataset shown (default %(default)s)')
    parser.add_argument('--learning', help=f'learning files (default {paths.LEARNING}/<dataset>)')
    parser.add_argument('--e0', default='e0_strict', help=f'{runner} (default %(default)s)')
    parser.add_argument('--coverage', default='e0_strict_coverage', help=f'{runner}, or none (default %(default)s)')
    parser.add_argument('--sta-off', default='e0_strict_sta_off', help=f'{runner}, or none (default %(default)s)')
    parser.add_argument('--story', default=str(STORY), help='findings, or none (default %(default)s)')
    parser.add_argument('--out', default=str(PAGE), help='page (default %(default)s)')
    parser.add_argument('--note', default='', help='extra line under the labels')
    parser.add_argument('--open', action='store_true', help='open the page in the browser')


def runner_folder(arg: str) -> Path | None:
    """A runner output <hash>/ folder, or the newest one under an experiment folder or name; None for 'none'."""
    if arg == 'none':
        return None
    for folder in (Path(arg), paths.EXPERIMENTS / arg):
        if (folder / 'run.json').exists():
            return folder
        if folder.is_dir():
            return latest(folder)
    raise ValueError(f'no runner output at {arg!r} or {paths.EXPERIMENTS / arg}')


def run(a: argparse.Namespace) -> None:
    inputs = DashboardInputs(
        learning=Path(a.learning or paths.LEARNING / a.dataset),
        e0=runner_folder(a.e0),
        coverage=runner_folder(a.coverage),
        sta_off=runner_folder(a.sta_off),
        story=None if a.story == 'none' else Path(a.story),
        dataset=a.dataset,
        note=a.note,
    )
    out = write_dashboard(inputs, a.out).resolve()
    print(f'Wrote {out}')
    if a.open:
        webbrowser.open(out.as_uri())
    else:
        print(f'Open it: open "{out}"')
