"""The demo: one offline page to look at every value of every test body, and at the results over all of them. Built from
saved files only: the viewer files (python -m calibrated_kabsch viewer-files) and the newest results of the experiment
runner, outputs/experiments/<name>/<hash>/, or the folders given."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from calibrated_kabsch import paths
from knee_viz.results import latest
from knee_viz.viewers.explorer import ExplorerInputs, write_explorer

HELP = 'the demo page: every value of every test body, and all results (synthetic, TRACKING-ONLY)'
STORY = paths.REPO / 'docs' / 'plan' / 'STORY.md'
PAGE = paths.REPO / 'outputs' / 'viz' / 'explorer.html'
RESULTS = {
    'e0': ('e0_covered', 'floor, knee-angle bands, and before/after the skin repair'),
    'coverage': ('e0_covered_coverage', 'uncertainty bands'),
    'stress': ('stress_covered', 'bad tracking'),
    'sta-off': ('e0_covered_sta_off', 'control without skin artefacts'),
    'shift': ('placement_shift', 'prior trained on the tattoo placement shown, used on the others'),
}
# tattoo placements to choose from on the page of the main dataset, in this order: name -> dataset
PLACEMENTS = {
    'Near knee': 'skel_pop32_covered_close',
    'Medium': paths.MAIN_DATASET.name,
    'High': 'skel_pop32_covered_high',
    'Very high': 'skel_pop32_covered_very_high',
    'Spread': 'skel_pop32_covered_spread',
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--dataset', default=paths.MAIN_DATASET.name, help='dataset shown (default %(default)s)')
    parser.add_argument('--files', help=f'viewer files (default {paths.VIEWER}/<dataset>)')
    for option, (default, what) in RESULTS.items():
        text = f'{what}: runner folder, experiment name, or none (default %(default)s)'
        parser.add_argument(f'--{option}', default=default, help=text)
    parser.add_argument(
        '--placements',
        nargs='*',
        metavar='NAME=DATASET',
        help='tattoo placements to choose from, the dataset shown among them; no value: only that one '
        f'(default for {paths.MAIN_DATASET.name}: {", ".join(PLACEMENTS)})',
    )
    parser.add_argument('--story', default=str(STORY), help='written findings, or none (default %(default)s)')
    parser.add_argument('--note', default='', help='first sentence under the title')
    parser.add_argument('--out', default=str(PAGE), help='page (default %(default)s)')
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


def placement_files(choices: list[str] | None, files: Path) -> dict[str, Path]:
    """Name -> viewer files. None: PLACEMENTS on the page of the main dataset, no choice on any other page."""
    if choices is None:
        named = PLACEMENTS if files == paths.VIEWER / paths.MAIN_DATASET.name else {}
    else:
        if wrong := [c for c in choices if not all(c.partition('='))]:
            raise ValueError(f'--placements: {wrong[0]!r} is not NAME=DATASET')
        named = dict(c.split('=', 1) for c in choices)
    return {name: paths.VIEWER / folder for name, folder in named.items()}


def run(a: argparse.Namespace) -> None:
    files = Path(a.files or paths.VIEWER / a.dataset)
    placements = placement_files(a.placements, files)
    inputs = ExplorerInputs(
        files=files,
        e0=runner_folder(a.e0),
        coverage=runner_folder(a.coverage),
        stress=runner_folder(a.stress),
        sta_off=runner_folder(a.sta_off),
        placements=placements,
        shift=runner_folder(a.shift) if placements else None,
        story=None if a.story == 'none' else Path(a.story),
        note=a.note,
    )
    out = write_explorer(inputs, a.out).resolve()
    print(f'Wrote {out} ({out.stat().st_size / 1e6:.0f} MB)')
    if a.open:
        webbrowser.open(out.as_uri())
    else:
        print(f'Open it: open "{out}"')
