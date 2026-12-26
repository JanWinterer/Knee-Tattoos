"""The demo: one offline page to look at every value of every test body, and at the results over all of them. Built from
saved files only: the viewer files (python -m calibrated_kabsch viewer-files) and the newest results of the experiment
runner, outputs/experiments/<name>/<hash>/, or the folders given."""

from __future__ import annotations

import argparse
import webbrowser
from dataclasses import dataclass
from pathlib import Path

from calibrated_kabsch import paths
from knee_viz.results import latest
from knee_viz.viewers.explorer import ExplorerInputs, SkinPage, write_explorer, write_skin_models

HELP = 'the demo page: every value of every test body, and all results (synthetic, TRACKING-ONLY)'
PAGE = paths.REPO / 'outputs' / 'viz' / 'explorer.html'
RESULTS = {
    'e0': 'floor, knee-angle bands, and before/after the skin repair',
    'coverage': 'uncertainty bands',
    'stress': 'bad tracking',
    'sta-off': 'control without skin artefacts',
    'shift': 'prior trained on the tattoo placement shown, used on the others',
}  # option -> what it holds


@dataclass(frozen=True)
class SkinModel:
    """The saved results of one skin model: runner folders per option of RESULTS, and the tattoo placements to choose from
    on its page, in this order (name -> dataset). dataset: the placement the page opens with."""

    name: str
    about: str
    dataset: str
    results: dict[str, str]
    placements: dict[str, str]
    story: Path


SKIN_MODELS = {
    'original': SkinModel(
        name='Original',
        about='the skin of the SKEL body model with ASSUMED slides on top, as in all results so far',
        dataset=paths.MAIN_DATASET.name,
        results={
            'e0': 'e0_covered',
            'coverage': 'e0_covered_coverage',
            'stress': 'stress_covered',
            'sta-off': 'e0_covered_sta_off',
            'shift': 'placement_shift',
        },
        placements={
            'Near knee': 'skel_pop32_covered_close',
            'Medium': paths.MAIN_DATASET.name,
            'High': 'skel_pop32_covered_high',
            'Very high': 'skel_pop32_covered_very_high',
            'Spread': 'skel_pop32_covered_spread',
        },
        story=paths.REPO / 'docs' / 'plan' / 'STORY.md',
    ),
    'fitted': SkinModel(
        name='Fitted to measured legs',
        about='the same legs with a skin movement fitted to skin markers measured on a few real legs, ASSUMED for any other leg',
        dataset='skel_pop32_fitted_c00',
        results={
            'e0': 'e0_fitted',
            'coverage': 'e0_fitted',  # the same run: its summary has the coverage too
            'stress': 'stress_fitted',
            'sta-off': 'e0_fitted_sta_off',
            'shift': 'placement_shift_fitted',
        },
        placements={
            'Near knee': 'skel_pop32_fitted_close',
            'Medium': 'skel_pop32_fitted_c00',
            'High': 'skel_pop32_fitted_high',
            'Very high': 'skel_pop32_fitted_very_high',
            'Spread': 'skel_pop32_fitted_spread',
        },
        story=paths.REPO / 'docs' / 'SKIN_MODELS.md',
    ),
}


def model_of(dataset: str) -> SkinModel:
    """The skin model whose page opens with this dataset; the original one for any other dataset."""
    return next((m for m in SKIN_MODELS.values() if m.dataset == dataset), SKIN_MODELS['original'])


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        '--skin-models',
        action='store_true',
        help='the page of every skin model with a switch between them: OUT and OUT_fitted; takes their saved results',
    )
    parser.add_argument('--dataset', default=paths.MAIN_DATASET.name, help='dataset shown (default %(default)s)')
    parser.add_argument('--files', help=f'viewer files (default {paths.VIEWER}/<dataset>)')
    for option, what in RESULTS.items():
        names = ' or '.join(m.results[option] for m in SKIN_MODELS.values())
        text = f'{what}: runner folder, experiment name, or none (default by skin model: {names})'
        parser.add_argument(f'--{option}', help=text)
    parser.add_argument(
        '--placements',
        nargs='*',
        metavar='NAME=DATASET',
        help='tattoo placements to choose from, the dataset shown among them; no value: only that one '
        f'(default for the page of a skin model: {", ".join(SKIN_MODELS["original"].placements)})',
    )
    parser.add_argument('--story', help='written findings, or none (default by skin model)')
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
    """Name -> viewer files. None: the placements of the skin model whose page this is, no choice on any other page."""
    if choices is None:
        named = next((m.placements for m in SKIN_MODELS.values() if files == paths.VIEWER / m.dataset), {})
    else:
        if wrong := [c for c in choices if not all(c.partition('='))]:
            raise ValueError(f'--placements: {wrong[0]!r} is not NAME=DATASET')
        named = dict(c.split('=', 1) for c in choices)
    return {name: paths.VIEWER / folder for name, folder in named.items()}


def page_inputs(a: argparse.Namespace, model: SkinModel, files: Path) -> ExplorerInputs:
    """The saved results of one page: those given, else those of the skin model."""
    placements = placement_files(a.placements, files)
    given = {option: getattr(a, option.replace('-', '_')) or model.results[option] for option in RESULTS}
    story = a.story or model.story
    return ExplorerInputs(
        files=files,
        e0=runner_folder(given['e0']),
        coverage=runner_folder(given['coverage']),
        stress=runner_folder(given['stress']),
        sta_off=runner_folder(given['sta-off']),
        placements=placements,
        shift=runner_folder(given['shift']) if placements else None,
        story=None if story == 'none' else Path(story),
        note=a.note,
    )


def skin_pages(a: argparse.Namespace) -> list[SkinPage]:
    """One page per skin model: --out for the original, <out>_<id> next to it for the others."""
    chosen = [
        f'--{o}' for o in ('files', 'placements', 'story', *RESULTS) if getattr(a, o.replace('-', '_')) is not None
    ]
    if chosen:
        raise ValueError(f'--skin-models takes the saved results of each skin model, not {", ".join(chosen)}')
    out = Path(a.out)
    return [
        SkinPage(
            id=id,
            name=model.name,
            about=model.about,
            inputs=page_inputs(a, model, paths.VIEWER / model.dataset),
            out=out if id == 'original' else out.with_stem(f'{out.stem}_{id}'),
        )
        for id, model in SKIN_MODELS.items()
    ]


def run(a: argparse.Namespace) -> None:
    if a.skin_models:
        written = write_skin_models(skin_pages(a))
    else:
        files = Path(a.files or paths.VIEWER / a.dataset)
        written = [write_explorer(page_inputs(a, model_of(files.name), files), a.out)]
    written = [out.resolve() for out in written]
    for out in written:
        print(f'Wrote {out} ({out.stat().st_size / 1e6:.0f} MB)')
    if a.open:
        webbrowser.open(written[0].as_uri())
    else:
        print(f'Open it: open "{written[0]}"')
