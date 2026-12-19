"""Command line for the figures of saved runs.

    python -m knee_viz report <run folder>     figures of one run, written into its folder
    python -m knee_viz report <trial>/<run>     the same, for a run under output/calibrated_kabsch/runs/
    python -m knee_viz artefacts <config>       one PNG per artefact family (synthetic, ASSUMED amplitudes)
    python -m knee_viz preview [<dataset folder>] --body <test body>   learning slice figures (M8b)
    python -m knee_viz learning --dataset <dataset folder> --out <page.html>   learning viewer (M8c)
    python -m knee_viz consistency [<results folder>]   error against K holds (M8c step 6)
    python -m knee_viz placement <layout folder> --out <folder>   strict placement on the SKEL mesh (M13b)
    python -m knee_viz dashboard [--out <page.html>] [--open]   one offline page from saved results (M14)

Make the run first: python -m calibrated_kabsch run --trial <trial> (numbers only).

artefacts takes a family config or a folder of them (configs/artefacts). It runs
python -m calibrated_kabsch artefacts <config> as its own process, which saves the figure data
(curves.csv, artefacts.json), and draws the saved files; knee_viz itself never simulates.
--curves <folder> draws already saved figure data without computing it again.

preview runs python -m calibrated_kabsch preview --dataset <folder> --body <id> as its own process (fit on the
train bodies, fine-tune on the test body's holds, apply offline), then draws correction.png and
flexion_error.png into output/calibrated_kabsch/preview/<dataset>/<body>/. --saved draws the saved numbers only.
The default dataset is skel_pop32 (SKEL bodies, the main dataset); stand-in datasets are the CI and no-licence
fallback and say so in their label.
learning runs python -m calibrated_kabsch learning --dataset <folder> --out <files> as its own process (held-out
predictions of every body, the meshes of the median and the worst body), then writes one offline page from the
files only. --saved builds the page from the files already in <files> (default
output/calibrated_kabsch/learning/<dataset>).
dashboard reads the learning files and the runner folders e0_strict, e0_strict_coverage and e0_strict_sta_off
(newest <hash>/ under outputs/experiments/<name>, or the folder given) and writes one page; it computes nothing.
consistency draws error_vs_k_<family>.png into the results folder of python -m calibrated_kabsch consistency
(default output/calibrated_kabsch/consistency); it only reads table.csv and consistency.json, as that run takes
about 20 min.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import webbrowser
from pathlib import Path

from calibrated_kabsch import paths
from calibrated_kabsch.data.run_folder import RUN_JSON
from knee_viz.dashboard import DashboardInputs, latest, write_dashboard
from knee_viz.plots.artefacts import write_artefact_figures
from knee_viz.plots.consistency import write_consistency_figures
from knee_viz.plots.placement import write_placement_figures
from knee_viz.plots.preview import write_preview_figures
from knee_viz.report import write_report
from knee_viz.viewers.learning import learning_payload, write_learning_viewer


def resolve_run(arg: str) -> Path:
    """A run folder given as a path, or as <trial>/<run> under paths.RUNS."""
    for folder in (Path(arg), paths.RUNS / arg):
        if (folder / RUN_JSON).exists():
            return folder
    raise SystemExit(f'no run at {arg!r} or {paths.RUNS / arg} (no {RUN_JSON}); see python -m calibrated_kabsch list')


def artefact_figures(a: argparse.Namespace) -> None:
    """The artefacts command: compute the figure data in a separate process unless --curves, then draw."""
    if a.curves and a.config:
        raise SystemExit('give family configs (to compute and draw) or --curves <folder> (to draw), not both')
    folder = Path(a.curves or a.out)
    if not a.curves:
        if not a.config:
            raise SystemExit('give a family config or folder (e.g. configs/artefacts), or --curves <folder>')
        command = [sys.executable, '-m', 'calibrated_kabsch', 'artefacts', *a.config, '--out', str(folder)]
        command += ['--bodies', str(a.bodies), '--seed', str(a.seed)]
        if subprocess.run(command).returncode != 0:
            raise SystemExit('python -m calibrated_kabsch artefacts failed')
    try:
        written = write_artefact_figures(folder)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    for path in written:
        print(f'Wrote {path}')


def preview_figures(a: argparse.Namespace) -> None:
    """The preview command: compute the numbers in a separate process unless --saved, then draw each body."""
    out = Path(a.out or paths.PREVIEW / Path(a.dataset).name)
    if not a.saved:
        command = [sys.executable, '-m', 'calibrated_kabsch', 'preview', '--dataset', a.dataset, '--out', str(out)]
        command += [arg for body in a.body for arg in ('--body', body)]
        if a.holds:
            command += ['--holds', *map(str, a.holds)]
        if subprocess.run(command).returncode != 0:
            raise SystemExit('python -m calibrated_kabsch preview failed')
    for body in a.body:
        try:
            written = write_preview_figures(out / body)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        for path in written:
            print(f'Wrote {path}')


def learning_viewer(a: argparse.Namespace) -> Path:
    """The learning command: compute the files in a separate process unless --saved, then write the page."""
    files = Path(a.files or paths.LEARNING / Path(a.dataset).name)
    if not a.saved:
        command = [sys.executable, '-m', 'calibrated_kabsch', 'learning', '--dataset', a.dataset, '--out', str(files)]
        command += ['--motion', a.motion, '--rank-k', str(a.rank_k)]
        if subprocess.run(command).returncode != 0:
            raise SystemExit('python -m calibrated_kabsch learning failed')
    try:
        payload = learning_payload(files)
        if payload['rank_holds'] != a.rank_k:
            raise ValueError(
                f'{files}: ranked at K = {payload["rank_holds"]}, --rank-k {a.rank_k}; run without --saved'
            )
        out = write_learning_viewer(files, a.out)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    for which in ('median', 'worst'):
        c = payload['bodies'][which]['which']
        print(f'{which} body: {c["body_id"]}, rank {c["rank"]} of {c["of"]} at K = {a.rank_k} ({c["family"]})')
    print(f'Wrote {out.resolve()}')
    print(f'Open it: open "{out.resolve()}"')
    return out


def runner_folder(arg: str) -> Path:
    """A runner output <hash>/ folder, or the newest one under an experiment folder or name."""
    for folder in (Path(arg), paths.EXPERIMENTS / arg):
        if (folder / 'run.json').exists():
            return folder
        if folder.is_dir():
            return latest(folder)
    raise SystemExit(f'no runner output at {arg!r} or {paths.EXPERIMENTS / arg}')


def dashboard(a: argparse.Namespace) -> Path:
    """The dashboard command: one page from saved files only."""
    try:
        inputs = DashboardInputs(
            learning=Path(a.learning or paths.LEARNING / a.dataset),
            e0=runner_folder(a.e0),
            coverage=runner_folder(a.coverage) if a.coverage != 'none' else None,
            sta_off=runner_folder(a.sta_off) if a.sta_off != 'none' else None,
            story=Path(a.story) if a.story != 'none' else None,
            dataset=a.dataset,
            note=a.note,
        )
        out = write_dashboard(inputs, a.out).resolve()
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(f'Wrote {out}')
    if a.open:
        webbrowser.open(out.as_uri())
    else:
        print(f'Open it: open "{out}"')
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog='python -m knee_viz', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('report', help='figures of one run folder')
    r.add_argument('run', help='run folder, or <trial>/<run> under output/calibrated_kabsch/runs')
    f = sub.add_parser('artefacts', help='one PNG per artefact family (synthetic, ASSUMED amplitudes)')
    f.add_argument('config', nargs='*', help='family config(s) or folder(s) of them, e.g. configs/artefacts')
    f.add_argument('--out', default=str(paths.ARTEFACTS), help='folder for the data and PNGs (default %(default)s)')
    f.add_argument('--bodies', type=int, default=3, help='stand-in bodies (default %(default)s)')
    f.add_argument('--seed', type=int, default=0, help='population seed (default %(default)s)')
    f.add_argument('--curves', help='draw the saved figure data in this folder, compute nothing')
    p = sub.add_parser('preview', help='learning slice figures of test bodies (synthetic, TRACKING-ONLY)')
    p.add_argument(
        'dataset', nargs='?', default=str(paths.MAIN_DATASET), help='dataset folder (default %(default)s, SKEL bodies)'
    )
    p.add_argument('--body', action='append', required=True, help='test body id (body:test); repeat for more')
    p.add_argument('--out', help=f'folder of the numbers and PNGs (default {paths.PREVIEW}/<dataset>)')
    p.add_argument('--holds', type=int, nargs='+', help='K holds (default: calibrated_kabsch preview default)')
    p.add_argument('--saved', action='store_true', help='draw the saved numbers in <out>/<body>, compute nothing')
    lv = sub.add_parser('learning', help='learning viewer: truth, Kabsch, holds only, prior + holds (synthetic)')
    lv.add_argument('--dataset', default=str(paths.MAIN_DATASET), help='dataset folder (default %(default)s)')
    lv.add_argument('--out', required=True, help='the HTML page to write')
    lv.add_argument('--files', help=f'folder of the learning files (default {paths.LEARNING}/<dataset>)')
    lv.add_argument('--motion', default='exam', help='motion shown (default %(default)s)')
    lv.add_argument('--rank-k', type=int, default=2, help='K of the body ranking, printed on the page (default 2)')
    lv.add_argument('--saved', action='store_true', help='build the page from the saved files, compute nothing')
    c = sub.add_parser('consistency', help='error against K holds from saved M8c results (synthetic, TRACKING-ONLY)')
    c.add_argument('folder', nargs='?', default=str(paths.CONSISTENCY), help='results folder (default %(default)s)')
    pl = sub.add_parser('placement', help='strict placement on the SKEL mesh from saved layout files (synthetic)')
    pl.add_argument('folder', help='folder of layout files <body_id>.npz (a dataset\'s layout/ folder)')
    pl.add_argument('--out', required=True, help='folder for placement_femur.png and placement_tibia.png')
    d = sub.add_parser('dashboard', help='one offline page from saved results (synthetic, TRACKING-ONLY)')
    d.add_argument('--dataset', default=paths.MAIN_DATASET.name, help='dataset shown (default %(default)s)')
    d.add_argument('--learning', help=f'learning files (default {paths.LEARNING}/<dataset>)')
    d.add_argument('--e0', default='e0_strict', help='runner folder or experiment name (default %(default)s)')
    d.add_argument(
        '--coverage', default='e0_strict_coverage', help='runner folder or name, or none (default %(default)s)'
    )
    d.add_argument(
        '--sta-off', default='e0_strict_sta_off', help='runner folder or name, or none (default %(default)s)'
    )
    d.add_argument(
        '--story',
        default=str(paths.REPO / 'docs' / 'plan' / 'STORY.md'),
        help='findings, or none (default %(default)s)',
    )
    d.add_argument(
        '--out', default=str(paths.REPO / 'outputs' / 'viz' / 'dashboard.html'), help='page (default %(default)s)'
    )
    d.add_argument('--note', default='', help='extra line under the labels')
    d.add_argument('--open', action='store_true', help='open the page in the browser')
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')  # library warnings
    if a.cmd == 'artefacts':
        artefact_figures(a)
        return
    if a.cmd == 'preview':
        preview_figures(a)
        return
    if a.cmd == 'learning':
        learning_viewer(a)
        return
    if a.cmd == 'dashboard':
        dashboard(a)
        return
    if a.cmd == 'placement':
        try:
            written = write_placement_figures(a.folder, a.out)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        for path in written:
            print(f'Wrote {path}')
        return
    if a.cmd == 'consistency':
        try:
            written = write_consistency_figures(a.folder)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        for path in written:
            print(f'Wrote {path}')
        return
    folder = resolve_run(a.run)
    try:
        written = write_report(folder)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if not written:
        print(f'{folder}: no ground truth, so no figures')
    for path in written:
        print(f'Wrote {path}')
