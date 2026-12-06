"""Command line for saved trials.

    python -m calibrated_kabsch list
    python -m calibrated_kabsch run --trial <name or folder> [--fitter kabsch] [--clean-points seen|all] [--name <run>]

Results go to output/calibrated_kabsch/runs/<trial>/<run>/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from calibrated_kabsch import paths, pipeline
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.core.segment_fit import FITTERS
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.report.write import write_report


def default_run_name(config: pipeline.RunConfig) -> str:
    """'oracle' for the default settings; the fitter and clean_points are appended when they differ."""
    parts = [config.calibration]
    if config.estimator.fitter != 'kabsch':
        parts.append(config.estimator.fitter)
    if config.clean_points != 'seen':
        parts.append(f'clean-{config.clean_points}')
    return '_'.join(parts)


def run_trial(trial: Trial, trial_folder: str | Path | None, config: pipeline.RunConfig = pipeline.RunConfig(),
              run_name: str | None = None, report: bool = True, notes=None, quiet: bool = False):
    """Run, write the numbers and the standard report. Returns (RunResult, run folder)."""
    out = paths.run_dir(trial.name, run_name or default_run_name(config))
    result = pipeline.run(trial, config)
    pipeline.write(result, out, trial_folder)
    if report:
        write_report(result, out, trial_folder, notes=notes)
    if not quiet:
        print(result.label)
        print(f'Status: {result.estimates["status"].value_counts().to_dict()}')
        if result.errors:
            cols = [c for c in result.summary.columns if c[1] in ('median', 'p95', 'max')]
            print('|error| by cause:' if len(result.errors) > 1 else '|error| (estimate - truth):')
            print(result.summary[cols].round(2).to_string())
        print(f'Wrote {out}')
    return result, out


def resolve_trial(arg: str) -> Path:
    p = Path(arg)
    if (p / 'trial.json').exists():
        return p
    if (paths.TRIALS / arg / 'trial.json').exists():
        return paths.TRIALS / arg
    raise SystemExit(f'no trial at {arg!r} or {paths.TRIALS / arg}; see python -m calibrated_kabsch list')


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog='python -m calibrated_kabsch', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='run calibrated_kabsch on a saved trial')
    r.add_argument('--trial', required=True, help='trial name (in output/calibrated_kabsch/trials) or folder')
    r.add_argument('--calibration', default='oracle', choices=sorted(pipeline.CALIBRATIONS))
    r.add_argument('--fitter', default='kabsch', choices=sorted(FITTERS))
    r.add_argument('--clean-points', default='seen', choices=('seen', 'all'))
    r.add_argument('--name', help='run name (default from the settings, e.g. oracle)')
    r.add_argument('--no-report', action='store_true', help='numbers only, no figures')
    sub.add_parser('list', help='list trials and their runs')
    a = ap.parse_args(argv)

    if a.cmd == 'list':
        for t in sorted(paths.TRIALS.glob('*/trial.json')):
            runs = sorted(p.name for p in (paths.RUNS / t.parent.name).glob('*') if (p / 'run.json').exists())
            print(f'{t.parent.name:32s} runs: {", ".join(runs) or "-"}')
        return
    folder = resolve_trial(a.trial)
    config = pipeline.RunConfig(calibration=a.calibration, estimator=EstimatorConfig(fitter=a.fitter),
                                clean_points=a.clean_points)
    run_trial(trial_io.load(folder), folder, config, a.name, report=not a.no_report)
