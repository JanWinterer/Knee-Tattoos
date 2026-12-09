"""Command line for saved trials.

    python -m calibrated_kabsch list
    python -m calibrated_kabsch run --trial <name or folder> [--fitter kabsch] [--clean-points seen|all] [--name <run>]

Robust per-segment fit (core/robust/, docs/ROBUST_FIT.md), every part off unless asked for:

    --pregate / --no-pregate [--pregate-factor F]                distance pre-gate
    --residual-gate / --no-residual-gate [--residual-gate-factor F]  residual gate
    --weights none|huber|tukey                                    soft weights
    --robust-preset <name>    start from a named preset (core/robust/presets.py)
    --robust-config <json>    start from a settings file (RobustConfig.to_json)

The part flags override the preset or the file. Results go to output/calibrated_kabsch/runs/<trial>/<run>/.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

from calibrated_kabsch import paths, pipeline
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.core.robust import RobustConfig
from calibrated_kabsch.core.robust.presets import PRESETS as ROBUST_PRESETS
from calibrated_kabsch.core.robust.presets import get_preset
from calibrated_kabsch.core.segment_fit import FITTERS
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.report.write import write_report


def robust_run_label(robust: RobustConfig) -> str | None:
    """Short name of the robust settings for run folders: None when every part is off, 'robust-<preset>'
    when the settings equal a preset, otherwise 'robust-<parts>-<hash>', where the hash of all settings
    keeps runs with different factors apart."""
    if robust.is_plain_kabsch:
        return None
    for name, preset in ROBUST_PRESETS.items():
        if robust == preset:
            return f'robust-{name}'
    settings_hash = hashlib.sha1(json.dumps(robust.to_dict(), sort_keys=True).encode()).hexdigest()[:6]
    return f'robust-{"+".join(robust.parts_on)}-{settings_hash}'


def robust_config_from_arguments(preset: str | None = None, config_path: str | Path | None = None,
                                 pregate: bool | None = None, pregate_factor: float | None = None,
                                 residual_gate: bool | None = None, residual_gate_factor: float | None = None,
                                 weights: str | None = None) -> RobustConfig:
    """Robust settings from the command line.

    Start from the preset or the JSON file (not both; neither gives every part off), then apply each part
    flag that was given (None means not given). So an explicit part flag always wins over the preset.

    Raises:
        ValueError if both a preset and a file are given, or a setting is not allowed.
    """
    if preset is not None and config_path is not None:
        raise ValueError('Give either --robust-preset or --robust-config, not both.')
    robust = RobustConfig()
    if preset is not None:
        robust = get_preset(preset)
    if config_path is not None:
        robust = RobustConfig.from_json(config_path)
    overrides = {'use_distance_pregate': pregate, 'pregate_factor': pregate_factor,
                 'use_residual_gate': residual_gate, 'residual_gate_factor': residual_gate_factor,
                 'weight_function': weights}
    given = {name: value for name, value in overrides.items() if value is not None}
    return dataclasses.replace(robust, **given)  # replace() runs the validation again


def describe_robust(robust: RobustConfig) -> str:
    """One line for the console: off, or the parts that are on and every setting."""
    if robust.is_plain_kabsch:
        return 'Robust fit: off (plain Kabsch)'
    return f'Robust fit: {", ".join(robust.parts_on)} | {robust.to_dict()}'


def default_run_name(config: pipeline.RunConfig) -> str:
    """'oracle' for the default settings; the fitter, the robust settings and clean_points are appended
    when they differ."""
    parts = [config.calibration]
    if config.estimator.fitter != 'kabsch':
        parts.append(config.estimator.fitter)
    robust_label = robust_run_label(config.estimator.robust)
    if robust_label is not None:
        parts.append(robust_label)
    if config.clean_points != 'seen':
        parts.append(f'clean-{config.clean_points}')
    return '_'.join(parts)


def run_trial(trial: Trial, trial_folder: str | Path | None, config: pipeline.RunConfig = pipeline.RunConfig(),
              run_name: str | None = None, report: bool = True, notes=None, quiet: bool = False):
    """Run, write the numbers and the standard report. Returns (RunResult, run folder)."""
    out = paths.run_dir(trial.name, run_name or default_run_name(config))
    if not quiet:
        print(describe_robust(config.estimator.robust))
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
    robust = r.add_argument_group('robust per-segment fit (every part off unless given; docs/ROBUST_FIT.md)')
    robust.add_argument('--pregate', action=argparse.BooleanOptionalAction, default=None,
                        help='distance pre-gate on (or --no-pregate: off, over a preset)')
    robust.add_argument('--pregate-factor', type=float, help='pre-gate threshold in robust scale units')
    robust.add_argument('--residual-gate', action=argparse.BooleanOptionalAction, default=None,
                        help='residual gate on (or --no-residual-gate: off, over a preset)')
    robust.add_argument('--residual-gate-factor', type=float, help='residual gate threshold in robust scale units')
    robust.add_argument('--weights', choices=('none', 'huber', 'tukey'), help='soft weights')
    robust.add_argument('--robust-preset', choices=list(ROBUST_PRESETS), help='start from a named preset')
    robust.add_argument('--robust-config', help='start from a JSON settings file (RobustConfig.to_json)')
    sub.add_parser('list', help='list trials and their runs')
    a = ap.parse_args(argv)

    if a.cmd == 'list':
        for t in sorted(paths.TRIALS.glob('*/trial.json')):
            runs = sorted(p.name for p in (paths.RUNS / t.parent.name).glob('*') if (p / 'run.json').exists())
            print(f'{t.parent.name:32s} runs: {", ".join(runs) or "-"}')
        return
    folder = resolve_trial(a.trial)
    try:
        robust = robust_config_from_arguments(a.robust_preset, a.robust_config, a.pregate, a.pregate_factor,
                                              a.residual_gate, a.residual_gate_factor, a.weights)
    except ValueError as error:
        raise SystemExit(f'robust fit settings: {error}')
    config = pipeline.RunConfig(calibration=a.calibration, estimator=EstimatorConfig(fitter=a.fitter, robust=robust),
                                clean_points=a.clean_points)
    run_trial(trial_io.load(folder), folder, config, a.name, report=not a.no_report)
