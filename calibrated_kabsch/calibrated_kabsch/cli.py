"""Command line for saved trials.

    python -m calibrated_kabsch list
    python -m calibrated_kabsch artefacts <family config or folder> [--out DIR] [--bodies 3] [--seed 0]
    python -m calibrated_kabsch generate --config configs/datasets/<name>.json [--out DIR] [--workers N] [--overwrite]
    python -m calibrated_kabsch preview [--dataset <dataset folder>] --body <test body> [--body ...] [--holds 0 1 3 5]
    python -m calibrated_kabsch consistency [--dataset <dataset folder> ...] [--out DIR] [--holds 0 1 2 3 5]
    python -m calibrated_kabsch learning --dataset <folder> [--out DIR] [--motion exam] [--holds 0 1 2 3] [--rank-k 2]
    python -m calibrated_kabsch estimate --trial <shard or trial> --model <dir> --holds <holds shard> --out <dir> [--k 2]
    python -m calibrated_kabsch run --trial <name or folder> [--fitter kabsch] [--clean-points seen|all] [--name <run>]

Robust per-segment fit (core/robust/, docs/ROBUST_FIT.md), every part off unless asked for:

    --pregate / --no-pregate [--pregate-factor F]                distance pre-gate
    --residual-gate / --no-residual-gate [--residual-gate-factor F]  residual gate
    --weights none|huber|tukey                                    soft weights
    --robust-preset <name>    start from a named preset (core/robust/presets.py)
    --robust-config <json>    start from a settings file (RobustConfig.to_json)

The part flags override the preset or the file.

Multi-pose calibration (core/calibration/multi_pose/, docs/MULTI_POSE_CALIBRATION.md), with
--calibration multi_pose_oracle:

    --multi-pose-mode reference|avg|nearest|weighted|interp|auto
    --pose-distance flexion|rotation_geodesic|point_displacement|weighted_dof   (nearest, weighted)
    --kernel gaussian|inverse_distance [--kernel-bandwidth B] [--inverse-distance-power P]   (weighted)
    --selector fixed|lowest_loo_error|design_rule [--selector-metric translation_mm|rotation_deg]   (auto)
    --multi-pose-config <json>   start from a settings file (MultiPoseConfig.to_json); the flags above win
    --calib-poses "a-b;c-d;..."  frames of each calibration pose (default: the calibration trial's calib_poses)
    --calibration-trial <trial>  calibrate on another trial (same tattoos and coordinates), evaluate on --trial

Results go to output/calibrated_kabsch/runs/<trial>/<run>/ (numbers only). Figures:
python -m knee_viz report <trial>/<run> (viz/knee_viz).

artefacts writes the figure data of the artefact families (sim/artefacts/curves.py: curves.csv and
artefacts.json, default output/calibrated_kabsch/artefacts/); python -m knee_viz artefacts draws them.

generate writes a dataset folder (sim/generate.py: dataset.json, manifest.csv, shards/, generate.json), default
output/calibrated_kabsch/datasets/<name>/. Synthetic: stand-in or SKEL bodies, ASSUMED artefact amplitudes.

preview is the learning slice (M8b, experiments/studies/preview.py): the correction fitted on the dataset's train bodies,
fine-tuned on K holds of each test body and applied offline to its motions (the estimator is unchanged). It
writes the numbers to output/calibrated_kabsch/preview/<dataset>/<body>/; python -m knee_viz preview draws them.
The default dataset is skel_pop32 (SKEL bodies, the main dataset); stand-in datasets are the CI and no-licence
fallback.

consistency is the M8c results table (experiments/studies/consistency/): prior (all families, row A; same family, row B),
prior + K holds and holds only on the linear_rigid test bodies of the consistency variants of skel_pop32 and
standin_pop64 (default: all six), with the clear-margin verdicts. It writes output/calibrated_kabsch/consistency/;
python -m knee_viz consistency draws error against K.

estimate runs the estimator with the learned correction (M11, correction_run.py): the saved model (python -m
calibrated_kabsch.learning fit), the holds shard's oracle calibration and K extra holds. It writes estimates.csv,
bones.npz, calibration.json, estimate.json (and errors.csv with truth) and prints a one-line summary. Synthetic
holds from ground truth: CALIB_ORACLE, TRACKING-ONLY.

learning writes the files of the learning viewer (M8c step 7): experiments/viewer_predictions.py (every body held out in its
fold, plain Kabsch, holds only and row A prior plus holds for K = 0 to 3; the ranking by row A's improvement over
holds only at K = 2) and, for the median and the worst body, the skin and bone meshes of one motion
(sim/body_view.py; SKEL bodies need the licensed models). Default output/calibrated_kabsch/learning/<dataset>/;
python -m knee_viz learning builds the page.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

from calibrated_kabsch import correction_run, paths, pipeline
from calibrated_kabsch.core.calibration.multi_pose import AUTO, DISTANCES, KERNELS, MODES, SELECTORS, MultiPoseConfig
from calibrated_kabsch.core.calibration.multi_pose.selectors.lowest_loo_error import METRICS as SELECTOR_METRICS
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.core.robust import RobustConfig
from calibrated_kabsch.core.robust.presets import PRESETS as ROBUST_PRESETS
from calibrated_kabsch.core.robust.presets import get_preset
from calibrated_kabsch.core.segment_fit import FITTERS
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.experiments import viewer_predictions
from calibrated_kabsch.experiments.studies.consistency import DEFAULT_DATASETS, run_consistency
from calibrated_kabsch.experiments.studies.preview import HOLDS as PREVIEW_HOLDS
from calibrated_kabsch.experiments.studies.preview import run_preview
from calibrated_kabsch.learning.folds import HOLDS
from calibrated_kabsch.sim.artefacts.curves import write_curves
from calibrated_kabsch.sim.body_view import write_body_view
from calibrated_kabsch.sim.dataset_config import load_dataset_config
from calibrated_kabsch.sim.generate import GENERATE_JSON, generate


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


def robust_config_from_arguments(
    preset: str | None = None,
    config_path: str | Path | None = None,
    pregate: bool | None = None,
    pregate_factor: float | None = None,
    residual_gate: bool | None = None,
    residual_gate_factor: float | None = None,
    weights: str | None = None,
) -> RobustConfig:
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
    overrides = {
        'use_distance_pregate': pregate,
        'pregate_factor': pregate_factor,
        'use_residual_gate': residual_gate,
        'residual_gate_factor': residual_gate_factor,
        'weight_function': weights,
    }
    given = {name: value for name, value in overrides.items() if value is not None}
    return dataclasses.replace(robust, **given)  # replace() runs the validation again


def describe_robust(robust: RobustConfig) -> str:
    """One line for the console: off, or the parts that are on and every setting."""
    if robust.is_plain_kabsch:
        return 'Robust fit: off (plain Kabsch)'
    return f'Robust fit: {", ".join(robust.parts_on)} | {robust.to_dict()}'


# command-line flag (argparse name) -> MultiPoseConfig field
MULTI_POSE_FLAGS = {
    'multi_pose_mode': 'mode',
    'pose_distance': 'distance',
    'kernel': 'kernel',
    'kernel_bandwidth': 'kernel_bandwidth',
    'inverse_distance_power': 'inverse_distance_power',
    'selector': 'selector',
    'selector_metric': 'selector_metric',
}


def multi_pose_config_from_arguments(config_path: str | Path | None = None, **flags) -> MultiPoseConfig:
    """Multi-pose settings from the command line: start from the JSON file (or the defaults), then apply
    each flag that was given (None means not given; flag names as in MULTI_POSE_FLAGS).

    Raises:
        ValueError for an unknown flag name or a setting that is not allowed.
    """
    unknown = sorted(set(flags) - set(MULTI_POSE_FLAGS))
    if unknown:
        raise ValueError(f'unknown multi-pose flags {unknown}; allowed: {sorted(MULTI_POSE_FLAGS)}')
    config = MultiPoseConfig.from_json(config_path) if config_path is not None else MultiPoseConfig()
    given = {MULTI_POSE_FLAGS[name]: value for name, value in flags.items() if value is not None}
    return dataclasses.replace(config, **given)  # replace() runs the validation again


def multi_pose_run_label(multi_pose: MultiPoseConfig) -> str:
    """Short name of the multi-pose settings for run folders: the mode label made safe for a folder name,
    plus a hash of every setting, so runs that differ only in a setting the label leaves out stay apart."""
    safe = ''.join(c if c.isalnum() or c == '.' else '-' for c in multi_pose.label())
    words = '-'.join(word for word in safe.split('-') if word)
    settings_hash = hashlib.sha1(json.dumps(multi_pose.to_dict(), sort_keys=True).encode()).hexdigest()[:6]
    return f'{words}-{settings_hash}'


def parse_frame_groups(text: str) -> list[list[int]]:
    """'0-20;100-120;200' -> [[0..20], [100..120], [200]]: the frames of each calibration pose, ends included.

    Raises:
        ValueError for an empty group, a reversed range or text that is not a frame number.
    """
    groups = []
    for part in text.split(';'):
        part = part.strip()
        if not part:
            raise ValueError(f'empty frame group in {text!r}')
        try:
            ends = [int(value) for value in part.split('-')]
        except ValueError:
            raise ValueError(f'frame group {part!r} is not "first-last" or a single frame number') from None
        if len(ends) == 1:
            ends = ends * 2
        if len(ends) != 2 or ends[1] < ends[0]:
            raise ValueError(f'frame group {part!r} must be "first-last" with first <= last')
        groups.append(list(range(ends[0], ends[1] + 1)))
    return groups


def default_run_name(config: pipeline.RunConfig, calibration_trial: Trial | None = None) -> str:
    """'oracle' for the default settings; the multi-pose settings, the fitter, the robust settings,
    clean_points and the calibration trial are appended when they apply."""
    parts = [config.calibration]
    if config.calibration == 'multi_pose_oracle':
        parts.append(multi_pose_run_label(config.multi_pose))
    if config.estimator.fitter != 'kabsch':
        parts.append(config.estimator.fitter)
    robust_label = robust_run_label(config.estimator.robust)
    if robust_label is not None:
        parts.append(robust_label)
    if config.clean_points != 'seen':
        parts.append(f'clean-{config.clean_points}')
    if calibration_trial is not None:
        parts.append(f'calibrated-on-{calibration_trial.name}')
    return '_'.join(parts)


def run_trial(
    trial: Trial,
    trial_folder: str | Path | None,
    config: pipeline.RunConfig = pipeline.RunConfig(),
    run_name: str | None = None,
    quiet: bool = False,
    calibration_trial: Trial | None = None,
):
    """Run and write the run folder (numbers only). Returns (RunResult, run folder).

    The figures come from python -m knee_viz report <run folder>.

    calibration_trial: calibrate on this trial instead of trial (see pipeline.run)."""
    out = paths.run_dir(trial.name, run_name or default_run_name(config, calibration_trial))
    if not quiet:
        print(describe_robust(config.estimator.robust))
        if config.calibration == 'multi_pose_oracle':
            print(f'Multi-pose calibration: {config.multi_pose.label()}')
    result = pipeline.run(trial, config, calibration_trial)
    pipeline.write(result, out, trial_folder)
    if not quiet:
        print(result.label)
        print(f'Status: {result.estimates["status"].value_counts().to_dict()}')
        if result.errors:
            cols = [c for c in result.summary.columns if c[1] in ('median', 'p95', 'max')]
            print('|error| by cause:' if len(result.errors) > 1 else '|error| (estimate - truth):')
            print(result.summary[cols].round(2).to_string())
        print(f'Wrote {out}')
        print(f'Figures: python -m knee_viz report {out}')
    return result, out


def resolve_trial(arg: str) -> Path:
    p = Path(arg)
    if (p / 'trial.json').exists():
        return p
    if (paths.TRIALS / arg / 'trial.json').exists():
        return paths.TRIALS / arg
    raise SystemExit(f'no trial at {arg!r} or {paths.TRIALS / arg}; see python -m calibrated_kabsch list')


def generate_dataset(config_path: str, out: str | None, workers: int | None, overwrite: bool) -> Path:
    """The generate command: write the dataset folder and print what it holds."""
    try:
        config = load_dataset_config(config_path)
        folder = generate(
            config,
            out or paths.DATASETS / config.name,
            workers,
            overwrite,
            git_commit=pipeline.git_commit(),
            git_dirty=pipeline.git_dirty(),
        )
    except (ValueError, FileExistsError) as error:
        raise SystemExit(f'generate: {error}') from error
    log = json.loads((folder / GENERATE_JSON).read_text())
    print(f'{config.label}')
    print(
        f'Wrote {folder}: {log["n_shards"]} shards of {log["n_bodies"]} bodies, '
        f'{log["shard_bytes"] / 1e6:.1f} MB, {log["wall_s"]:.1f} s with {log["workers"]} workers'
    )
    return folder


def preview_bodies(dataset_folder: str, bodies: list[str], out: str | None, holds: list[int]) -> list[Path]:
    """The preview command: write the learning slice numbers of each test body and print where."""
    folder = Path(dataset_folder)
    try:
        written = run_preview(
            folder,
            bodies,
            out or paths.PREVIEW / folder.name,
            tuple(holds),
            git_commit=pipeline.git_commit(),
            git_dirty=pipeline.git_dirty(),
        )
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f'preview: {error}') from error
    for body_folder in written:
        meta = json.loads((body_folder / paths.PREVIEW_JSON).read_text())
        print(meta['label'])
        if meta['holds_k'] != sorted(set(meta['holds_k_asked'])):
            print(
                f'{meta["body_id"]}: {len(meta["holds"]) - 1} extra holds, so K = {meta["holds_k"]} (asked {meta["holds_k_asked"]})'
            )
        print(f'Wrote {body_folder}')
    return written


def check_config_hash(folder: str | Path) -> str | None:
    """The config hash of configs/datasets/<name>.json, resolved as generate resolves it, checked against the
    config_hash of the dataset's dataset.json (user, 2026-12-18): the explicit consistency read from the file is the
    one the data was made with. None without a config file (no explicit consistency); a mismatch is refused."""
    folder = Path(folder)
    path = paths.DATASET_CONFIGS / f'{folder.name}.json'
    if not path.exists():
        return None
    stored = json.loads((folder / 'dataset.json').read_text())['config_hash']
    resolved = load_dataset_config(path).config_hash
    if resolved != stored:
        raise ValueError(
            f'{folder}: config hash {stored[:12]} in dataset.json, but {path} resolves to {resolved[:12]}; '
            'regenerate the dataset or restore its config'
        )
    return resolved


def learning_files(folder: str, out: str | None, motion: str, holds: list[int], rank_k: int) -> Path:
    """The learning command: predictions of every body, then the meshes of the median and the worst body."""
    folder_path = Path(folder)
    out_path = Path(out) if out else paths.LEARNING / folder_path.name
    try:
        if check_config_hash(folder_path) is None:
            raise ValueError(
                f'{folder_path}: no config file {paths.DATASET_CONFIGS / folder_path.name}.json; the mesh needs it'
            )
        config = load_dataset_config(paths.DATASET_CONFIGS / f'{folder_path.name}.json')
        index = viewer_predictions.write_predictions(
            folder_path, out_path / 'predictions', tuple(holds), rank_holds=rank_k
        )
        for which in ('median', 'worst'):
            body = index[which]['body_id']
            write_body_view(config, folder_path, body, motion, out_path / 'mesh')
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        raise SystemExit(f'learning: {error}') from error
    print(index['label'])
    for which in ('median', 'worst'):
        b = index[which]
        print(
            f'{which} body: {b["body_id"]} ({b["family"]}), rank {b["rank"]} of {b["of"]}; median |flexion error| '
            f'holds only {b["holds_only_median_abs_deg"]:.2f}, row A {b["prior_A_median_abs_deg"]:.2f} deg at K = '
            f'{index["rank_holds"]}'
        )
    print(f'Wrote {out_path}')
    return out_path


def consistency_results(folders: list[str] | None, out: str | None, holds: list[int], command: str) -> Path:
    """The consistency command: write the M8c results table and print the sanity row and the first clear wins."""
    folders = folders or [str(f) for f in DEFAULT_DATASETS]
    try:
        for folder in folders:
            check_config_hash(folder)
        written = run_consistency(
            folders,
            out or paths.CONSISTENCY,
            tuple(holds),
            command=command,
            git_commit=pipeline.git_commit(),
            git_dirty=pipeline.git_dirty(),
        )
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f'consistency: {error}') from error
    record = json.loads((written / paths.CONSISTENCY_JSON).read_text())
    print(record['label'])
    family = record['family']
    s = record['sanity']
    if s['ok'] is not None:  # only datasets with an explicit consistency of 0 (user, 2026-12-18)
        print(f'Sanity ({family}, explicit consistency 0, no clear win): {"passed" if s["ok"] else "FAILED"}')
    for generator, rows in record['first_clear'].items():
        for row, hit in rows.items():
            where = 'never' if hit is None else f'consistency {hit["consistency"]}, K = {hit["holds"]}'
            print(f'First clear win, {family}, {generator}, row {row}: {where}')

    def per_k(rec: dict) -> str:  # per DOF: flexion / varus (all six in tau.csv)
        def text(tau) -> str:
            return f'{tau[0]:g}/{tau[1]:g}' if isinstance(tau, list) else f'{tau:g}'

        return ', '.join(f'K{k} {text(t["tau"])}' for k, t in rec['per_k'].items())

    for d in record['datasets']:
        for f in d['folds']:
            a, sp, b = f['tuning']['A'], f['tuning']['A-spline'], f['tuning']['B'].get(family)
            line = f'{d["name"]} fold {f["fold"]}: tau A ({per_k(a)})'
            line += f', tau A-spline {sp["tau"]:g} (noise scale {sp["noise_scale"]:g})'
            if b is not None:
                line += f', tau B {family} ({per_k(b)})'
            print(line)
    for row, c in record['grid_edges'].items():
        print(f'Grid edge, row {row}: tau {c["tau_at_edge"]}, noise scale {c["noise_at_edge"]} of {c["choices"]}')
    print(f'Wrote {written}')
    return written


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog='python -m calibrated_kabsch', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='run calibrated_kabsch on a saved trial')
    r.add_argument('--trial', required=True, help='trial name (in output/calibrated_kabsch/trials) or folder')
    r.add_argument('--calibration', default='oracle', choices=sorted(pipeline.CALIBRATIONS))
    r.add_argument('--fitter', default='kabsch', choices=sorted(FITTERS))
    r.add_argument('--clean-points', default='seen', choices=('seen', 'all'))
    r.add_argument('--name', help='run name (default from the settings, e.g. oracle)')
    robust = r.add_argument_group('robust per-segment fit (every part off unless given; docs/ROBUST_FIT.md)')
    robust.add_argument(
        '--pregate',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='distance pre-gate on (or --no-pregate: off, over a preset)',
    )
    robust.add_argument('--pregate-factor', type=float, help='pre-gate threshold in robust scale units')
    robust.add_argument(
        '--residual-gate',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='residual gate on (or --no-residual-gate: off, over a preset)',
    )
    robust.add_argument('--residual-gate-factor', type=float, help='residual gate threshold in robust scale units')
    robust.add_argument('--weights', choices=('none', 'huber', 'tukey'), help='soft weights')
    robust.add_argument('--robust-preset', choices=list(ROBUST_PRESETS), help='start from a named preset')
    robust.add_argument('--robust-config', help='start from a JSON settings file (RobustConfig.to_json)')
    multi = r.add_argument_group(
        'multi-pose calibration (--calibration multi_pose_oracle; docs/MULTI_POSE_CALIBRATION.md)'
    )
    multi.add_argument('--multi-pose-mode', choices=list(MODES) + [AUTO], help='how the calibration poses are used')
    multi.add_argument('--pose-distance', choices=list(DISTANCES), help='distance between knee poses')
    multi.add_argument('--kernel', choices=list(KERNELS), help='weights of the weighted mode')
    multi.add_argument('--kernel-bandwidth', type=float, help='Gaussian bandwidth, in the units of the distance')
    multi.add_argument('--inverse-distance-power', type=float, help='power of the inverse-distance kernel')
    multi.add_argument('--selector', choices=list(SELECTORS), help='how auto picks a mode')
    multi.add_argument('--selector-metric', choices=list(SELECTOR_METRICS), help='score lowest_loo_error compares')
    multi.add_argument('--multi-pose-config', help='start from a JSON settings file (MultiPoseConfig.to_json)')
    multi.add_argument('--calib-poses', help='frames of each calibration pose, "first-last;first-last;..."')
    multi.add_argument('--calibration-trial', help='calibrate on this trial (name or folder), evaluate on --trial')
    sub.add_parser('list', help='list trials and their runs')
    art = sub.add_parser('artefacts', help='figure data of artefact families (synthetic, ASSUMED amplitudes)')
    art.add_argument('config', nargs='+', help='family config(s) or folder(s) of them, e.g. configs/artefacts')
    art.add_argument('--out', default=str(paths.ARTEFACTS), help='output folder (default %(default)s)')
    art.add_argument('--bodies', type=int, default=3, help='stand-in bodies (default %(default)s)')
    art.add_argument('--seed', type=int, default=0, help='population seed (default %(default)s)')
    gen = sub.add_parser('generate', help='dataset shards and manifest from a dataset config (synthetic)')
    gen.add_argument('--config', required=True, help='dataset config, e.g. configs/datasets/smoke.json')
    gen.add_argument('--out', help=f'dataset folder (default {paths.DATASETS}/<name>)')
    gen.add_argument('--workers', type=int, help='worker processes (default: cores, at most 8; 2 for SKEL)')
    gen.add_argument('--overwrite', action='store_true', help='replace an existing dataset folder')
    pre = sub.add_parser('preview', help='learning slice on test bodies of a dataset (synthetic, TRACKING-ONLY)')
    pre.add_argument('--dataset', default=str(paths.MAIN_DATASET), help='dataset folder (default %(default)s)')
    pre.add_argument('--body', action='append', required=True, help='test body id (body:test); repeat for more')
    pre.add_argument('--out', help=f'output folder (default {paths.PREVIEW}/<dataset>)')
    pre.add_argument(
        '--holds',
        type=int,
        nargs='+',
        default=list(PREVIEW_HOLDS),
        help='K extra holds besides the reference hold (default %(default)s)',
    )
    con = sub.add_parser('consistency', help='M8c results: prior against holds only (synthetic, TRACKING-ONLY)')
    con.add_argument('--dataset', action='append', help='dataset folder; repeat (default: the six M8c variants)')
    con.add_argument('--out', help=f'output folder (default {paths.CONSISTENCY})')
    con.add_argument(
        '--holds',
        type=int,
        nargs='+',
        default=list(HOLDS),
        help='K extra holds besides the reference hold (default %(default)s)',
    )
    lrn = sub.add_parser('learning', help='files of the learning viewer (synthetic, TRACKING-ONLY)')
    lrn.add_argument('--dataset', default=str(paths.MAIN_DATASET), help='dataset folder (default %(default)s)')
    lrn.add_argument('--out', help=f'output folder (default {paths.LEARNING}/<dataset>)')
    lrn.add_argument('--motion', default='exam', help='motion of the meshes (default %(default)s)')
    lrn.add_argument(
        '--holds',
        type=int,
        nargs='+',
        default=list(viewer_predictions.HOLDS),
        help='K extra holds besides the reference hold (default %(default)s; must include --rank-k)',
    )
    lrn.add_argument(
        '--rank-k', type=int, default=viewer_predictions.RANK_HOLDS, help='K of the body ranking (default %(default)s)'
    )
    est = sub.add_parser('estimate', help='estimator with the learned correction (synthetic holds, CALIB_ORACLE)')
    est.add_argument('--trial', required=True, help='dataset shard (.npz) or saved trial folder')
    est.add_argument('--model', required=True, help='fitted correction folder (model.json, model.npz)')
    est.add_argument('--holds', required=True, help="the body's holds shard (.npz)")
    est.add_argument('--out', required=True, help='output folder')
    est.add_argument(
        '--k',
        type=int,
        default=correction_run.DEFAULT_K,
        help='extra holds besides the reference (default %(default)s)',
    )
    a = ap.parse_args(argv)

    if a.cmd == 'estimate':
        try:
            record = correction_run.run_estimate(a.trial, a.model, a.holds, a.out, a.k)
        except (ValueError, FileNotFoundError) as error:
            raise SystemExit(f'estimate: {error}') from error
        print(f'Wrote {Path(a.out).resolve()}')
        print(correction_run.summary_line(record))
        return

    if a.cmd == 'learning':
        learning_files(a.dataset, a.out, a.motion, a.holds, a.rank_k)
        return

    if a.cmd == 'consistency':
        command = 'python -m calibrated_kabsch ' + ' '.join(argv if argv is not None else sys.argv[1:])
        consistency_results(a.dataset, a.out, a.holds, command)
        return

    if a.cmd == 'preview':
        preview_bodies(a.dataset, a.body, a.out, a.holds)
        return

    if a.cmd == 'generate':
        generate_dataset(a.config, a.out, a.workers, a.overwrite)
        return

    if a.cmd == 'artefacts':
        try:
            written = write_curves(a.config, a.out, a.bodies, a.seed)
        except (ValueError, FileNotFoundError) as error:
            raise SystemExit(f'artefacts: {error}') from error
        for path in written:
            print(f'Wrote {path}')
        return

    if a.cmd == 'list':
        for t in sorted(paths.TRIALS.glob('*/trial.json')):
            runs = sorted(p.name for p in (paths.RUNS / t.parent.name).glob('*') if (p / 'run.json').exists())
            print(f'{t.parent.name:32s} runs: {", ".join(runs) or "-"}')
        return
    folder = resolve_trial(a.trial)
    try:
        robust = robust_config_from_arguments(
            a.robust_preset,
            a.robust_config,
            a.pregate,
            a.pregate_factor,
            a.residual_gate,
            a.residual_gate_factor,
            a.weights,
        )
    except ValueError as error:
        raise SystemExit(f'robust fit settings: {error}') from error
    flags = {name: getattr(a, name) for name in MULTI_POSE_FLAGS}
    multi_pose_given = any(value is not None for value in flags.values()) or a.multi_pose_config or a.calib_poses
    if multi_pose_given and a.calibration != 'multi_pose_oracle':
        raise SystemExit('multi-pose flags were given, but --calibration is not multi_pose_oracle')
    try:
        multi_pose = multi_pose_config_from_arguments(a.multi_pose_config, **flags)
    except ValueError as error:
        raise SystemExit(f'multi-pose settings: {error}') from error
    trial = trial_io.load(folder)
    calibration_trial = trial_io.load(resolve_trial(a.calibration_trial)) if a.calibration_trial else None
    if a.calib_poses:
        try:
            groups = parse_frame_groups(a.calib_poses)
        except ValueError as error:
            raise SystemExit(f'--calib-poses: {error}') from error
        if calibration_trial is not None:
            calibration_trial = dataclasses.replace(calibration_trial, calib_poses=groups)
        else:
            trial = dataclasses.replace(trial, calib_poses=groups)
    config = pipeline.RunConfig(
        calibration=a.calibration,
        estimator=EstimatorConfig(fitter=a.fitter, robust=robust),
        clean_points=a.clean_points,
        multi_pose=multi_pose,
    )
    run_trial(trial, folder, config, a.name, calibration_trial=calibration_trial)
