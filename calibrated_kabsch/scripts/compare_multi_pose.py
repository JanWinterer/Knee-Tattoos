"""Compare the multi-pose calibration variants: calibrate on the calibration holds, evaluate on the exam.

    python calibrated_kabsch/scripts/compare_multi_pose.py [--modes reference,avg,nearest,weighted,interp,auto]
        [--n-per-segment 8] [--robust-preset off] [--calibration-npz <npz>] [--evaluation-npz <npz> ...]

Data (make them first, see docs/MULTI_POSE_CALIBRATION.md, "Data"):

    calibration  output/skel6dof/skel6dof_calibration_holds_male_right_seed0.npz   holds at 0/30/60/90 deg
    evaluation   output/skel6dof/skel6dof_exam_male_right_seed0.npz                hip flexes with the knee
                 output/skel6dof/skel6dof_exam_fixed_hip_male_right_seed0.npz      hip still
                 and the holds themselves (circular: calibrated and evaluated on the same frames; a check only)

Every trial is a dense skin-vertex trial (data/skel.dense_trial, same seed, so the same skin vertices in
every trial: the script checks that frame 0 is the same). The calibration poses are the holds
(sim/motion_presets.calibration_hold_frames); the reference pose is the 0 deg hold, which is also the
single-pose oracle calibration window, so 'reference' is the single-pose baseline.

Trials and variants come from sim/multi_pose_study.py (shared with make_multi_pose_viewer.py); --modes keeps
the variants of the named modes: reference, avg, interp, nearest with each distance, weighted with each
distance and several kernel settings, and auto with each selector metric. Every bandwidth and scale is a
test setting, not a tuned value.

Output in output/multi_pose_compare/:
    calibration.json         the calibration poses, the spread of their reference frames (the rigid part of the
                             skin motion each pose saw, relative to the average) and the leave-one-pose-out scores
    <trial>/table.csv        per variant: chosen mode, frames OK, median / p95 / max |error| per DOF
    <trial>/errors_vs_flexion.png   error per DOF against true flexion for FIGURE_VARIANTS
    settings.json            everything needed to repeat the run
There are no pass/fail thresholds. The data are synthetic (SKEL skinning plus the ASSUMED STA field of
configs/sta_default.json): results are tests of the method, not evidence about real tissue.
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from calibrated_kabsch import pipeline  # noqa: E402
from calibrated_kabsch.core import knee_angles  # noqa: E402
from calibrated_kabsch.core.calibration.multi_pose import MultiPoseCalibration  # noqa: E402
from calibrated_kabsch.core.calibration.multi_pose.config import AUTO, MODES  # noqa: E402
from calibrated_kabsch.core.estimate import EstimatorConfig  # noqa: E402
from calibrated_kabsch.core.rigid_transforms import inv_T, rot_error_deg  # noqa: E402
from calibrated_kabsch.core.robust.presets import PRESETS as ROBUST_PRESETS  # noqa: E402
from calibrated_kabsch.data.trial import Trial  # noqa: E402
from calibrated_kabsch.paths import REPO  # noqa: E402
from calibrated_kabsch.report.style import GRID, LABELS, TEXT, TEXT_2, UNITS, style_axis  # noqa: E402
from calibrated_kabsch.sim.multi_pose_study import (  # noqa: E402
    BANDWIDTHS,
    CALIBRATION_NPZ,
    DOF_SCALES,
    EVALUATION_NPZ,
    build_trials,
    build_variants,
)

OUTPUT = REPO / 'output' / 'multi_pose_compare'


# Drawn in the figure (all variants go into the table). 'reference' is the single-pose baseline.
FIGURE_VARIANTS = (
    'reference(pose 0)',
    'avg',
    'nearest(flexion)',
    'weighted(flexion, gaussian 20)',
    'interp(flexion)',
    'auto(lowest_loo_error) translation_mm',
)
# Fixed colour per variant (validated reference palette of the dataviz guide); the baseline in neutral ink.
FIGURE_COLOURS = dict(zip(FIGURE_VARIANTS, [TEXT, '#257de0', '#f47230', '#00b894', '#6a4ce2', '#ee7fac'], strict=True))


def calibration_summary(calib: MultiPoseCalibration) -> dict:
    """Poses, the spread of their reference frames around the average, and the leave-one-pose-out scores."""
    poses = calib.poses
    spread = {}
    for seg in ('FEMUR', 'TIBIA'):
        average = poses.average_reference_frame(seg)
        relative = inv_T(average) @ poses.reference_frames[seg]  # (K, 4, 4) B0_k in the average's frame
        spread[seg] = [
            {
                'pose': label,
                'rotation_deg': rot_error_deg(np.eye(3), rel[:3, :3]),
                'translation_mm': float(np.linalg.norm(rel[:3, 3]) * 1000),
            }
            for label, rel in zip(poses.labels, relative, strict=True)
        ]
    return {
        'poses': list(poses.labels),
        'flexion_deg': [float(v) for v in poses.flexion_deg],
        'reference_frame_spread_vs_average': spread,
        'note': 'spread: rotation and translation (at the bone origin, the knee) of each pose\'s reference frame '
        'relative to the average; the rigid part of the skin motion, which no residual can show',
        'leave_one_out': {name: score.to_dict() for name, score in calib.loo_scores.items()},
    }


def summary_table(results: dict[str, pipeline.RunResult]) -> pd.DataFrame:
    """One row per variant: the mode used, frames OK, and median / p95 / max |error| per DOF."""
    rows = []
    for name, result in results.items():
        row = {
            'variant': name,
            'mode_used': result.calib.mode_name,
            'frames_ok': int((result.estimates['status'] == 'OK').sum()),
            'frames': len(result.estimates),
        }
        absolute_errors = result.errors['total'][list(knee_angles.DOF)].abs()
        for dof in knee_angles.DOF:
            row[f'{dof}_median'] = absolute_errors[dof].median()
            row[f'{dof}_p95'] = absolute_errors[dof].quantile(0.95)
            row[f'{dof}_max'] = absolute_errors[dof].max()
        rows.append(row)
    return pd.DataFrame(rows)


def plot_errors(
    results: dict[str, pipeline.RunResult], trial: Trial, calibrated_flexion_deg: list[float], path: Path
) -> None:
    """Error per DOF against the true flexion for FIGURE_VARIANTS; thin vertical lines at the calibrated
    flexions."""
    shown = [name for name in FIGURE_VARIANTS if name in results]
    flexion = knee_angles.decompose(trial.truth.T_FT[trial.frames], trial.side)['flexion_deg']
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    for k, dof in enumerate(knee_angles.DOF):
        ax = axes[k // 3, k % 3]
        ax.axhline(0, color=GRID, linewidth=1.0)
        for value in calibrated_flexion_deg:
            ax.axvline(value, color=GRID, linewidth=0.8, linestyle=':')
        for name in shown:
            baseline = name == FIGURE_VARIANTS[0]
            # auto is dashed: it draws exactly over the mode it picked
            ax.plot(
                flexion,
                results[name].errors['total'][dof],
                color=FIGURE_COLOURS[name],
                linewidth=2.0 if baseline else 1.2,
                linestyle='--' if name.startswith(AUTO) else '-',
                label=name,
                zorder=3 if baseline else 2,
            )
        ax.set_title(f'{LABELS[dof]} error', loc='left', fontsize=9, color=TEXT)
        style_axis(ax, UNITS[dof])
        if k >= 3:
            ax.set_xlabel('true knee flexion (deg); dotted: calibrated flexions', color=TEXT_2, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.925))
    fig.suptitle(
        f'Multi-pose calibration variants compared: {trial.name}', x=0.01, y=1.0, ha='left', fontsize=13, color=TEXT
    )
    label = (
        trial.label('TRACKING-ONLY (oracle calibration poses)') + ' · synthetic test, not evidence about real tissue'
    )
    fig.text(0.01, 0.96, textwrap.fill(label, 190), fontsize=7.5, color=TEXT_2, va='top')
    fig.subplots_adjust(top=0.82, hspace=0.3, wspace=0.22)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def print_table(trial_name: str, table: pd.DataFrame) -> None:
    shown = table[['variant', 'mode_used', 'frames_ok']].copy()
    for dof in knee_angles.DOF:
        short = dof.removesuffix('_deg').removesuffix('_mm')
        shown[f'{short} med/max'] = [
            f'{m:.2f}/{x:.2f}' for m, x in zip(table[f'{dof}_median'], table[f'{dof}_max'], strict=True)
        ]
    print(f'\n{trial_name} (|error|: deg for flexion/varus/ie, mm for ml/ap/pd)')
    print(shown.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    all_modes = list(MODES) + [AUTO]
    parser.add_argument('--modes', default=','.join(all_modes), help=f'keep the variants of these modes ({all_modes})')
    parser.add_argument('--n-per-segment', type=int, default=8, help='dense markers per segment')
    parser.add_argument(
        '--robust-preset',
        default='off',
        choices=list(ROBUST_PRESETS),
        help='robust settings of every fit, the calibration poses included',
    )
    parser.add_argument('--calibration-npz', type=Path, default=CALIBRATION_NPZ)
    parser.add_argument('--evaluation-npz', type=Path, nargs='+', default=EVALUATION_NPZ)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    modes = [name.strip() for name in args.modes.split(',') if name.strip()]
    unknown = sorted(set(modes) - set(all_modes))
    if unknown:
        raise SystemExit(f'Unknown modes {unknown}; choose from {all_modes}.')
    variants = {name: config for name, config in build_variants().items() if config.mode in modes}

    try:
        holds, evaluation = build_trials(args.calibration_npz, args.evaluation_npz, args.n_per_segment)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    estimator = EstimatorConfig(robust=ROBUST_PRESETS[args.robust_preset])
    args.out.mkdir(parents=True, exist_ok=True)
    calibration_written = False
    for trial_name, trial in evaluation.items():
        results = {
            name: pipeline.run(
                trial,
                pipeline.RunConfig(calibration='multi_pose_oracle', estimator=estimator, multi_pose=config),
                calibration_trial=holds,
            )
            for name, config in variants.items()
        }
        if not calibration_written:  # the calibration is the same for every trial and variant
            summary = calibration_summary(next(iter(results.values())).calib)
            (args.out / 'calibration.json').write_text(json.dumps(summary, indent=1) + '\n')
            calibration_written = True
        folder = args.out / trial_name
        folder.mkdir(parents=True, exist_ok=True)
        table = summary_table(results)
        table.to_csv(folder / 'table.csv', index=False, float_format='%.4f')
        plot_errors(results, trial, summary['flexion_deg'], folder / 'errors_vs_flexion.png')
        print_table(trial_name, table)

    settings = {
        'calibration_npz': str(args.calibration_npz),
        'evaluation_npz': [str(p) for p in args.evaluation_npz],
        'calib_poses': holds.calib_poses,
        'n_per_segment': args.n_per_segment,
        'robust_preset': args.robust_preset,
        'bandwidths': BANDWIDTHS,
        'dof_scales': DOF_SCALES,
        'variants': {name: config.to_dict() for name, config in variants.items()},
        'note': 'bandwidths and scales are test settings, not tuned values; synthetic data (SKEL skinning '
        'plus the ASSUMED STA field), not evidence about real tissue',
    }
    (args.out / 'settings.json').write_text(json.dumps(settings, indent=1) + '\n')
    print(f'\nWrote {args.out}')


if __name__ == '__main__':
    main()
