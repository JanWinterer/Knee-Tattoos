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

Variants (VARIANTS below; --modes keeps the variants of the named modes): reference, avg, interp, nearest
with each distance, weighted with each distance and several kernel settings, and auto with each selector
metric. Every bandwidth and scale here is a test setting, not a tuned value.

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
import dataclasses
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
from calibrated_kabsch.core.calibration.multi_pose import MultiPoseCalibration, MultiPoseConfig  # noqa: E402
from calibrated_kabsch.core.calibration.multi_pose.config import AUTO, MODES  # noqa: E402
from calibrated_kabsch.core.estimate import EstimatorConfig  # noqa: E402
from calibrated_kabsch.core.rigid_transforms import inv_T, rot_error_deg  # noqa: E402
from calibrated_kabsch.core.robust.presets import PRESETS as ROBUST_PRESETS  # noqa: E402
from calibrated_kabsch.data.skel import dense_trial  # noqa: E402
from calibrated_kabsch.data.trial import Trial  # noqa: E402
from calibrated_kabsch.paths import REPO  # noqa: E402
from calibrated_kabsch.report.style import GRID, LABELS, TEXT, TEXT_2, UNITS, style_axis  # noqa: E402
from calibrated_kabsch.sim.motion_presets import calibration_hold_frames  # noqa: E402

OUTPUT = REPO / 'output' / 'multi_pose_compare'
SKEL6DOF = REPO / 'output' / 'skel6dof'
CALIBRATION_NPZ = SKEL6DOF / 'skel6dof_calibration_holds_male_right_seed0.npz'
EVALUATION_NPZ = [SKEL6DOF / 'skel6dof_exam_male_right_seed0.npz',
                  SKEL6DOF / 'skel6dof_exam_fixed_hip_male_right_seed0.npz']

# Test settings, not tuned values. Bandwidths are in the units of each distance.
BANDWIDTHS = {'flexion': (5.0, 10.0, 20.0, 40.0),                 # deg
              'rotation_geodesic': (5.0, 10.0, 20.0, 40.0),       # deg
              'point_displacement': (15.0, 30.0, 60.0, 120.0),    # mm, shank tattoos ~0.2 m from the knee
              'weighted_dof': (0.5, 1.0, 2.0, 4.0)}               # scale units
# weighted_dof: 10 deg of flexion counts as much as 2 deg of varus/valgus or internal/external rotation.
DOF_SCALES = {'flexion_deg': 10.0, 'varus_deg': 2.0, 'ie_deg': 2.0}


def build_variants() -> dict[str, MultiPoseConfig]:
    """Every variant compared, by name. Edit this to add or drop one; names are the configs' labels."""
    base = MultiPoseConfig(dof_scales=DOF_SCALES)
    configs = [dataclasses.replace(base, mode='reference'), dataclasses.replace(base, mode='avg'),
               dataclasses.replace(base, mode='interp')]
    for distance, bandwidths in BANDWIDTHS.items():
        configs.append(dataclasses.replace(base, mode='nearest', distance=distance))
        configs += [dataclasses.replace(base, mode='weighted', distance=distance, kernel='gaussian',
                                        kernel_bandwidth=bandwidth) for bandwidth in bandwidths]
        configs.append(dataclasses.replace(base, mode='weighted', distance=distance, kernel='inverse_distance'))
    # auto picks between the candidates with the distance and kernel of base (flexion, gaussian 20)
    configs += [dataclasses.replace(base, mode=AUTO, selector='lowest_loo_error', selector_metric=metric)
                for metric in ('translation_mm', 'rotation_deg')]
    return {_variant_name(config): config for config in configs}


def _variant_name(config: MultiPoseConfig) -> str:
    name = config.label()
    if config.mode == AUTO:
        name += f' {config.selector_metric}'
    if config.distance == 'weighted_dof' and config.mode in ('nearest', 'weighted'):
        name += ' [' + ', '.join(f'{k} {v:g}' for k, v in config.dof_scales.items()) + ']'
    return name


# Drawn in the figure (all variants go into the table). 'reference' is the single-pose baseline.
FIGURE_VARIANTS = ('reference(pose 0)', 'avg', 'nearest(flexion)', 'weighted(flexion, gaussian 20)',
                   'interp(flexion)', 'auto(lowest_loo_error) translation_mm')
# Fixed colour per variant (validated reference palette of the dataviz guide); the baseline in neutral ink.
FIGURE_COLOURS = dict(zip(FIGURE_VARIANTS, [TEXT, '#257de0', '#f47230', '#00b894', '#6a4ce2', '#ee7fac']))


def build_trials(calibration_npz: Path, evaluation_npz: list[Path], n_per_segment: int) -> tuple[Trial, dict]:
    """The calibration trial (with its hold frames as calib_poses) and the evaluation trials by name."""
    holds = dense_trial(calibration_npz, n_per_segment=n_per_segment)
    groups = calibration_hold_frames()
    if groups[-1][-1] >= len(holds.frames):
        raise SystemExit(f'{calibration_npz.name} has {len(holds.frames)} frames, fewer than the calibration_holds '
                         'preset; make it with that preset (docs/MULTI_POSE_CALIBRATION.md, "Data").')
    holds = dataclasses.replace(holds, calib_poses=groups, calib_frames=list(groups[0]))
    evaluation = {}
    for npz in evaluation_npz:
        trial = dense_trial(npz, n_per_segment=n_per_segment)
        check_same_tattoos(holds, trial)
        evaluation[trial.name] = trial
    circular = dataclasses.replace(holds, name=f'{holds.name}_circular',
                                   notes=holds.notes + ['evaluated on the calibration frames themselves (circular)'])
    evaluation[circular.name] = circular
    return holds, evaluation


def check_same_tattoos(calibration: Trial, evaluation: Trial) -> None:
    """Calibrating on one trial and evaluating on another needs the same tattoo ids at the same places."""
    first_c, first_e = calibration.markers[calibration.frames[0]], evaluation.markers[evaluation.frames[0]]
    if calibration.segment_map != evaluation.segment_map or first_c.keys() != first_e.keys():
        raise SystemExit(f'{evaluation.name}: other tattoo ids than {calibration.name}')
    largest = max(float(np.abs(first_c[m] - first_e[m]).max()) for m in first_c)
    if largest > 1e-9:
        raise SystemExit(f'{evaluation.name}: frame 0 differs from {calibration.name} by {largest * 1000:.3g} mm; '
                         'the trials must share the rest pose (same export settings, same seed).')


def calibration_summary(calib: MultiPoseCalibration) -> dict:
    """Poses, the spread of their reference frames around the average, and the leave-one-pose-out scores."""
    poses = calib.poses
    spread = {}
    for seg in ('FEMUR', 'TIBIA'):
        average = poses.average_reference_frame(seg)
        relative = inv_T(average) @ poses.reference_frames[seg]  # (K, 4, 4) B0_k in the average's frame
        spread[seg] = [{'pose': label,
                        'rotation_deg': rot_error_deg(np.eye(3), rel[:3, :3]),
                        'translation_mm': float(np.linalg.norm(rel[:3, 3]) * 1000)}
                       for label, rel in zip(poses.labels, relative)]
    return {'poses': list(poses.labels), 'flexion_deg': [float(v) for v in poses.flexion_deg],
            'reference_frame_spread_vs_average': spread,
            'note': 'spread: rotation and translation (at the bone origin, the knee) of each pose\'s reference frame '
                    'relative to the average; the rigid part of the skin motion, which no residual can show',
            'leave_one_out': {name: score.to_dict() for name, score in calib.loo_scores.items()}}


def summary_table(results: dict[str, pipeline.RunResult]) -> pd.DataFrame:
    """One row per variant: the mode used, frames OK, and median / p95 / max |error| per DOF."""
    rows = []
    for name, result in results.items():
        row = {'variant': name, 'mode_used': result.calib.mode_name,
               'frames_ok': int((result.estimates['status'] == 'OK').sum()), 'frames': len(result.estimates)}
        absolute_errors = result.errors['total'][list(knee_angles.DOF)].abs()
        for dof in knee_angles.DOF:
            row[f'{dof}_median'] = absolute_errors[dof].median()
            row[f'{dof}_p95'] = absolute_errors[dof].quantile(0.95)
            row[f'{dof}_max'] = absolute_errors[dof].max()
        rows.append(row)
    return pd.DataFrame(rows)


def plot_errors(results: dict[str, pipeline.RunResult], trial: Trial, calibrated_flexion_deg: list[float],
                path: Path) -> None:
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
            ax.plot(flexion, results[name].errors['total'][dof], color=FIGURE_COLOURS[name],
                    linewidth=2.0 if baseline else 1.2, linestyle='--' if name.startswith(AUTO) else '-',
                    label=name, zorder=3 if baseline else 2)
        ax.set_title(f'{LABELS[dof]} error', loc='left', fontsize=9, color=TEXT)
        style_axis(ax, UNITS[dof])
        if k >= 3:
            ax.set_xlabel('true knee flexion (deg); dotted: calibrated flexions', color=TEXT_2, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.925))
    fig.suptitle(f'Multi-pose calibration variants compared: {trial.name}', x=0.01, y=1.0, ha='left',
                 fontsize=13, color=TEXT)
    label = trial.label('TRACKING-ONLY (oracle calibration poses)') + ' · synthetic test, not evidence about real tissue'
    fig.text(0.01, 0.96, textwrap.fill(label, 190), fontsize=7.5, color=TEXT_2, va='top')
    fig.subplots_adjust(top=0.82, hspace=0.3, wspace=0.22)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def print_table(trial_name: str, table: pd.DataFrame) -> None:
    shown = table[['variant', 'mode_used', 'frames_ok']].copy()
    for dof in knee_angles.DOF:
        short = dof.removesuffix('_deg').removesuffix('_mm')
        shown[f'{short} med/max'] = [f'{m:.2f}/{x:.2f}' for m, x in zip(table[f'{dof}_median'], table[f'{dof}_max'])]
    print(f'\n{trial_name} (|error|: deg for flexion/varus/ie, mm for ml/ap/pd)')
    print(shown.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    all_modes = list(MODES) + [AUTO]
    parser.add_argument('--modes', default=','.join(all_modes), help=f'keep the variants of these modes ({all_modes})')
    parser.add_argument('--n-per-segment', type=int, default=8, help='dense markers per segment')
    parser.add_argument('--robust-preset', default='off', choices=list(ROBUST_PRESETS),
                        help='robust settings of every fit, the calibration poses included')
    parser.add_argument('--calibration-npz', type=Path, default=CALIBRATION_NPZ)
    parser.add_argument('--evaluation-npz', type=Path, nargs='+', default=EVALUATION_NPZ)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    modes = [name.strip() for name in args.modes.split(',') if name.strip()]
    unknown = sorted(set(modes) - set(all_modes))
    if unknown:
        raise SystemExit(f'Unknown modes {unknown}; choose from {all_modes}.')
    variants = {name: config for name, config in build_variants().items() if config.mode in modes}

    holds, evaluation = build_trials(args.calibration_npz, args.evaluation_npz, args.n_per_segment)
    estimator = EstimatorConfig(robust=ROBUST_PRESETS[args.robust_preset])
    args.out.mkdir(parents=True, exist_ok=True)
    calibration_written = False
    for trial_name, trial in evaluation.items():
        results = {name: pipeline.run(trial, pipeline.RunConfig(calibration='multi_pose_oracle', estimator=estimator,
                                                                multi_pose=config), calibration_trial=holds)
                   for name, config in variants.items()}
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

    settings = {'calibration_npz': str(args.calibration_npz), 'evaluation_npz': [str(p) for p in args.evaluation_npz],
                'calib_poses': holds.calib_poses, 'n_per_segment': args.n_per_segment,
                'robust_preset': args.robust_preset, 'bandwidths': BANDWIDTHS, 'dof_scales': DOF_SCALES,
                'variants': {name: config.to_dict() for name, config in variants.items()},
                'note': 'bandwidths and scales are test settings, not tuned values; synthetic data (SKEL skinning '
                        'plus the ASSUMED STA field), not evidence about real tissue'}
    (args.out / 'settings.json').write_text(json.dumps(settings, indent=1) + '\n')
    print(f'\nWrote {args.out}')


if __name__ == '__main__':
    main()
