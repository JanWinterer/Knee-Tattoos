"""Compare robust fit settings on the same synthetic trials: one table and one figure per trial.

    python calibrated_kabsch/scripts/compare_robust.py [--presets off,full_huber,...] [--n-per-segment 12]
        [--outlier-fraction 0.1] [--outlier-mm 20] [--seed 0]

Trials, all on the stand-in mesh (no SKEL needed) with the exam motion, 12 dense skin-vertex markers per
segment (data/skel.dense_trial) and the oracle calibration (TRACKING-ONLY):

1. sta_off:        STA field off, no noise.
2. sta_on:         STA field from configs/sta_default.json (ASSUMED amplitudes).
3. sta_on_noise:   as 2, plus camera noise and rare outliers with the numbers of sim/scenario.NOISE.
4. sta_on_gross:   as 2, plus injected gross outliers: in a fraction of the frames (never the calibration
                   frame), one or two tattoos per segment are moved by a fixed distance in a random
                   direction. Fraction, distance and seed are test settings, written to settings.json.

Every preset of core/robust/presets.py runs on every trial (or the ones given with --presets).
Output per trial in output/robust_compare/<trial>/: table.csv (median, p95 and max |error| per DOF,
frames OK, tattoos rejected), errors_vs_flexion.png (error per DOF against true flexion, one line per
setting) and settings.json. The table is printed. There are no pass/fail thresholds.

The results are tests of the method on synthetic data: stand-in skinning plus an ASSUMED STA field. They
are not evidence about real tissue.
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from calibrated_kabsch import pipeline  # noqa: E402
from calibrated_kabsch.core import knee_angles  # noqa: E402
from calibrated_kabsch.core.estimate import EstimatorConfig  # noqa: E402
from calibrated_kabsch.core.robust.presets import PRESETS  # noqa: E402
from calibrated_kabsch.data import io  # noqa: E402
from calibrated_kabsch.data.skel import dense_trial  # noqa: E402
from calibrated_kabsch.data.trial import Trial  # noqa: E402
from calibrated_kabsch.paths import REPO  # noqa: E402
from calibrated_kabsch.report.style import GRID, LABELS, TEXT, TEXT_2, UNITS, style_axis  # noqa: E402
from calibrated_kabsch.sim import sta_field  # noqa: E402
from calibrated_kabsch.sim.marker_corruption import add_camera_noise, add_gross_outliers  # noqa: E402
from calibrated_kabsch.sim.motion_presets import PRESET_NOTE, load_motion  # noqa: E402
from calibrated_kabsch.sim.scenario import NOISE  # noqa: E402
from calibrated_kabsch.sim.skel6dof import augment_to_6dof, save_npz  # noqa: E402
from calibrated_kabsch.sim.standin import make_standin_npz  # noqa: E402

OUTPUT = REPO / 'output' / 'robust_compare'
STA_CONFIG = REPO / 'configs' / 'sta_default.json'
NOISE_SEED = 11

# One colour per preset, fixed by the preset (never by rank): 'off' is the plain-Kabsch baseline in neutral
# ink, the others take the categorical slots in order (validated reference palette of the dataviz guide).
CATEGORICAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
PRESET_COLOURS = {'off': TEXT} | {name: CATEGORICAL[k] for k, name in enumerate(n for n in PRESETS if n != 'off')}


def make_6dof_npz(folder: Path, sta_on: bool) -> Path:
    """Stand-in exam export, 6-DOF correction and (optionally) the default STA field, saved as an npz.

    Args:
        folder: where to write; the npz is named like make_skel6dof.py's output so labels are right.
        sta_on: apply configs/sta_default.json (True) or no STA (False).

    Returns:
        Path of the 6-DOF npz.
    """
    folder.mkdir(parents=True, exist_ok=True)
    table, motion_name = load_motion('exam')
    export = make_standin_npz('right', folder / 'skel_export_exam_standin_right.npz', motion=table)
    data = augment_to_6dof(io.load_npz(export), table, 'right')
    config = sta_field.load_config(STA_CONFIG) if sta_on else sta_field.STAConfig()
    data = sta_field.apply_sta(data, table, config, 'right')
    data.update(
        motion_name=motion_name, source_npz=str(export), motion_note=PRESET_NOTE, sta_note=sta_field.ASSUMED_NOTE
    )
    return save_npz(data, folder / 'skel6dof_exam_standin_right_seed0.npz')


def with_markers(trial: Trial, name: str, markers: dict, note: str) -> Trial:
    """Copy of the trial with other marker positions, another name and one more note on every label."""
    return Trial(
        name=name,
        markers=markers,
        segment_map=trial.segment_map,
        side=trial.side,
        fps=trial.fps,
        source=trial.source,
        notes=trial.notes + [note],
        calib_frames=trial.calib_frames,
        truth=trial.truth,
        times=trial.times,
        extras=dict(trial.extras),
    )


def build_trials(args: argparse.Namespace) -> tuple[dict[str, Trial], dict]:
    """The four trials, and the settings that made them (for settings.json)."""
    inputs = OUTPUT / '_inputs'
    sta_off = dense_trial(make_6dof_npz(inputs / 'sta_off', sta_on=False), n_per_segment=args.n_per_segment)
    sta_on = dense_trial(make_6dof_npz(inputs / 'sta_on', sta_on=True), n_per_segment=args.n_per_segment)
    noisy, _ = add_camera_noise(sta_on.markers, NOISE_SEED)  # depth axis: world z (assumed)
    gross, moved = add_gross_outliers(
        sta_on.markers, sta_on.segment_map, args.outlier_fraction, args.outlier_mm, args.seed, sta_on.calib_frames
    )
    n_gross_frames = len({frame for frame, _ in moved})
    trials = {
        'sta_off': with_markers(sta_off, 'sta_off', sta_off.markers, 'STA off, no noise'),
        'sta_on': with_markers(sta_on, 'sta_on', sta_on.markers, 'STA on (ASSUMED), no noise'),
        'sta_on_noise': with_markers(sta_on, 'sta_on_noise', noisy, 'STA on + camera noise (sim/scenario.NOISE)'),
        'sta_on_gross': with_markers(
            sta_on, 'sta_on_gross', gross, f'STA on + gross outliers ({args.outlier_mm:g} mm, test setting)'
        ),
    }
    settings = {
        'motion': 'exam (stand-in mesh)',
        'n_per_segment': args.n_per_segment,
        'calibration': 'oracle',
        'sta_config': str(STA_CONFIG.relative_to(REPO)) + ' (ASSUMED amplitudes) for the sta_on trials',
        'camera_noise': {
            'source': 'sim/scenario.NOISE',
            **{k: NOISE[k] for k in ('sigma_xy_mm', 'sigma_z_mm', 'outlier_rate', 'outlier_mm')},
            'depth_axis': 'world z (assumed)',
            'dropout': 'not simulated',
            'seed': NOISE_SEED,
        },
        'gross_outliers': {
            'fraction_of_frames': args.outlier_fraction,
            'distance_mm': args.outlier_mm,
            'tattoos_per_segment': '1 or 2',
            'frames_with_outliers': n_gross_frames,
            'seed': args.seed,
            'note': 'test settings, not measurements; calibration frame untouched',
        },
    }
    return trials, settings


def run_presets(trial: Trial, preset_names: list[str]) -> dict[str, pipeline.RunResult]:
    """pipeline.run of the trial with each preset."""
    return {
        name: pipeline.run(trial, pipeline.RunConfig(estimator=EstimatorConfig(robust=PRESETS[name])))
        for name in preset_names
    }


def summary_table(results: dict[str, pipeline.RunResult]) -> pd.DataFrame:
    """One row per preset: frames OK, tattoos rejected, and median / p95 / max |error| per DOF."""
    rows = []
    for name, result in results.items():
        estimates = result.estimates
        row = {
            'preset': name,
            'frames_ok': int((estimates['status'] == 'OK').sum()),
            'frames': len(estimates),
            'rejected_femur': int(estimates['n_rejected_femur'].sum()),
            'rejected_tibia': int(estimates['n_rejected_tibia'].sum()),
        }
        absolute_errors = result.errors['total'][list(knee_angles.DOF)].abs()
        for dof in knee_angles.DOF:
            row[f'{dof}_median'] = absolute_errors[dof].median()
            row[f'{dof}_p95'] = absolute_errors[dof].quantile(0.95)
            row[f'{dof}_max'] = absolute_errors[dof].max()
        rows.append(row)
    return pd.DataFrame(rows)


def plot_errors(results: dict[str, pipeline.RunResult], trial: Trial, path: Path) -> None:
    """Error per DOF (estimate minus truth) against the true flexion, one line per preset. The exam's stress
    phases happen at fixed flexion (0, 20 and 90 deg), so they show as vertical strokes."""
    flexion = knee_angles.decompose(trial.truth.T_FT[trial.frames], trial.side)['flexion_deg']
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    for k, dof in enumerate(knee_angles.DOF):
        ax = axes[k // 3, k % 3]
        ax.axhline(0, color=GRID, linewidth=1.0)
        for name, result in results.items():
            ax.plot(
                flexion,
                result.errors['total'][dof],
                color=PRESET_COLOURS[name],
                linewidth=2.0 if name == 'off' else 1.2,
                label=name,
                zorder=3 if name == 'off' else 2,
            )
        ax.set_title(f'{LABELS[dof]} error', loc='left', fontsize=9, color=TEXT)
        style_axis(ax, UNITS[dof])
        if k >= 3:
            ax.set_xlabel('true knee flexion (deg)', color=TEXT_2, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='upper center', ncol=len(labels), frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.925)
    )
    fig.suptitle(f'Robust fit settings compared: {trial.name}', x=0.01, ha='left', fontsize=13, color=TEXT)
    label = trial.label('TRACKING-ONLY (oracle calibration)') + ' · synthetic test, not evidence about real tissue'
    fig.text(0.01, 0.955, textwrap.fill(label, 190), fontsize=7.5, color=TEXT_2, va='top')
    fig.subplots_adjust(top=0.84, hspace=0.3, wspace=0.22)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def print_table(trial_name: str, table: pd.DataFrame) -> None:
    """Median and max |error| per DOF, frames OK and rejected tattoos, rounded for the console."""
    shown = table[['preset', 'frames_ok', 'rejected_femur', 'rejected_tibia']].copy()
    for dof in knee_angles.DOF:
        short = dof.removesuffix('_deg').removesuffix('_mm')
        shown[f'{short} med/max'] = [
            f'{m:.2f}/{x:.2f}' for m, x in zip(table[f'{dof}_median'], table[f'{dof}_max'], strict=True)
        ]
    print(f'\n{trial_name} (|error|: deg for flexion/varus/ie, mm for ml/ap/pd)')
    print(shown.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--presets', default=','.join(PRESETS), help=f'comma-separated preset names (default: all: {",".join(PRESETS)})'
    )
    parser.add_argument('--n-per-segment', type=int, default=12, help='dense markers per segment')
    parser.add_argument(
        '--outlier-fraction',
        type=float,
        default=0.1,
        help='trial 4: share of frames with gross outliers (test setting)',
    )
    parser.add_argument('--outlier-mm', type=float, default=20.0, help='trial 4: outlier distance, mm (test setting)')
    parser.add_argument('--seed', type=int, default=0, help='trial 4: seed of the gross outliers')
    args = parser.parse_args()
    preset_names = [name.strip() for name in args.presets.split(',') if name.strip()]
    unknown = [name for name in preset_names if name not in PRESETS]
    if unknown:
        raise SystemExit(f'Unknown presets {unknown}. Choose from: {", ".join(PRESETS)}.')

    trials, settings = build_trials(args)
    for trial_name, trial in trials.items():
        results = run_presets(trial, preset_names)
        table = summary_table(results)
        folder = OUTPUT / trial_name
        folder.mkdir(parents=True, exist_ok=True)
        table.to_csv(folder / 'table.csv', index=False, float_format='%.4f')
        plot_errors(results, trial, folder / 'errors_vs_flexion.png')
        trial_settings = {
            'trial': trial_name,
            'label': trial.label('TRACKING-ONLY (oracle calibration)'),
            'presets': {name: PRESETS[name].to_dict() for name in preset_names},
            **settings,
        }
        (folder / 'settings.json').write_text(json.dumps(trial_settings, indent=1) + '\n')
        print_table(trial_name, table)
    print(f'\nWrote {OUTPUT}/<trial>/table.csv, errors_vs_flexion.png, settings.json')


if __name__ == '__main__':
    main()
