"""Interactive page comparing the multi-pose calibration variants: calibrated on the calibration holds,
evaluated on the exam (hip as in the holds), the exam with the hip still, and the holds themselves.

    python calibrated_kabsch/scripts/make_multi_pose_viewer.py [--n-per-segment 8] [--robust-preset off]
        [--out <file.html>]

Trials and variants come from sim/multi_pose_study.py, like in compare_multi_pose.py, so the page and
that script's tables agree. The data must exist first (docs/MULTI_POSE_CALIBRATION.md, "Data").

Output in output/multi_pose_viewer/: trials/<trial>/ (the evaluation trials as saved), runs/<trial>/<nn_variant>/
(run folders with diagnostics.npz) and, by default, multi_pose_viewer.html: one self-contained file that works
offline (--out moves the page only). Synthetic test data, not evidence about real tissue.
"""

import argparse
import re
from pathlib import Path

from calibrated_kabsch import pipeline
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.core.robust.presets import PRESETS as ROBUST_PRESETS
from calibrated_kabsch.data import io
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.motion_presets import EXAM_PHASES, calibration_hold_phases
from calibrated_kabsch.sim.multi_pose_study import CALIBRATION_NPZ, EVALUATION_NPZ, build_trials, build_variants
from knee_viz.viewers.multi_pose import EvaluationTrial, build_payload, write_viewer

FPS = 10.0  # fps of the exam and calibration_holds presets
OUT = REPO / 'output' / 'multi_pose_viewer'
# Chips with fixed colours on the page, in this order (ink, then categorical slots 1-6); the first is the
# single-pose baseline. The default set (reference, avg, nearest, interp) gets ink, blue, orange and teal.
# All variants can be focused.
MAIN_VARIANTS = [
    'reference(pose 0)',
    'avg',
    'nearest(flexion)',
    'interp(flexion)',
    'weighted(flexion, gaussian 20)',
    'auto(lowest_loo_error) translation_mm',
    'weighted(point_displacement, gaussian 60)',
]


def phases_of(motion_name: str, n_frames: int) -> list[dict]:
    """Frame ranges of the motion's phases; shaded: the exam's stress tests, or the holds. Empty if the frame
    count does not match the preset."""
    if motion_name in ('exam', 'exam_fixed_hip'):
        rows = [(name, duration, column is not None) for name, duration, _, _, column in EXAM_PHASES]
    elif motion_name == 'calibration_holds':
        rows = [(name, duration, hold is not None) for name, duration, _, _, hold in calibration_hold_phases()]
    else:
        return []
    phases, start = [], 0
    for name, duration_s, shade in rows:
        end = start + int(round(duration_s * FPS))
        phases.append({'name': name, 'start': start, 'end': end, 'shade': shade})
        start = end
    return phases if start == n_frames else []


def folder_name(position: int, variant: str) -> str:
    """Run folder name of a variant: its position and its name with every run of other characters as '_'."""
    return f'{position:02d}_' + re.sub(r'[^A-Za-z0-9.]+', '_', variant).strip('_')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--n-per-segment', type=int, default=8, help='dense markers per segment')
    parser.add_argument('--robust-preset', default='off', choices=list(ROBUST_PRESETS))
    parser.add_argument('--out', type=Path, default=OUT / 'multi_pose_viewer.html')
    args = parser.parse_args()

    try:
        holds, evaluation = build_trials(CALIBRATION_NPZ, EVALUATION_NPZ, args.n_per_segment)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    variants = build_variants()
    estimator = EstimatorConfig(robust=ROBUST_PRESETS[args.robust_preset])
    texts = {
        'dense_skel6dof_exam_male_right_seed0': (
            'Exam, hip as in the holds',
            'the hip flexes by half the knee flexion, as in the calibration holds; shaded: stress tests (hand press)',
        ),
        'dense_skel6dof_exam_fixed_hip_male_right_seed0': (
            'Exam, hip still',
            'the hip stays still while the holds flexed it: the skin slides differently at the same knee pose',
        ),
        f'{holds.name}_circular': (
            'Holds (circular)',
            'evaluated on the calibration frames themselves: a check only; shaded: the holds',
        ),
    }
    trials, first_calib = [], None
    for trial_name, trial in evaluation.items():  # build_trials rejects repeated trial names
        trial_folder = trial_io.save(trial, OUT / 'trials' / trial_name)  # the page reads truth and extras here
        runs = {}
        for position, (name, config) in enumerate(variants.items()):
            result = pipeline.run(
                trial,
                pipeline.RunConfig(calibration='multi_pose_oracle', estimator=estimator, multi_pose=config),
                calibration_trial=holds,
            )
            run_dir = OUT / 'runs' / trial_name / folder_name(position, name)
            runs[name] = pipeline.write(result, run_dir, trial_folder=trial_folder)
            first_calib = first_calib or result.calib
        npz = io.load_npz(trial.extras['npz'])
        name, note = texts.get(trial_name, (trial_name, ''))
        trials.append(
            EvaluationTrial(trial_name, name, note, runs, phases_of(str(npz.get('motion_name', '')), len(trial.frames)))
        )
        print(f'{name}: {len(runs)} variants run')

    first_trial = next(iter(evaluation.values()))
    label = (
        f'{first_trial.label(first_calib.label.split(" · multi-pose")[0])} · calibrated on {holds.name} · '
        f'{args.n_per_segment} tattoos per segment · synthetic test, not evidence about real tissue'
    )
    notes = [
        f'calibration npz: {CALIBRATION_NPZ.relative_to(REPO)}',
        'evaluation npz: ' + ', '.join(str(p.relative_to(REPO)) for p in EVALUATION_NPZ),
        'Bandwidths, kernel powers and weighted_dof scales are test settings, not tuned values '
        '(compare_multi_pose.py).',
        f'Robust fit: {args.robust_preset}. ' + str(io.load_npz(first_trial.extras['npz']).get('sta_note', '')),
    ]
    payload = build_payload(trials, MAIN_VARIANTS, label, notes)
    path = write_viewer(payload, args.out)
    print(f'Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
