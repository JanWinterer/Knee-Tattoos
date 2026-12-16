"""Interactive page comparing every robust fit preset on a SKEL 6-DOF trial, in five data scenarios.

    python calibrated_kabsch/scripts/make_robust_viewer.py
        [--npz output/skel6dof/skel6dof_exam_male_right_seed0.npz] [--n-per-segment 8]
        [--outlier-fraction 0.1] [--outlier-mm 20] [--seed 0] [--out <file.html>]

Tattoos: n_per_segment skin vertices per segment outside the knee band, chosen as in data/skel.dense_trial
(8 by default, as many as the layout trial of make_skel6dof_trials.py uses). Oracle calibration at frame 0
(TRACKING-ONLY). Scenarios:

1. no_sta:      the skin without the STA field: only SKEL's own skinning moves skin against bone.
2. sta:         with the STA field of the npz (ASSUMED amplitudes).
3. noise:       as 2, plus camera noise and rare outliers from sim/scenario.NOISE (depth axis assumed to
                be SKEL world z, the anterior direction).
4. gross:       as 2, plus gross outliers: in a fraction of the frames one or two tattoos per segment are
                moved by a fixed distance (test settings, never the calibration frame).
5. noise_gross: noise and gross outliers together.

Output (default) in output/robust_viewer/<npz stem>/: trials/<scenario>/ (trial folders; trial.json lists the
corrupted (frame, id) pairs under extras.corrupted), runs/<scenario>/<preset>/ (run folders with
diagnostics.npz) and robust_viewer.html, one self-contained file that works offline (--out moves the page
only). Synthetic test data, not evidence about real tissue.
"""

import argparse
from pathlib import Path

import numpy as np

from calibrated_kabsch import pipeline
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.core.robust.presets import PRESETS
from calibrated_kabsch.data import io
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.skel import dense_trial
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.marker_corruption import add_camera_noise, add_gross_outliers
from calibrated_kabsch.sim.motion_presets import EXAM_PHASES
from knee_viz.viewers.robust import Scenario, build_payload, write_viewer

DEFAULT_NPZ = REPO / 'output' / 'skel6dof' / 'skel6dof_exam_male_right_seed0.npz'
NOISE_SEED = 11
DEPTH_AXIS = 2  # SKEL world z (forward): assumed depth axis of a camera in front of the leg
EXAM_FPS = 10.0  # fps of the exam preset (sim/motion_presets.exam)


def marker_vertex_indices(trial: Trial, skin_verts: np.ndarray) -> dict[int, int]:
    """Skin vertex of each dense-trial tattoo, found by exact position match at frame 0."""
    indices = {}
    for marker_id, position in trial.markers[0].items():
        distances = np.linalg.norm(skin_verts[0] - position, axis=1)
        indices[marker_id] = int(np.argmin(distances))
        if distances[indices[marker_id]] > 1e-12:
            raise ValueError(f'tattoo {marker_id} is not on a skin vertex; the dense trial changed')
    return indices


def markers_from_vertices(skin_verts: np.ndarray, vertex_of: dict[int, int]) -> dict:
    """{frame: {id: (3,)}} from a (P, V, 3) skin vertex array."""
    return {
        frame: {marker_id: skin_verts[frame, vertex] for marker_id, vertex in vertex_of.items()}
        for frame in range(len(skin_verts))
    }


def with_markers(trial: Trial, name: str, markers: dict, note: str, corrupted: set) -> Trial:
    """Copy of the trial with other marker positions, another name, one more note, and the (frame, id) pairs
    corrupted on purpose in its extras."""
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
        extras={**trial.extras, 'corrupted': sorted([int(frame), int(marker_id)] for frame, marker_id in corrupted)},
    )


def run_all_presets(trial: Trial) -> dict:
    """pipeline.run with every preset."""
    return {
        name: pipeline.run(trial, pipeline.RunConfig(estimator=EstimatorConfig(robust=config)))
        for name, config in PRESETS.items()
    }


def exam_phases(n_frames: int, motion_name: str) -> list[dict]:
    """Frame ranges of the exam phases (empty for other motions or a frame count that does not match)."""
    if motion_name not in ('exam', 'exam_fixed_hip'):
        return []
    phases, start = [], 0
    for name, duration_s, _, _, stressed_column in EXAM_PHASES:
        end = start + int(round(duration_s * EXAM_FPS))
        phases.append({'name': name, 'start': start, 'end': end, 'stress': stressed_column is not None})
        start = end
    return phases if start == n_frames else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--npz', default=str(DEFAULT_NPZ), help='6-DOF npz from scripts/make_skel6dof.py')
    parser.add_argument('--n-per-segment', type=int, default=8, help='tattoos per segment')
    parser.add_argument('--outlier-fraction', type=float, default=0.1, help='share of frames with gross outliers')
    parser.add_argument('--outlier-mm', type=float, default=20.0, help='gross outlier distance, mm (test setting)')
    parser.add_argument('--seed', type=int, default=0, help='seed of the gross outliers')
    parser.add_argument('--out', help='output html')
    args = parser.parse_args()
    npz_path = Path(args.npz).resolve()
    npz = io.load_npz(npz_path)

    base = dense_trial(npz_path, n_per_segment=args.n_per_segment)
    vertex_of = marker_vertex_indices(base, np.asarray(npz['skin_verts'], dtype=float))
    with_sta = base.markers
    noisy, noise_outliers = add_camera_noise(with_sta, NOISE_SEED, depth_axis=DEPTH_AXIS)
    gross, moved = add_gross_outliers(
        with_sta, base.segment_map, args.outlier_fraction, args.outlier_mm, args.seed, base.calib_frames
    )
    noisy_gross, moved_noisy = add_gross_outliers(
        noisy, base.segment_map, args.outlier_fraction, args.outlier_mm, args.seed, base.calib_frames
    )
    gross_note = f'{args.outlier_mm:g} mm gross outliers in {args.outlier_fraction:.0%} of frames (test setting)'
    definitions = [
        ('sta', 'STA on', 'SKEL skinning plus the STA field of the npz (ASSUMED amplitudes)', 'sta', with_sta, set()),
        (
            'noise',
            'STA + camera noise',
            'plus camera noise and rare depth outliers from sim/scenario.NOISE',
            'sta',
            noisy,
            noise_outliers,
        ),
        ('gross', 'STA + gross outliers', 'plus ' + gross_note, 'sta', gross, moved),
        (
            'noise_gross',
            'STA + noise + gross',
            'camera noise and ' + gross_note,
            'sta',
            noisy_gross,
            noise_outliers | moved_noisy,
        ),
    ]
    if 'skin_verts_no_sta' in npz:
        no_sta = markers_from_vertices(np.asarray(npz['skin_verts_no_sta'], dtype=float), vertex_of)
        definitions.insert(
            0, ('no_sta', 'STA off', 'only SKEL skinning moves the skin against the bones', 'no_sta', no_sta, set())
        )

    root = REPO / 'output' / 'robust_viewer' / npz_path.stem
    scenarios, first_calib = [], None
    for key, name, note, skin, markers, corrupted in definitions:
        trial = with_markers(base, key, markers, note, corrupted)
        trial_folder = trial_io.save(trial, root / 'trials' / key)  # the page reads truth and extras from here
        results = run_all_presets(trial)
        runs = {
            preset: pipeline.write(result, root / 'runs' / key / preset, trial_folder=trial_folder)
            for preset, result in results.items()
        }
        scenarios.append(Scenario(key, name, note, skin, runs))
        first_calib = first_calib or next(iter(results.values())).calib
        ok = {preset: int((r.estimates['status'] == 'OK').sum()) for preset, r in results.items()}
        print(f'{name}: frames OK per preset {ok}')

    label = (
        f'{base.label(first_calib.label)} · {args.n_per_segment} tattoos per segment · '
        'synthetic test, not evidence about real tissue'
    )
    notes = [
        f'npz: {npz_path.relative_to(REPO) if npz_path.is_relative_to(REPO) else npz_path}',
        f'motion: {npz.get("motion_name", "?")}; {npz.get("motion_note", "")}',
        str(npz.get('sta_note', '')),
        'Camera noise: sim/scenario.NOISE (measured on a real recording; split into lateral and depth assumed); '
        'depth axis assumed to be SKEL world z.',
        'Robust fit defaults are untuned starting values (docs/ROBUST_FIT.md).',
    ]
    payload = build_payload(scenarios, exam_phases(len(base.frames), str(npz.get('motion_name', ''))), label, notes)
    out = Path(args.out) if args.out else root / 'robust_viewer.html'
    path = write_viewer(payload, out)
    print(f'Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
