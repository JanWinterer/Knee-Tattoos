"""Small stand-in inputs for the golden viewer payloads, and the digest the goldens store.

Synthetic stand-in leg, ASSUMED STA amplitudes, TRACKING-ONLY (oracle calibration). Every trial is saved and
read back before it runs, so a viewer that reads the trial folder sees exactly the numbers the run saw. Every
run is written to a run folder (pipeline.write). Nothing here imports a viewer: the same inputs fed the old
calibrated_kabsch/report builders when the goldens were recorded (before the move) and feed the
knee_viz viewers now (only the page's JSON writer, page.payload_text, is shared). The inputs are kept small so
the golden tests stay in the fast suite.

A golden holds the sha256 of the payload text as the page gets it, plus a digest tree: the payload with every
long string or long list replaced by its sha256 and size, so a failing test names the key that changed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from calibrated_kabsch import pipeline
from calibrated_kabsch.core.calibration.multi_pose import MultiPoseConfig
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.core.robust.presets import PRESETS
from calibrated_kabsch.data import io, rendered
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.outliers import add_gross_outliers
from calibrated_kabsch.data.skel import dense_trial, marker_vertex_indices, markers_from_vertices
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim import scenario, sta_field, tattoo_layout
from calibrated_kabsch.sim.marker_corruption import add_camera_noise
from calibrated_kabsch.sim.motion_presets import (
    calibration_hold_frames,
    calibration_holds,
    empty_table,
    random_motion,
    validate_motion_table,
)
from calibrated_kabsch.sim.skel6dof import augment_to_6dof, save_npz
from calibrated_kabsch.sim.standin import make_standin_npz
from knee_viz.viewers.page import payload_text

GOLDEN = Path(__file__).parent / 'golden'
LIST_DIGEST_ABOVE = 64  # number lists longer than this many JSON characters are stored as a digest
TEXT_DIGEST_ABOVE = 256  # strings longer than this too

# presets that reach every weight and reason branch: plain fit, Huber down-weighting, both gates, Tukey weight 0
ROBUST_PRESETS = ('off', 'huber_only', 'gates_only', 'full_tukey')
HOLDS_FPS = 4.0  # 4 frames per hold, 34 frames in all
MULTI_POSE_VARIANTS = {
    'reference(pose 0)': MultiPoseConfig(mode='reference'),
    'avg': MultiPoseConfig(mode='avg'),
    'nearest(flexion)': MultiPoseConfig(mode='nearest'),
    'interp(flexion)': MultiPoseConfig(mode='interp'),
}
LABEL = 'golden input · synthetic stand-in, not evidence about real tissue'
NOTES = ['golden input note']


# ---- digest ----------------------------------------------------------------------------------------------


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def digest(value):
    """The payload with long strings and long lists of non-dicts replaced by {'sha256', 'size'}; NaN as 'NaN'."""
    if isinstance(value, dict):
        return {str(key): digest(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        if any(isinstance(item, dict) for item in value):
            return [digest(item) for item in value]
        text = json.dumps(value, separators=(',', ':'))
        if len(text) > LIST_DIGEST_ABOVE:
            return {'sha256': _sha(text), 'size': len(value)}
        return [digest(item) for item in value]
    if isinstance(value, str) and len(value) > TEXT_DIGEST_ABOVE:
        return {'sha256': _sha(value), 'size': len(value)}
    if isinstance(value, float) and math.isnan(value):
        return 'NaN'
    return value


def record(payload: dict) -> dict:
    """What a golden file holds."""
    return {'payload_sha256': _sha(payload_text(payload)), 'tree': json.loads(json.dumps(digest(payload)))}


# ---- shared helpers --------------------------------------------------------------------------------------


def saved(trial: Trial, folder: Path) -> Trial:
    """Save the trial and read it back (markers are stored with 9 decimals)."""
    return trial_io.load(trial_io.save(trial, folder))


def skel6dof_npz(table: pd.DataFrame, path: Path, motion_name: str) -> Path:
    """Stand-in export posed with the table, made 6-DOF, with the default STA field (as make_skel6dof.py)."""
    export = make_standin_npz('right', path.with_name(path.stem + '_export.npz'), motion=table, compressed=False)
    data = augment_to_6dof(io.load_npz(export), table, 'right')
    data = sta_field.apply_sta(data, table, sta_field.load_config(REPO / 'configs' / 'sta_default.json'), 'right')
    data.update(motion_name=motion_name)
    return save_npz(data, path, compressed=False)


# ---- demo ------------------------------------------------------------------------------------------------


@dataclass
class DemoInputs:
    sim: scenario.Simulation
    spans: list  # (name, start s, end s), scenario.phase_spans
    trial: Trial
    result: pipeline.RunResult
    run_dir: Path


def demo_inputs(root: Path) -> DemoInputs:
    """The demo scene at 10 fps (run_demo.py uses 30), oracle run on every true point as run_demo does."""
    sim = scenario.simulate(fps=10.0, seed=0)
    trial = saved(scenario.to_trial(sim, fps=10.0), root / 'demo_scenario')
    result = pipeline.run(trial, pipeline.RunConfig(clean_points='all'))
    run_dir = pipeline.write(result, root / 'demo_scenario' / 'runs' / 'oracle', trial_folder=root / 'demo_scenario')
    return DemoInputs(sim, scenario.phase_spans(sim.motion), trial, result, run_dir)


# ---- skel (rendered trial without Blender) ---------------------------------------------------------------


def fake_rendered_folder(npz_path: Path, folder: Path, n_per_segment: int = 4, seed: int = 0) -> Path:
    """A rendered trial folder as make_trial.py rendered leaves it, with the Blender and tracking steps faked.

    tattoo_layout.prepare places the tattoos and camera. render/ gets camera.json, markers.json,
    ground_truth.csv (true centres projected with the pinhole model) and flat grey colour frames; tracked/
    gets the true centres plus 0.5 mm noise, with about one detection in ten dropped.
    """
    spec = tattoo_layout.prepare(npz_path, folder, n_per_segment=n_per_segment)
    scene = np.load(folder / rendered.SCENE_FILE)
    T_C_W = inv_T(scene['T_world_cam'])
    centres = apply_T(T_C_W, scene['centres'])  # (P, K, 3) camera frame
    normals = scene['normals'] @ T_C_W[:3, :3].T
    n_frames, n_tattoos = centres.shape[:2]
    to_camera = -centres / np.linalg.norm(centres, axis=-1, keepdims=True)
    view_cos = np.sum(normals * to_camera, axis=-1)
    u = spec['fx'] * centres[..., 0] / centres[..., 2] + spec['cx']
    v = spec['fy'] * centres[..., 1] / centres[..., 2] + spec['cy']

    render = folder / rendered.RENDER_DIR
    (render / 'color').mkdir(parents=True, exist_ok=True)
    (render / 'camera.json').write_text(json.dumps({k: spec[k] for k in ('width', 'height', 'fx', 'fy', 'cx', 'cy')}))
    (render / 'markers.json').write_text(json.dumps({'size_m': spec['size_m']}))
    rows = [
        (p, p / spec['fps'], k, *centres[p, k], u[p, k], v[p, k], view_cos[p, k])
        for p in range(n_frames)
        for k in range(n_tattoos)
    ]
    columns = ['frame', 'time_s', 'marker_id', 'x_cam_m', 'y_cam_m', 'z_cam_m', 'u_px', 'v_px', 'view_cos']
    pd.DataFrame(rows, columns=columns).to_csv(render / 'ground_truth.csv', index=False)
    for p in range(n_frames):
        image = np.full((spec['height'], spec['width'], 3), 40 + 8 * p, dtype=np.uint8)
        cv2.imwrite(str(render / 'color' / f'{p:06d}.png'), image)

    rng = np.random.default_rng(seed)
    tracked = {
        p: {k: centres[p, k] + rng.normal(0.0, 0.0005, 3) for k in range(n_tattoos) if rng.random() > 0.1}
        for p in range(n_frames)
    }
    (folder / rendered.TRACKED_DIR).mkdir(exist_ok=True)
    io.write_markers(folder / rendered.TRACKED_DIR / 'markers_camera.csv', tracked, spec['fps'])
    return folder


def short_knee_bend(n_frames: int = 16) -> pd.DataFrame:
    """Knee bend 0 -> 90 deg in n_frames poses, hip still (the stand-in default has 46)."""
    table = empty_table(n_frames)
    table['flexion_deg'] = np.linspace(0.0, 90.0, n_frames)
    return validate_motion_table(table)


@dataclass
class SkelInputs:
    folder: Path  # the rendered trial folder
    trial: Trial
    result: pipeline.RunResult
    run_dir: Path


def skel_inputs(root: Path) -> SkelInputs:
    """Stand-in knee bend (16 poses), 4 tattoos per segment, faked render and tracking, oracle run."""
    npz = make_standin_npz(
        'right', root / 'knee_bend_anim_standin_right.npz', motion=short_knee_bend(), compressed=False
    )
    folder = fake_rendered_folder(npz, root / 'standin_right')
    rendered.build_trial(folder)  # writes the trial files, as make_trial.py rendered does
    trial = trial_io.load(folder)
    result = pipeline.run(trial)
    return SkelInputs(folder, trial, result, pipeline.write(result, folder / 'runs' / 'oracle', trial_folder=folder))


# ---- layout (not a golden) -------------------------------------------------------------------------------


@dataclass
class LayoutInputs:
    folder: Path  # the layout trial folder (scene.npz, spec.json, aruco/, no render)
    npz_path: Path
    trial: Trial
    run_dir: Path


def layout_inputs(root: Path) -> LayoutInputs:
    """Stand-in 6-DOF knee bend (16 poses, hip still, default STA), the tattoo layout with 4 tattoos per
    segment and true centres as markers (no render), oracle run. Input of the skel and demo viewers' layout
    paths; no golden is recorded from it."""
    npz_path = skel6dof_npz(short_knee_bend(), root / 'skel6dof_knee_bend_standin_right_seed0.npz', 'knee_bend')
    folder = root / 'layout_standin_right'
    trial = saved(tattoo_layout.layout_trial(npz_path, folder, n_per_segment=4), folder)
    result = pipeline.run(trial)
    return LayoutInputs(
        folder, npz_path, trial, pipeline.write(result, folder / 'runs' / 'oracle', trial_folder=folder)
    )


# ---- robust ----------------------------------------------------------------------------------------------


@dataclass
class RobustScenario:
    key: str
    name: str
    note: str
    skin: str  # 'sta' or 'no_sta'
    trial: Trial  # read back from its folder
    corrupted: set  # (frame, id) moved on purpose
    results: dict  # preset -> RunResult
    run_dirs: dict  # preset -> run folder


@dataclass
class RobustInputs:
    npz_path: Path
    presets: dict  # name -> RobustConfig, in page order
    scenarios: list[RobustScenario]
    phases: list[dict]


def robust_inputs(root: Path) -> RobustInputs:
    """Random 6-DOF motion (30 frames) on the stand-in with STA, 5 tattoos per segment. Three scenarios of
    make_robust_viewer.py: STA off, STA on, and STA with camera noise and 20 mm gross outliers in 10 % of the
    frames (test settings). Four robust presets."""
    table = random_motion(seed=0, n_frames=30)
    npz_path = skel6dof_npz(table, root / 'skel6dof_random_standin_right_seed0.npz', 'random')
    npz = io.load_npz(npz_path)
    base = dense_trial(npz_path, n_per_segment=5)
    vertex_of = marker_vertex_indices(base, np.asarray(npz['skin_verts'], dtype=float))
    no_sta = markers_from_vertices(np.asarray(npz['skin_verts_no_sta'], dtype=float), vertex_of)
    noisy, noise_outliers = add_camera_noise(base.markers, 11, depth_axis=2)
    noisy_gross, moved = add_gross_outliers(noisy, base.segment_map, 0.1, 20.0, 0, base.calib_frames)
    definitions = [
        ('no_sta', 'STA off', 'only skinning moves the skin', 'no_sta', no_sta, set()),
        ('sta', 'STA on', 'skinning plus the STA field', 'sta', base.markers, set()),
        (
            'noise_gross',
            'STA + noise + gross',
            'camera noise and gross outliers',
            'sta',
            noisy_gross,
            noise_outliers | moved,
        ),
    ]
    presets = {name: PRESETS[name] for name in ROBUST_PRESETS}
    scenarios = []
    for key, name, note, skin, markers, corrupted in definitions:
        extras = {**base.extras, 'corrupted': sorted([int(f), int(m)] for f, m in corrupted)}
        trial = dataclasses.replace(base, name=key, markers=markers, notes=base.notes + [note], extras=extras)
        trial = saved(trial, root / 'trials' / key)
        results = {
            preset: pipeline.run(trial, pipeline.RunConfig(estimator=EstimatorConfig(robust=config)))
            for preset, config in presets.items()
        }
        run_dirs = {
            preset: pipeline.write(result, root / 'runs' / key / preset, trial_folder=root / 'trials' / key)
            for preset, result in results.items()
        }
        scenarios.append(RobustScenario(key, name, note, skin, trial, corrupted, results, run_dirs))
    phases = [
        {'name': 'first', 'start': 0, 'end': 15, 'stress': False},
        {'name': 'second', 'start': 15, 'end': 30, 'stress': True},
    ]
    return RobustInputs(npz_path, presets, scenarios, phases)


# ---- multi-pose ------------------------------------------------------------------------------------------


@dataclass
class MultiPoseTrial:
    key: str
    name: str
    note: str
    npz_path: Path
    trial: Trial  # read back from its folder
    results: dict  # variant -> RunResult
    run_dirs: dict  # variant -> run folder
    phases: list


@dataclass
class MultiPoseInputs:
    holds: Trial
    hold_frames: list[list[int]]
    trials: list[MultiPoseTrial]


def multi_pose_inputs(root: Path) -> MultiPoseInputs:
    """Calibrated on the stand-in calibration holds at 4 fps (6 tattoos per segment); evaluated on the holds
    themselves and on a copy with camera noise; four variants."""
    npz_path = skel6dof_npz(
        calibration_holds(fps=HOLDS_FPS),
        root / 'skel6dof_calibration_holds_standin_right_seed0.npz',
        'calibration_holds',
    )
    groups = calibration_hold_frames(fps=HOLDS_FPS)
    holds = dataclasses.replace(dense_trial(npz_path, n_per_segment=6), calib_poses=groups, calib_frames=groups[0])
    holds = saved(holds, root / 'trials' / 'holds')
    noisy_markers, _ = add_camera_noise(holds.markers, 3, depth_axis=2)
    noisy = saved(dataclasses.replace(holds, name='holds_noisy', markers=noisy_markers), root / 'trials' / 'noisy')
    evaluation = [
        ('holds_circular', 'Holds (circular)', 'evaluated on the calibration frames', holds, 'holds'),
        ('holds_noisy', 'Holds with camera noise', 'calibrated on the clean holds', noisy, 'noisy'),
    ]
    trials = []
    for key, name, note, trial, folder in evaluation:
        results = {
            variant: pipeline.run(
                trial, pipeline.RunConfig(calibration='multi_pose_oracle', multi_pose=config), calibration_trial=holds
            )
            for variant, config in MULTI_POSE_VARIANTS.items()
        }
        run_dirs = {
            variant: pipeline.write(result, root / 'runs' / key / f'v{i}', trial_folder=root / 'trials' / folder)
            for i, (variant, result) in enumerate(results.items())
        }
        phases = [{'name': 'all', 'start': 0, 'end': len(trial.frames), 'shade': False}]
        trials.append(MultiPoseTrial(key, name, note, npz_path, trial, results, run_dirs, phases))
    return MultiPoseInputs(holds, groups, trials)
