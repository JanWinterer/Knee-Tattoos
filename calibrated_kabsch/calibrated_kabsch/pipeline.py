"""One run of the estimator on a Trial, and the files it writes.

run() calibrates on the tracked points and estimates every frame. If the trial has ground truth, it also
computes the errors. If it has the true tattoo positions as well, it repeats the estimate on those, which
splits the error into an estimation part (the method) and a tracking part (the camera).

clean_points chooses which true positions that second estimate uses: 'seen' takes only the tattoos the
tracker reported in each frame, 'all' takes every tattoo.

Calibrations (CALIBRATIONS, chosen by RunConfig.calibration):
    oracle             one pose: the median over trial.calib_frames, B0 from the true bone frames
    multi_pose_oracle  one pose per entry of trial.calib_poses, B_k from the true bone frames, combined as
                       RunConfig.multi_pose says (core/calibration/multi_pose/)

run(..., calibration_trial=other) calibrates on another trial (same tattoo ids and coordinates, for example
calibration holds recorded before the exam) and evaluates on this one.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration import Calibration, calibrate_oracle, median_snapshot
from calibrated_kabsch.core.calibration import save as save_calibration
from calibrated_kabsch.core.calibration.multi_pose import MultiPoseCalibration, MultiPoseConfig, calibrate_multi_pose
from calibrated_kabsch.core.estimate import EstimatorConfig, PoseResult, T_from_df, estimate_frame, results_table
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data import run_folder as files
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.evaluation import diagnostics, metrics
from calibrated_kabsch.paths import REPO


def oracle_from_trial(trial: Trial, points: dict, snapshot: dict | None = None) -> Calibration:
    """P0 from the snapshot (by default the median over trial.calib_frames), B0 from the true bone frames
    at the first calibration frame."""
    if trial.truth is None:
        raise ValueError(f'oracle calibration needs truth; trial {trial.name!r} has none')
    f0 = trial.calib_frames[0]
    snap = snapshot if snapshot is not None else median_snapshot(points, trial.calib_frames)
    return calibrate_oracle(snap, trial.segment_map, trial.truth.B_F[f0], trial.truth.B_T[f0], trial.side, f0)


def multi_pose_oracle_from_trial(trial: Trial, points: dict, config: RunConfig) -> MultiPoseCalibration:
    """One calibration pose per entry of trial.calib_poses: the median over its frames, and the true bone
    frames at its first frame. The pose fits use the run's robust settings."""
    if trial.truth is None:
        raise ValueError(f'multi-pose oracle calibration needs truth; trial {trial.name!r} has none')
    if not trial.calib_poses:
        raise ValueError(
            f'multi-pose calibration needs trial.calib_poses (frames of each calibration pose); '
            f'trial {trial.name!r} has none'
        )
    snapshots = [median_snapshot(points, frames) for frames in trial.calib_poses]
    bone_frames = [
        {'FEMUR': trial.truth.B_F[frames[0]], 'TIBIA': trial.truth.B_T[frames[0]]} for frames in trial.calib_poses
    ]
    knee_deg = trial.truth.knee_deg
    labels = [
        (f'{float(knee_deg[frames[0]]):.0f} deg, ' if knee_deg is not None else '') + f'frames {frames[0]}-{frames[-1]}'
        for frames in trial.calib_poses
    ]
    estimator = config.estimator
    return calibrate_multi_pose(
        snapshots,
        bone_frames,
        trial.segment_map,
        trial.side,
        config.multi_pose,
        pose_frames=trial.calib_poses,
        labels=labels,
        frame_source='oracle',
        robust=estimator.robust,
        min_markers=estimator.min_markers,
        min_spread_m=estimator.min_spread_m,
    )


# name -> function(trial, points, snapshot, run config) -> Calibration
CALIBRATIONS = {
    'oracle': lambda trial, points, snapshot, config: oracle_from_trial(trial, points, snapshot),
    'multi_pose_oracle': lambda trial, points, snapshot, config: multi_pose_oracle_from_trial(trial, points, config),
}


@dataclass(frozen=True)
class RunConfig:
    calibration: str = 'oracle'
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)
    clean_points: str = 'seen'
    multi_pose: MultiPoseConfig = field(default_factory=MultiPoseConfig)  # used by 'multi_pose_oracle' only


@dataclass
class RunResult:
    trial: Trial
    config: RunConfig
    calib: Calibration  # made from the tracked points
    estimates: pd.DataFrame  # one row per frame, see core/estimate.py
    results: list[PoseResult]  # per frame, including the bone frames the figures draw
    label: str  # shown on every figure and in run.json
    errors: dict[str, pd.DataFrame] = field(default_factory=dict)  # 'total', or estimation/tracking/total
    estimates_clean: pd.DataFrame | None = None
    marker_err_mm: tuple[np.ndarray, np.ndarray] | None = None  # tracked vs true tattoo, per frame (median, max)

    @property
    def summary(self) -> pd.DataFrame:
        return pd.concat({src: metrics.summary(e) for src, e in self.errors.items()}, axis=1)


def clean_points(trial: Trial, mode: str) -> dict:
    """True tattoo points for the estimation run: all of them, or only those the tracker saw."""
    pts = trial.truth.points
    if mode == 'all':
        return {f: dict(pts.get(f, {})) for f in trial.frames}
    if mode == 'seen':
        # true positions of only those tattoos the tracker reported in that frame
        return {f: {m: x for m, x in pts.get(f, {}).items() if m in trial.markers.get(f, {})} for f in trial.frames}
    raise ValueError(f"clean_points must be 'seen' or 'all', got {mode!r}")


def _estimate(points: dict, trial: Trial, calib: Calibration, config: EstimatorConfig):
    frames = trial.frames
    results = [estimate_frame(points.get(f, {}), trial.segment_map, calib, config) for f in frames]
    df = results_table(frames, results, trial.side)
    df.insert(1, 'time_s', [trial.time_s(f) for f in frames])
    return df, results


def run(trial: Trial, config: RunConfig = RunConfig(), calibration_trial: Trial | None = None) -> RunResult:
    """Calibrate (on calibration_trial if given, else on trial), estimate every frame of trial, and score it."""
    source = calibration_trial if calibration_trial is not None else trial
    if source.side != trial.side:
        raise ValueError(
            f'calibration trial {source.name!r} is a {source.side} knee, trial {trial.name!r} a {trial.side} one'
        )
    calibrate = CALIBRATIONS[config.calibration]
    calib = calibrate(source, source.markers, source.calib_snapshot, config)  # calibrate on the tracked points
    est, results = _estimate(trial.markers, trial, calib, config.estimator)
    label = trial.label(calib.label) + (f' · calibrated on {source.name}' if source is not trial else '')
    res = RunResult(trial=trial, config=config, calib=calib, estimates=est, results=results, label=label)
    t = trial.truth
    if t is None:
        return res
    T_true = t.T_FT[trial.frames]  # true pose of each estimated frame
    if t.points is None or source.truth is None or source.truth.points is None:
        res.errors = {'total': metrics.pose_errors(T_from_df(est), T_true, trial.side)}
        return res
    clean = clean_points(trial, config.clean_points)
    # same calibration and estimate again, on the true tattoo positions, to split the error
    calib_clean = calibrate(source, clean_points(source, config.clean_points), None, config)
    res.estimates_clean, _ = _estimate(clean, trial, calib_clean, config.estimator)
    res.errors = metrics.split_errors(T_from_df(res.estimates_clean), T_from_df(est), T_true, trial.side)
    res.marker_err_mm = metrics.marker_errors(trial.markers, t.points, trial.frames)
    return res


def _git(*args: str) -> subprocess.CompletedProcess | None:
    """Read-only git command in the repo; None if git cannot run."""
    try:
        return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None


def _git_commit() -> str | None:
    """Current commit of the repo; None outside git."""
    done = _git('rev-parse', '--short', 'HEAD')
    return (done.stdout.strip() or None) if done is not None else None


def _git_dirty() -> bool | None:
    """True if the work tree has changes git does not ignore (untracked files count); None outside git."""
    done = _git('status', '--porcelain')
    if done is None or done.returncode != 0:
        return None
    return bool(done.stdout.strip())


def config_hash(config: RunConfig) -> str:
    """sha1 of the config as JSON with sorted keys: equal settings give equal hashes across runs."""
    text = json.dumps(asdict(config), sort_keys=True, separators=(',', ':'))
    return hashlib.sha1(text.encode()).hexdigest()


def truth_table(trial: Trial) -> pd.DataFrame:
    """Per estimated frame: frame, the generator's commanded knee flexion in degrees (knee_deg, if the trial
    has it; the x axis of the figures) and the six true DOF of T_FT (degrees and mm)."""
    frames = trial.frames
    table = pd.DataFrame({'frame': frames})
    if trial.truth.knee_deg is not None:
        table['knee_deg'] = np.asarray(trial.truth.knee_deg, dtype=float)[frames]
    for key, values in knee_angles.decompose(trial.truth.T_FT[frames], trial.side).items():
        table[key] = values
    return table


def bone_frames(result: RunResult) -> dict[str, np.ndarray]:
    """Estimated bone frames per frame, NaN where the status is not OK (data/run_folder.py BONE_FRAMES)."""
    failed = np.full((4, 4), np.nan)
    B = {seg: np.array([r.B[seg] if r.status == 'OK' else failed for r in result.results]) for seg in SEGMENTS}
    return {'frame': np.asarray(result.trial.frames), 'B_F': B['FEMUR'], 'B_T': B['TIBIA']}


def write(result: RunResult, folder: str | Path, trial_folder: str | Path | None = None) -> Path:
    """Write the run folder (data/run_folder.py): tables, run.json, and the numbers the figures and viewers
    draw (diagnostics.npz: evaluation/diagnostics.py). The figures come from python -m knee_viz report <folder>.
    The data files of an earlier run in the same folder are deleted first."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files.remove_written_files(folder)
    c, trial = result.calib, result.trial
    meta = {
        'trial': trial.name,
        'trial_folder': str(Path(trial_folder).resolve()) if trial_folder else None,  # absolute: knee_viz reads it
        'trial_source': trial.source,
        'tattoos_per_segment': {seg: sum(s == seg for s, _ in trial.segment_map.values()) for seg in SEGMENTS},
        'created': datetime.now().astimezone().isoformat(timespec='seconds'),
        'git_commit': _git_commit(),
        'git_dirty': _git_dirty(),
        'label': result.label,
        'calibration': {
            'method': c.method,
            'frame_source': c.frame_source,
            'calib_frame': c.calib_frame,
            **(
                {
                    'mode': c.mode_name,
                    'poses': list(c.poses.labels),
                    'leave_one_out': {name: score.to_dict() for name, score in c.loo_scores.items()},
                }
                if isinstance(c, MultiPoseCalibration)
                else {}
            ),
        },
        'config': asdict(result.config),
        'config_hash': config_hash(result.config),
        'status': result.estimates['status'].value_counts().to_dict(),
    }
    (folder / files.RUN_JSON).write_text(json.dumps(meta, indent=1) + '\n')
    save_calibration(c, folder / files.CALIB)
    result.estimates.to_csv(folder / files.ESTIMATES, index=False)
    if result.estimates_clean is not None:
        result.estimates_clean.to_csv(folder / files.ESTIMATES_TRUE_POINTS, index=False)
    for src, e in result.errors.items():
        e.to_csv(folder / files.errors_file(src), index=False)
    if result.errors:
        result.summary.to_csv(folder / files.SUMMARY)
    if trial.truth is not None:
        truth_table(trial).to_csv(folder / files.TRUTH, index=False)
    if result.marker_err_mm is not None:
        median_mm, max_mm = result.marker_err_mm
        marker_errors = pd.DataFrame({'frame': trial.frames, 'median_mm': median_mm, 'max_mm': max_mm})
        marker_errors.to_csv(folder / files.MARKER_ERRORS, index=False)
    np.savez(folder / files.BONE_FRAMES, **bone_frames(result))
    np.savez(folder / files.DIAGNOSTICS, **diagnostics.compute(trial, c, result.results))
    return folder
