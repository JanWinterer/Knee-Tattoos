"""One run of the estimator on a Trial, and the files it writes.

run() calibrates on the tracked points and estimates every frame. If the trial has ground truth, it also
computes the errors. If it has the true tattoo positions as well, it repeats the estimate on those, which
splits the error into an estimation part (the method) and a tracking part (the camera).

clean_points chooses which true positions that second estimate uses: 'seen' takes only the tattoos the
tracker reported in each frame, 'all' takes every tattoo.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core.calibration import Calibration, calibrate_oracle, median_snapshot
from calibrated_kabsch.core.calibration import save as save_calibration
from calibrated_kabsch.core.estimate import EstimatorConfig, PoseResult, estimate_frame, results_table, T_from_df
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.evaluation import metrics
from calibrated_kabsch.paths import REPO


def oracle_from_trial(trial: Trial, points: dict, snapshot: dict | None = None) -> Calibration:
    """P0 from the snapshot (by default the median over trial.calib_frames), B0 from the true bone frames
    at the first calibration frame."""
    if trial.truth is None:
        raise ValueError(f'oracle calibration needs truth; trial {trial.name!r} has none')
    f0 = trial.calib_frames[0]
    snap = snapshot if snapshot is not None else median_snapshot(points, trial.calib_frames)
    return calibrate_oracle(snap, trial.segment_map, trial.truth.B_F[f0], trial.truth.B_T[f0], trial.side, f0)


CALIBRATIONS = {'oracle': oracle_from_trial}


@dataclass(frozen=True)
class RunConfig:
    calibration: str = 'oracle'
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)
    clean_points: str = 'seen'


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


def run(trial: Trial, config: RunConfig = RunConfig()) -> RunResult:
    calibrate = CALIBRATIONS[config.calibration]
    calib = calibrate(trial, trial.markers, trial.calib_snapshot)  # calibrate on the tracked points
    est, results = _estimate(trial.markers, trial, calib, config.estimator)
    res = RunResult(trial=trial, config=config, calib=calib, estimates=est, results=results,
                    label=trial.label(calib.label))
    t = trial.truth
    if t is None:
        return res
    T_true = t.T_FT[trial.frames]  # true pose of each estimated frame
    if t.points is None:
        res.errors = {'total': metrics.pose_errors(T_from_df(est), T_true, trial.side)}
        return res
    clean = clean_points(trial, config.clean_points)
    # same calibration and estimate again, on the true tattoo positions, to split the error
    calib_clean = calibrate(trial, clean, None)
    res.estimates_clean, _ = _estimate(clean, trial, calib_clean, config.estimator)
    res.errors = metrics.split_errors(T_from_df(res.estimates_clean), T_from_df(est), T_true, trial.side)
    res.marker_err_mm = metrics.marker_errors(trial.markers, t.points, trial.frames)
    return res


def _git_commit() -> str | None:
    """Current commit of the repo, read-only; None outside git."""
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def write(result: RunResult, folder: str | Path, trial_folder: str | Path | None = None) -> Path:
    """Write the run's tables and run.json. The figures are written by report/."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    c = result.calib
    meta = {'trial': result.trial.name, 'trial_folder': str(trial_folder) if trial_folder else None,
            'created': datetime.now().astimezone().isoformat(timespec='seconds'), 'git_commit': _git_commit(),
            'label': result.label,
            'calibration': {'method': c.method, 'frame_source': c.frame_source, 'calib_frame': c.calib_frame},
            'config': asdict(result.config),
            'status': result.estimates['status'].value_counts().to_dict()}
    (folder / 'run.json').write_text(json.dumps(meta, indent=1) + '\n')
    save_calibration(c, folder / 'calib.json')
    result.estimates.to_csv(folder / 'estimates.csv', index=False)
    if result.estimates_clean is not None:
        result.estimates_clean.to_csv(folder / 'estimates_true_points.csv', index=False)
    for src, e in result.errors.items():
        e.to_csv(folder / f'errors_{src}.csv', index=False)
    if result.errors:
        result.summary.to_csv(folder / 'summary.csv')
    return folder
