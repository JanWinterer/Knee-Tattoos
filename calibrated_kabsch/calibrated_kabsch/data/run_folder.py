"""The files of a run folder, and a reader for them.

pipeline.write writes a run folder. The figures (knee_viz) read it back with read(), so they need neither
the Trial nor the RunResult in memory.

    run.json                    format_version, settings, date, git commit, label, trial_folder,
                                trial_source, tattoos_per_segment (tattoos of each bone in the segment map)
    calib.json                  the calibration (metres)
    estimates.csv               one row per frame (core/estimate.py results_table, plus time_s)
    estimates_true_points.csv   the same estimate on the true tattoo positions (error split only)
    errors_<source>.csv         estimate minus truth per DOF: total, or estimation, tracking and total
    summary.csv                 |error| statistics per source
    truth.csv                   frame, knee_deg (if the trial has it) and the six true DOF (trials with truth)
    marker_errors.csv           frame, median_mm, max_mm: tracked vs true tattoo (error split only)
    bone_frames.npz             frame (n,), B_F and B_T (n, 4, 4): estimated bone frames in the tracker
                                frame, metres, NaN where the frame's status is not OK
    diagnostics.npz             per-tattoo diagnostics of the fit (evaluation/diagnostics.py), what the
                                viewers draw

Format versions (run.json 'format_version'). A reader refuses a newer format, so a changed layout is never
read as the old one:
    1   these files. Run folders from M2 to M3b have them without the number and are read as format 1;
        earlier ones (no trial_source in run.json) are refused.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RUN_JSON = 'run.json'
CALIB = 'calib.json'
ESTIMATES = 'estimates.csv'
ESTIMATES_TRUE_POINTS = 'estimates_true_points.csv'
SUMMARY = 'summary.csv'
TRUTH = 'truth.csv'
MARKER_ERRORS = 'marker_errors.csv'
BONE_FRAMES = 'bone_frames.npz'
DIAGNOSTICS = 'diagnostics.npz'
ERRORS_PREFIX = 'errors_'
FORMAT_VERSION = 1


def errors_file(source: str) -> str:
    """File name of one error table: 'total', 'estimation' or 'tracking'."""
    return f'{ERRORS_PREFIX}{source}.csv'


def remove_written_files(folder: Path) -> None:
    """Delete the files an earlier pipeline.write left in folder, so a table the next run does not write is
    absent rather than stale (read() takes an absent table as 'none'). Figures and other files stay."""
    names = [RUN_JSON, CALIB, ESTIMATES, ESTIMATES_TRUE_POINTS, SUMMARY, TRUTH, MARKER_ERRORS, BONE_FRAMES]
    for path in [folder / name for name in [*names, DIAGNOSTICS]] + sorted(folder.glob(f'{ERRORS_PREFIX}*.csv')):
        path.unlink(missing_ok=True)


def _csv(path: Path) -> pd.DataFrame:
    # round_trip: the floats come back exactly as pandas wrote them
    return pd.read_csv(path, float_precision='round_trip')


def _optional_csv(path: Path) -> pd.DataFrame | None:
    return _csv(path) if path.exists() else None


@dataclass
class RunFolder:
    path: Path
    meta: dict  # run.json
    calib: dict  # calib.json as plain JSON values
    estimates: pd.DataFrame
    errors: dict[str, pd.DataFrame]  # source -> table; empty without truth
    truth: pd.DataFrame | None  # None without truth
    marker_errors: pd.DataFrame | None  # None without the error split
    format_version: int  # run.json format_version; 1 for an unnumbered folder from M2 to M3b


def read(folder: str | Path) -> RunFolder:
    """Read the tables of a run folder written by pipeline.write. Missing optional files give None or {}.
    Refuses a folder from before M2 and one of a newer format than FORMAT_VERSION."""
    folder = Path(folder)
    if not (folder / RUN_JSON).exists():
        raise FileNotFoundError(f'no {RUN_JSON} in {folder}: not a run folder')
    meta = json.loads((folder / RUN_JSON).read_text())
    version = meta.get('format_version')
    if version is None:
        if 'trial_source' not in meta:
            # written before truth.csv and the other figure inputs existed: missing tables would look like no truth
            raise ValueError(f'{folder} is an older run folder without the figure inputs; run the trial again')
        version = 1  # M2 to M3b wrote format 1 without the number
    if version > FORMAT_VERSION:
        raise ValueError(
            f'{folder}: run folder format {version}, this code reads up to {FORMAT_VERSION}; update calibrated_kabsch'
        )
    errors = {
        path.stem.removeprefix(ERRORS_PREFIX): _csv(path) for path in sorted(folder.glob(f'{ERRORS_PREFIX}*.csv'))
    }
    return RunFolder(
        path=folder,
        meta=meta,
        calib=json.loads((folder / CALIB).read_text()),
        estimates=_csv(folder / ESTIMATES),
        errors=errors,
        truth=_optional_csv(folder / TRUTH),
        marker_errors=_optional_csv(folder / MARKER_ERRORS),
        format_version=version,
    )


def read_bone_frames(folder: str | Path) -> dict[str, np.ndarray]:
    """The estimated bone frames: {'frame': (n,), 'B_F': (n, 4, 4), 'B_T': (n, 4, 4)}, metres."""
    with np.load(Path(folder) / BONE_FRAMES) as z:
        return {key: z[key] for key in ('frame', 'B_F', 'B_T')}


def read_diagnostics(folder: str | Path) -> dict[str, np.ndarray]:
    """The arrays of diagnostics.npz (keys in evaluation/diagnostics.py)."""
    path = Path(folder) / DIAGNOSTICS
    if not path.exists():
        raise FileNotFoundError(
            f'no {DIAGNOSTICS} in {folder}: written before M3 or not a run folder; run the trial again'
        )
    with np.load(path) as z:
        return {key: z[key] for key in z.files}
