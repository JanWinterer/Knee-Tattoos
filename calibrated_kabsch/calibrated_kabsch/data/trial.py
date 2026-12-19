"""Trial: one motion as 3D tattoo positions per frame, plus ground truth if there is one.

Every data source is converted to a Trial: synthetic motion, the demo scene, SKEL exports, Blender renders
tracked by marker_tracking, and real recordings. The estimator only receives markers and segment_map.

A saved trial folder holds trial.json, markers_camera.csv, segment_map.csv, truth.npz (if there is ground
truth) and calib_snapshot.csv (if the calibration positions were given directly).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core.segments import SegmentMap
from calibrated_kabsch.data import io

FORMAT_VERSION = 1


@dataclass
class Truth:
    T_FT: np.ndarray  # (frames,4,4) true tibia-in-femur pose
    B_F: np.ndarray  # (frames,4,4) true bone frames in the marker coordinates, NaN where unknown
    B_T: np.ndarray
    points: dict[int, dict[int, np.ndarray]] | None = None  # true tattoo positions, for the error split
    knee_deg: np.ndarray | None = None  # true flexion, the x axis of the plots


@dataclass
class Trial:
    name: str
    markers: dict[int, dict[int, np.ndarray]]  # {frame: {marker id: xyz in metres}}
    segment_map: SegmentMap
    side: str
    fps: float
    source: str  # where the points come from, e.g. 'SKEL male, right knee'
    notes: list[str] = field(default_factory=list)  # caveats, added to every label
    calib_frames: list[int] = field(default_factory=lambda: [0])  # still frames for the calibration
    calib_snapshot: dict[int, np.ndarray] | None = None  # calibration positions, if given directly
    truth: Truth | None = None
    landmarks: dict | None = None  # not used yet
    times: dict[int, float] | None = None  # seconds per frame; frame / fps if not given
    extras: dict = field(default_factory=dict)  # source-specific details, saved in trial.json
    # multi-pose calibration: one list of still frames per calibration pose (None: not set up for it)
    calib_poses: list[list[int]] | None = None

    @property
    def frames(self) -> list[int]:
        return sorted(self.markers)

    def time_s(self, frame: int) -> float:
        return self.times[frame] if self.times else frame / self.fps

    def label(self, calib_label: str) -> str:
        """Text shown on every output: calibration label, source and notes."""
        return ' · '.join([calib_label, self.source, *self.notes])


def _points_to_array(points: dict[int, dict[int, np.ndarray]], frames: list[int]) -> tuple[np.ndarray, np.ndarray]:
    ids = np.array(sorted({m for pts in points.values() for m in pts}), dtype=int)
    arr = np.full((max(frames) + 1, len(ids), 3), np.nan)
    for f, pts in points.items():
        for k, m in enumerate(ids):
            if m in pts:
                arr[f, k] = pts[m]
    return ids, arr


def save(trial: Trial, folder: str | Path) -> Path:
    """Write the trial folder (see module docstring). Returns the folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        'format_version': FORMAT_VERSION,
        'name': trial.name,
        'side': trial.side,
        'fps': trial.fps,
        'source': trial.source,
        'notes': trial.notes,
        'calib_frames': [int(f) for f in trial.calib_frames],
        'has_truth': trial.truth is not None,
        'landmarks': trial.landmarks,
        'extras': trial.extras,
        'calib_poses': [[int(f) for f in frames] for frames in trial.calib_poses] if trial.calib_poses else None,
    }
    (folder / 'trial.json').write_text(json.dumps(meta, indent=1) + '\n')
    io.write_markers(folder / 'markers_camera.csv', trial.markers, trial.fps, times=trial.times, decimals=9)
    io.write_segment_map(folder / 'segment_map.csv', trial.segment_map)
    if trial.truth is not None:
        t = trial.truth
        arrays = {'T_FT': t.T_FT, 'B_F': t.B_F, 'B_T': t.B_T}
        if t.knee_deg is not None:
            arrays['knee_deg'] = np.asarray(t.knee_deg, dtype=float)
        if t.points is not None:
            arrays['point_ids'], arrays['points'] = _points_to_array(t.points, trial.frames)
        np.savez_compressed(folder / 'truth.npz', **arrays)
    if trial.calib_snapshot is not None:
        pd.DataFrame(
            [(m, *p) for m, p in sorted(trial.calib_snapshot.items())], columns=['marker_id', 'x_m', 'y_m', 'z_m']
        ).to_csv(folder / 'calib_snapshot.csv', index=False, float_format='%.9f')
    return folder


def load(folder: str | Path) -> Trial:
    """Read a trial folder written by save()."""
    folder = Path(folder)
    meta = json.loads((folder / 'trial.json').read_text())
    markers = io.read_markers(folder / 'markers_camera.csv')
    times = io.read_times(folder / 'markers_camera.csv')
    truth = None
    if meta['has_truth']:
        with np.load(folder / 'truth.npz') as z:
            points = None
            if 'points' in z:
                ids, arr = z['point_ids'], z['points']
                points = {
                    f: {int(m): arr[f, k] for k, m in enumerate(ids) if np.all(np.isfinite(arr[f, k]))}
                    for f in range(len(arr))
                }
            truth = Truth(
                T_FT=z['T_FT'],
                B_F=z['B_F'],
                B_T=z['B_T'],
                points=points,
                knee_deg=z.get('knee_deg'),
            )
    snap = None
    if (folder / 'calib_snapshot.csv').exists():
        df = pd.read_csv(folder / 'calib_snapshot.csv')
        snap = {int(m): np.array([x, y, z]) for m, x, y, z in df[['marker_id', 'x_m', 'y_m', 'z_m']].to_numpy()}
    return Trial(
        name=meta['name'],
        markers=markers,
        segment_map=io.read_segment_map(folder / 'segment_map.csv'),
        side=meta['side'],
        fps=meta['fps'],
        source=meta['source'],
        notes=meta['notes'],
        calib_frames=meta['calib_frames'],
        calib_snapshot=snap,
        truth=truth,
        landmarks=meta.get('landmarks'),
        times=times,
        extras=meta.get('extras', {}),
        calib_poses=meta.get('calib_poses'),
    )
