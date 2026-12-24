"""Reading and writing the marker and segment-map tables, and reading configs that extend another one.

Marker tables come from marker_tracking (columns defined in marker_tracking/marker_tracking/table.py). Both
markers_camera.csv (x_cam_m, y_cam_m, z_cam_m) and markers_world.csv (x_m, y_m, z_m) can be read.
marker_tracking writes a missed detection as zeros with valid = 0. Those rows are dropped when reading, so a
missing marker is simply absent.

segment_map.csv has the columns marker_id, segment (FEMUR, TIBIA or IGNORE) and admissible (1 or 0).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CAMERA_COLUMNS = [
    'frame',
    'time_s',
    'marker_id',
    'detected',
    'valid',
    'u_px',
    'v_px',
    'x_cam_m',
    'y_cam_m',
    'z_cam_m',
    'dist_m',
    'n_depth_px',
]
XYZ_FORMATS = (('x_cam_m', 'y_cam_m', 'z_cam_m'), ('x_m', 'y_m', 'z_m'))


def load_npz(path: str | Path) -> dict:
    """SKEL export as a plain dict of arrays (strings unwrapped)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: (z[k].item() if z[k].dtype.kind == 'U' and z[k].ndim == 0 else z[k]) for k in z.files}


def read_config(path: str | Path) -> dict:
    """The values of a JSON config. With "extends": "<name>", the values of <name>.json in the same folder hold
    unless the file gives its own; null takes a value away. It must give its own name and label, so no result carries
    another one's."""
    path, own, seen = Path(path), {}, []
    while True:
        if path.stem in seen:
            raise ValueError(f'"extends" goes in a circle: {" -> ".join([*seen, path.stem])}')
        seen.append(path.stem)
        values = json.loads(path.read_text())
        parent = values.pop('extends', None)
        if parent is not None and not {'name', 'label'} <= set(values):
            raise ValueError(f'{path.name} extends {parent}: it needs its own name and label')
        own = values | own
        if parent is None:
            return {key: value for key, value in own.items() if value is not None}
        path = path.with_name(f'{parent}.json')


def _read_valid_rows(path: str | Path) -> tuple[pd.DataFrame, tuple[str, str, str]]:
    df = pd.read_csv(path)
    cols = next((c for c in XYZ_FORMATS if set(c) <= set(df.columns)), None)
    if cols is None:
        raise ValueError(f'{path}: no x_cam_m/y_cam_m/z_cam_m or x_m/y_m/z_m columns')
    keep = df['valid'] == 1
    return df[keep], cols


def read_markers(path: str | Path) -> dict[int, dict[int, np.ndarray]]:
    """markers_camera.csv or markers_world.csv -> {frame: {marker_id: xyz (3,)}}. valid = 0 rows dropped."""
    df, cols = _read_valid_rows(path)
    xyz = df[list(cols)].to_numpy(dtype=float)
    # every frame gets an entry, also frames where nothing was detected
    out: dict[int, dict[int, np.ndarray]] = {int(f): {} for f in pd.read_csv(path, usecols=['frame'])['frame'].unique()}
    for f, mid, p in zip(df['frame'].to_numpy(), df['marker_id'].to_numpy(), xyz, strict=True):
        out[int(f)][int(mid)] = p
    return out


def read_times(path: str | Path) -> dict[int, float]:
    """frame -> time_s (from every row, valid or not)."""
    df = pd.read_csv(path, usecols=['frame', 'time_s']).drop_duplicates('frame')
    return dict(zip(df['frame'].astype(int), df['time_s'].astype(float), strict=True))


def write_markers(
    path: str | Path,
    points: dict[int, dict[int, np.ndarray]],
    fps: float,
    times: dict[int, float] | None = None,
    decimals: int = 6,
) -> None:
    """Write {frame: {id: xyz}} in the markers_camera.csv layout, one row per frame and marker id.

    A marker missing in a frame gets the tracker's 'not detected' row (zeros, valid = 0). Trials are saved
    with decimals=9 so that reading them back gives the same numbers.
    """
    ids = sorted({mid for pts in points.values() for mid in pts})
    rows = []
    for f in sorted(points):
        for mid in ids:
            p = points[f].get(mid)
            ok = p is not None and np.all(np.isfinite(p))
            x, y, z = (float(c) for c in p) if ok else (0.0, 0.0, 0.0)
            rows.append(
                [
                    f,
                    times[f] if times else f / fps,
                    mid,
                    int(ok),
                    int(ok),
                    0.0,
                    0.0,
                    x,
                    y,
                    z,
                    float(np.sqrt(x * x + y * y + z * z)),
                    0,
                ]
            )
    df = pd.DataFrame(rows, columns=CAMERA_COLUMNS)
    df.to_csv(path, index=False, float_format=f'%.{decimals}f')


def read_segment_map(path: str | Path) -> dict[int, tuple[str, bool]]:
    """segment_map.csv -> {marker_id: (segment, admissible)}."""
    df = pd.read_csv(path)
    return {
        int(m): (str(s).upper(), bool(int(a)))
        for m, s, a in zip(df['marker_id'], df['segment'], df['admissible'], strict=True)
    }


def write_segment_map(path: str | Path, mapping: dict[int, tuple[str, bool]]) -> None:
    """Write {marker_id: (segment, admissible)} as segment_map.csv."""
    rows = [(mid, seg, int(adm)) for mid, (seg, adm) in sorted(mapping.items())]
    pd.DataFrame(rows, columns=['marker_id', 'segment', 'admissible']).to_csv(path, index=False)
