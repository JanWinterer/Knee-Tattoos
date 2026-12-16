"""Checks on the tracker itself, before any pose estimation.

detection_table compares the tracked tattoos of a rendered trial with the render's ground truth.
pair_distance_stats measures noise on a rigid scene: the distance between two markers should not change,
so its spread is noise.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.data.rendered import RENDER_DIR, TRACKED_DIR


def detection_table(folder: str | Path) -> pd.DataFrame:
    folder = Path(folder)
    gt = pd.read_csv(folder / RENDER_DIR / 'ground_truth.csv')
    trk = pd.read_csv(folder / TRACKED_DIR / 'markers_camera.csv')
    cam = json.loads((folder / RENDER_DIR / 'camera.json').read_text())
    size = float(json.loads((folder / RENDER_DIR / 'markers.json').read_text())['size_m'])
    d = gt.merge(
        trk[['frame', 'marker_id', 'valid', 'x_cam_m', 'y_cam_m', 'z_cam_m']],
        on=['frame', 'marker_id'],
        suffixes=('', '_trk'),
    )
    # angle between the tattoo's normal and the line of sight
    d['view_deg'] = np.degrees(np.arccos(np.clip(d['view_cos'], -1, 1)))
    d['size_px'] = cam['fx'] * size / d['z_cam_m']  # tattoo width in the image: focal length * size / depth
    err = (
        np.linalg.norm(
            d[['x_cam_m_trk', 'y_cam_m_trk', 'z_cam_m_trk']].to_numpy()
            - d[['x_cam_m', 'y_cam_m', 'z_cam_m']].to_numpy(),
            axis=1,
        )
        * 1000
    )
    d['err_mm'] = np.where(d['valid'] == 1, err, np.nan)
    return d


def pair_distance_stats(markers: dict[int, dict[int, np.ndarray]], min_frames: int = 30) -> pd.DataFrame:
    rows = []
    ids = sorted({i for fr in markers.values() for i in fr})
    for a, b in itertools.combinations(ids, 2):
        d = np.array([np.linalg.norm(fr[a] - fr[b]) for fr in markers.values() if a in fr and b in fr])
        if len(d) >= min_frames:
            rows.append(
                {'id_a': a, 'id_b': b, 'n_frames': len(d), 'median_mm': np.median(d) * 1000, 'sd_mm': d.std() * 1000}
            )
    return pd.DataFrame(rows)
