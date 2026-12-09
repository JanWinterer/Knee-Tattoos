"""Corrupt perfect marker positions the way a tracker might: camera noise with rare outliers, and gross
outliers (a tattoo far from where it really is).

Both functions also return which (frame, marker id) pairs got an outlier, so a test or a figure can check
whether the estimator found them. The camera noise numbers come from sim/scenario.NOISE (measured on a
real recording); which axis is the depth axis is assumed. Gross outlier fraction and distance are test
settings chosen by the caller, not measurements.
"""
from __future__ import annotations

import numpy as np

from calibrated_kabsch.sim.scenario import NOISE

Markers = dict[int, dict[int, np.ndarray]]


def add_camera_noise(markers: Markers, seed: int, depth_axis: int = 2,
                     noise: dict = NOISE) -> tuple[Markers, set[tuple[int, int]]]:
    """Gaussian noise on every marker in every frame, plus rare outliers along the depth axis.

    Args:
        markers: {frame: {id: (3,) metres}}.
        seed: random seed.
        depth_axis: 0, 1 or 2, the coordinate axis taken as the camera's depth (assumed by the caller).
        noise: sigma_xy_mm (the two other axes), sigma_z_mm (depth axis), outlier_rate, outlier_mm.

    Returns:
        (new markers dict, set of (frame, id) that got a depth outlier).
    """
    rng = np.random.default_rng(seed)
    sigma_m = np.full(3, noise['sigma_xy_mm']) / 1000.0
    sigma_m[depth_axis] = noise['sigma_z_mm'] / 1000.0
    noisy, outliers = {}, set()
    for frame in sorted(markers):
        noisy[frame] = {}
        for marker_id in sorted(markers[frame]):
            error_m = rng.normal(size=3) * sigma_m
            if rng.random() < noise['outlier_rate']:
                error_m[depth_axis] += rng.choice([-1.0, 1.0]) * noise['outlier_mm'] / 1000.0  # rare depth outlier
                outliers.add((frame, marker_id))
            noisy[frame][marker_id] = markers[frame][marker_id] + error_m
    return noisy, outliers


def add_gross_outliers(markers: Markers, segment_map: dict, fraction: float, distance_mm: float, seed: int,
                       skip_frames: list[int]) -> tuple[Markers, set[tuple[int, int]]]:
    """In a fraction of the frames, move one or two tattoos per segment by distance_mm in a random direction.

    Args:
        markers: {frame: {id: (3,) metres}}.
        segment_map: id -> (segment, admissible).
        fraction: share of frames that get outliers (test setting).
        distance_mm: how far each chosen tattoo is moved (test setting).
        seed: random seed.
        skip_frames: frames never touched, for example the calibration frames.

    Returns:
        (new markers dict, set of (frame, id) that were moved).
    """
    rng = np.random.default_rng(seed)
    candidates = [frame for frame in sorted(markers) if frame not in skip_frames]
    n_frames = int(round(fraction * len(candidates)))
    chosen_frames = sorted(rng.choice(candidates, size=n_frames, replace=False).tolist())
    out = {frame: dict(points) for frame, points in markers.items()}
    moved = set()
    for frame in chosen_frames:
        for segment in ('FEMUR', 'TIBIA'):
            ids = sorted(m for m in out[frame] if segment_map.get(m, ('IGNORE', False))[0] == segment)
            for marker_id in rng.choice(ids, size=rng.integers(1, 3), replace=False):  # one or two tattoos
                direction = rng.normal(size=3)
                direction /= np.linalg.norm(direction)  # random unit vector
                out[frame][int(marker_id)] = out[frame][int(marker_id)] + direction * distance_mm / 1000.0
                moved.add((int(frame), int(marker_id)))
    return out, moved
