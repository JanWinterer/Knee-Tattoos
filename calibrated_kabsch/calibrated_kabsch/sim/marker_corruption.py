"""Camera noise on perfect marker positions, as a tracker might add it: Gaussian noise with rare depth outliers.

It also returns which (frame, marker id) pairs got an outlier, so a test or a figure can check whether the estimator
found them. The noise numbers come from sim/scenario.NOISE (measured on a real recording); which axis is the depth axis
is assumed. Gross outliers: data/outliers.py.
"""

from __future__ import annotations

import numpy as np

from calibrated_kabsch.data.outliers import Markers
from calibrated_kabsch.sim.scenario import NOISE


def add_camera_noise(
    markers: Markers, seed: int, depth_axis: int = 2, noise: dict = NOISE
) -> tuple[Markers, set[tuple[int, int]]]:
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
