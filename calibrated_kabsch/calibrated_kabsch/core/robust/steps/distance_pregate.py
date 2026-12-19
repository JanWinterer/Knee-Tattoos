"""Before-fit step: drop tattoos whose distances to the other tattoos of the segment changed too much.

The distance between two tattoos does not depend on where the segment is or how it is turned, so no fit is
needed: compare each distance now with the same distance in the calibration snapshot P0.

A tattoo that slid, sits on a skin fold, or was given the wrong id changes its distance to every other
tattoo. A good tattoo changes only its distance to the bad one. So for each tattoo take the median of the
changes of its distances to all others (Δd): small for good tattoos, large for a bad one. Tattoos with
Δd above factor * scale are dropped, where scale = max(1.4826 * median(Δd), scale floor) (../scale.py).

Strength: a bad tattoo is removed before it can pull a fit towards itself.
Weaknesses:
- With 3 or 4 tattoos a single bad one changes a large share of all distances (2 of 3 with three tattoos),
  so it is hard to tell which tattoo moved. With 3 tattoos it cannot tell at all.
- It only sees the part of a displacement along the directions to the other tattoos. A tattoo that moves
  across the cluster (for example straight out of the skin) changes its distances only a little.
- When all tattoos deform a lot (large non-rigid skin motion), the scale and so the threshold grow with
  them, and a gross outlier of the same size passes.
- A rigid slide of the whole cluster over the bone changes no distance and is invisible to it.

The factor and the scale floor are untuned starting values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.robust.scale import SCALE_FLOOR_MM, robust_scale_mm


def pairwise_distances_m(points: np.ndarray) -> np.ndarray:
    """Distance between every pair of points.

    Args:
        points: (n, 3) positions in metres.

    Returns:
        (n, n) distances in metres; entry [i, j] is the distance from point i to point j.
    """
    points = np.asarray(points, dtype=float)
    # (n, 1, 3) - (1, n, 3) broadcasts to (n, n, 3): the vector from every point j to every point i
    differences = points[:, None, :] - points[None, :, :]
    return np.linalg.norm(differences, axis=2)


def median_distance_changes_mm(calibration_points: np.ndarray, current_points: np.ndarray) -> np.ndarray:
    """Δd of each tattoo: the median over all other tattoos of |distance now - distance at calibration|.

    Args:
        calibration_points: (n, 3) positions in P0, metres.
        current_points: (n, 3) the same tattoos now, metres. Row i of both is the same tattoo.

    Returns:
        (n,) Δd per tattoo, mm. Zero for every tattoo when n < 2.
    """
    n = len(calibration_points)
    if n < 2:
        return np.zeros(n)
    changes_mm = np.abs(pairwise_distances_m(current_points) - pairwise_distances_m(calibration_points)) * 1000.0
    median_changes_mm = np.empty(n)
    for i in range(n):
        others = np.arange(n) != i  # leave out the distance of a tattoo to itself (always 0)
        median_changes_mm[i] = np.median(changes_mm[i, others])
    return median_changes_mm


@dataclass(frozen=True)
class DistancePregate:
    """factor: a tattoo is dropped when its Δd is above factor * scale.
    scale_floor_mm: lower limit of the scale, mm."""

    factor: float = 3.0
    scale_floor_mm: float = SCALE_FLOOR_MM
    name: str = 'distance_pregate'

    def threshold_mm(self, median_changes_mm: np.ndarray) -> float:
        """Δd above which a tattoo is dropped, mm, for the given (n,) Δd values (n >= 1)."""
        return self.factor * robust_scale_mm(median_changes_mm, self.scale_floor_mm)

    def keep(self, calibration_points: np.ndarray, current_points: np.ndarray) -> np.ndarray:
        """Which tattoos pass.

        Args:
            calibration_points: (n, 3) positions in P0, metres.
            current_points: (n, 3) the same tattoos now, metres. Row i of both is the same tattoo.

        Returns:
            (n,) bool, True for tattoos kept. All True when n < 2.
        """
        median_changes_mm = median_distance_changes_mm(calibration_points, current_points)
        if len(median_changes_mm) < 2:
            return np.ones(len(median_changes_mm), dtype=bool)
        return median_changes_mm <= self.threshold_mm(median_changes_mm)
