"""Inverse-distance kernel (Shepard weighting): w_k proportional to 1 / d_k^power, normalised to sum 1.

At distance 0 the weight would be infinite: then the pose (or poses) at distance 0 share all the weight.
A large power puts almost all weight on the closest pose; power 0 gives every pose the same weight. Unlike
the Gaussian kernel it has no length scale, so it behaves the same whatever the units of the distance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# distances at or below this count as 0 (same units as the distance)
ZERO_DISTANCE = 1e-12


@dataclass(frozen=True)
class InverseDistanceKernel:
    """power: >= 0."""

    power: float = 2.0
    name: str = 'inverse_distance'

    def __post_init__(self) -> None:
        if not isinstance(self.power, (int, float)) or isinstance(self.power, bool) or self.power < 0:
            raise ValueError(f'inverse_distance kernel power must be a number of 0 or more, got {self.power!r}.')

    def weights(self, distances: np.ndarray) -> np.ndarray:
        """(K,) weights summing to 1 for (K,) distances >= 0."""
        distances = np.asarray(distances, dtype=float)
        at_zero = distances <= ZERO_DISTANCE
        if at_zero.any():  # a pose exactly here: it alone decides (shared if several)
            return at_zero / at_zero.sum()
        # divide by the smallest distance first so large powers do not overflow; changes nothing after normalising
        unnormalised = (distances.min() / distances) ** self.power
        return unnormalised / unnormalised.sum()
