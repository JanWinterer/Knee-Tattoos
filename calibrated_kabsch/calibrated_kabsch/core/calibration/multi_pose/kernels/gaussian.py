"""Gaussian kernel: w_k proportional to exp(-0.5 (d_k / bandwidth)^2), normalised to sum 1.

Smooth: a pose at distance 0 gets the largest weight, and weights fall off over about one bandwidth. A
very small bandwidth puts all weight on the closest pose (the 'nearest' mode); a very large one gives every
pose the same weight (the 'avg' mode).

The exponent is shifted by the smallest distance before exp(), which changes nothing after normalising but
keeps the weights from all underflowing to 0 when every pose is far away compared with the bandwidth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GaussianKernel:
    """bandwidth: > 0, in the units of the distance used."""

    bandwidth: float
    name: str = 'gaussian'

    def __post_init__(self) -> None:
        if not isinstance(self.bandwidth, (int, float)) or isinstance(self.bandwidth, bool) or self.bandwidth <= 0:
            raise ValueError(f'gaussian kernel bandwidth must be a number above 0, got {self.bandwidth!r}.')

    def weights(self, distances: np.ndarray) -> np.ndarray:
        """(K,) weights summing to 1 for (K,) distances >= 0."""
        scaled_squared = (np.asarray(distances, dtype=float) / self.bandwidth) ** 2
        unnormalised = np.exp(-0.5 * (scaled_squared - scaled_squared.min()))  # the closest pose gets exp(0) = 1
        return unnormalised / unnormalised.sum()
