"""Reweighting step: Huber weights. w = 1 for |u| <= c, w = c / |u| beyond (u: scaled residual).

Never 0, so no tattoo is dropped; a far tattoo still pulls, but only as hard as one at distance c would.
Like every residual-based weight, it also gives less weight to good tattoos on skin that deforms more than
the others, which moves the pose towards the remaining tattoos (better or worse, depending on which of them
follow the bone more closely).

Standard constant c = 1.345 (95 % efficiency for one-dimensional normal residuals scaled by their standard
deviation). Here u is a 3D distance scaled by the MAD of distances (../scale.py), so that efficiency
figure does not carry over exactly; the constant is an untuned starting value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HUBER_CONSTANT = 1.345


def huber_weights(scaled_residuals: np.ndarray, tuning_constant: float = HUBER_CONSTANT) -> np.ndarray:
    """Huber weights: 1 inside the constant, c / |u| outside.

    Args:
        scaled_residuals: (n,) residual / robust scale (unitless). Any shape works.
        tuning_constant: c.

    Returns:
        Weights in (0, 1], same shape as the input.
    """
    size = np.abs(np.asarray(scaled_residuals, dtype=float))
    weights = np.ones_like(size)
    outside = size > tuning_constant
    # beyond c the Huber loss grows linearly, which in a weighted least-squares fit is weight c / |u|
    weights[outside] = tuning_constant / size[outside]
    return weights


@dataclass(frozen=True)
class HuberWeights:
    """tuning_constant: c, in scaled-residual units."""

    tuning_constant: float = HUBER_CONSTANT
    name: str = 'huber'

    def weights(self, scaled_residuals: np.ndarray) -> np.ndarray:
        """(n,) Huber weights in (0, 1] for (n,) scaled residuals."""
        return huber_weights(scaled_residuals, self.tuning_constant)
