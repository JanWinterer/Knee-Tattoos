"""Reweighting step: Tukey bisquare weights. w = (1 - (u / c)^2)^2 for |u| < c, w = 0 beyond (u: scaled
residual).

Far tattoos get exactly 0 and drop out. Every tattoo with a non-zero residual gets a weight below 1, so
good tattoos on skin that deforms more than the others count less, which moves the pose towards the
remaining tattoos (better or worse, depending on which of them follow the bone more closely).

Standard constant c = 4.685 (95 % efficiency for one-dimensional normal residuals scaled by their standard
deviation). Here u is a 3D distance scaled by the MAD of distances (../scale.py), so that efficiency
figure does not carry over exactly; the constant is an untuned starting value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TUKEY_CONSTANT = 4.685


def tukey_weights(scaled_residuals: np.ndarray, tuning_constant: float = TUKEY_CONSTANT) -> np.ndarray:
    """Tukey bisquare weights: (1 - (u / c)^2)^2 inside the constant, 0 outside.

    Args:
        scaled_residuals: (n,) residual / robust scale (unitless). Any shape works.
        tuning_constant: c.

    Returns:
        Weights in [0, 1], same shape as the input.
    """
    size = np.abs(np.asarray(scaled_residuals, dtype=float))
    weights = np.zeros_like(size)
    inside = size < tuning_constant
    # the weight falls smoothly from 1 at u = 0 to 0 at u = c, and stays 0 beyond
    weights[inside] = (1.0 - (size[inside] / tuning_constant) ** 2) ** 2
    return weights


@dataclass(frozen=True)
class TukeyWeights:
    """tuning_constant: c, in scaled-residual units."""

    tuning_constant: float = TUKEY_CONSTANT
    name: str = 'tukey'

    def weights(self, scaled_residuals: np.ndarray) -> np.ndarray:
        """(n,) Tukey weights in [0, 1] for (n,) scaled residuals."""
        return tukey_weights(scaled_residuals, self.tuning_constant)
