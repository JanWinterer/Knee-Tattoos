"""Reweighting step: weight 0 for tattoos too far from where the fitted rigid motion puts them, 1 otherwise.

It runs in every iteration of the reweighting loop, on the residuals of the latest fit, so a tattoo dropped
by a poor early fit can come back once the fit improves.

Strength: a clear per-tattoo distance in mm, sharper with each refit.
Weakness: the first fit still contains the bad tattoo, is pulled towards it, hides part of its error and
spreads it onto the good tattoos, more so with few tattoos. It sees only the residual, so a rigid slide of
the whole cluster over the bone is invisible to it.

The factor is an untuned starting value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResidualGate:
    """factor: a tattoo is dropped when its residual is above factor * robust scale."""

    factor: float = 3.0
    name: str = 'residual_gate'

    def weights(self, scaled_residuals: np.ndarray) -> np.ndarray:
        """1.0 for tattoos with scaled residual <= factor, 0.0 for the others.

        Args:
            scaled_residuals: (n,) residual / robust scale (unitless).

        Returns:
            (n,) weights, each 0.0 or 1.0.
        """
        return (np.abs(np.asarray(scaled_residuals, dtype=float)) <= self.factor).astype(float)
