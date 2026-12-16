"""Robust scale of a set of non-negative distances (tattoo residuals or distance changes), in mm.

The scale is 1.4826 * median(|values|): the median absolute deviation from zero (MAD), times the factor
that makes the MAD equal to the standard deviation for normally distributed values. Zero is the centre
because every value here is a distance whose ideal value is zero (a tattoo exactly where the rigid motion
puts it). Centring on the median of the values instead would measure only how much the distances differ
from each other, which for 3D distances is much smaller than the distances themselves, and the gates would
then reject good tattoos.

For 3D residual distances with normal noise of standard deviation sigma per axis, this scale is about
2.3 * sigma (the median 3D distance is about 1.54 * sigma). The gate factors and weight constants are
applied to this scale as it is; they are untuned starting values (see docs/ROBUST_FIT.md).

The median ignores up to half of the values, so a few outliers barely move the scale. A lower floor keeps
the scale from collapsing to zero on a near-perfect fit, where every tiny residual would otherwise look
like an outlier.
"""

from __future__ import annotations

import numpy as np

# median(|x|) of a standard normal variable is 0.6745; 1 / 0.6745 = 1.4826 turns the MAD into a standard
# deviation for normal data
MAD_TO_STANDARD_DEVIATION = 1.4826

# Default lower limit of every scale, mm. Untuned starting value, chosen near the camera noise measured on a
# real recording (sim/scenario.NOISE: 0.5 mm lateral and 1.5 mm depth per axis, about 1.7 mm in 3D).
SCALE_FLOOR_MM = 1.7


def robust_scale_mm(values_mm: np.ndarray, scale_floor_mm: float) -> float:
    """Robust scale of non-negative values: max(1.4826 * median(|values|), scale_floor_mm).

    Args:
        values_mm: (n,) distances in mm, for example residual norms. n >= 1.
        scale_floor_mm: lower limit of the result, mm. Must be > 0.

    Returns:
        The scale in mm, never below scale_floor_mm.
    """
    values_mm = np.asarray(values_mm, dtype=float)
    if values_mm.size == 0:
        raise ValueError('robust_scale_mm needs at least one value.')
    median_absolute_deviation_mm = float(np.median(np.abs(values_mm)))
    return max(MAD_TO_STANDARD_DEVIATION * median_absolute_deviation_mm, float(scale_floor_mm))
