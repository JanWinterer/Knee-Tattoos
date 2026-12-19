"""How distances to the calibration poses become weights (used by the 'weighted' mode). One file per kernel.

    gaussian.py          w_k ~ exp(-0.5 (d_k / bandwidth)^2)
    inverse_distance.py  w_k ~ 1 / d_k^power

Interface:  name: str
            weights(distances (K,)) -> (K,) weights >= 0 that sum to 1

The bandwidth is in the units of the distance the kernel is used with (deg for flexion, mm for point
displacement, ...).
"""

from calibrated_kabsch.core.calibration.multi_pose.kernels.gaussian import GaussianKernel
from calibrated_kabsch.core.calibration.multi_pose.kernels.inverse_distance import InverseDistanceKernel

__all__ = ['GaussianKernel', 'InverseDistanceKernel']
