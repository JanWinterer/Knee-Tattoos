"""Features of the correction. The first-pass flexion only, from the Kabsch bone poses.
Candidates for more: the femur rotation change (a hip proxy) and the body anthropometrics."""

from __future__ import annotations

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import inv_T


def first_pass_flexion(K: dict[str, np.ndarray], side: str) -> np.ndarray:
    """(P,) flexion in deg of the plain Kabsch knee pose inv(K_femur) @ K_tibia; NaN where a pose is NaN."""
    return knee_angles.decompose(inv_T(K['FEMUR']) @ K['TIBIA'], side)['flexion_deg']
