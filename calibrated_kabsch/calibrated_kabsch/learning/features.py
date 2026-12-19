"""Features of the correction (MASTER_PLAN 4.1). M8b: the first-pass flexion only, from the Kabsch bone poses.
M9 adds the femur rotation change (hip proxy), the body anthropometrics and the oracle variant."""

from __future__ import annotations

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import inv_T


def first_pass_flexion(K: dict[str, np.ndarray], side: str) -> np.ndarray:
    """(P,) flexion in deg of the plain Kabsch knee pose inv(K_femur) @ K_tibia; NaN where a pose is NaN."""
    return knee_angles.decompose(inv_T(K['FEMUR']) @ K['TIBIA'], side)['flexion_deg']
