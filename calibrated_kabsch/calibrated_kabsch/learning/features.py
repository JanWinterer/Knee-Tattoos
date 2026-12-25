"""Features of the correction, from the Kabsch bone poses: the first-pass knee flexion, and for a correction that knows the
hip its flexion too (core/correction/hip.py)."""

from __future__ import annotations

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import inv_T


def first_pass_flexion(K: dict[str, np.ndarray], side: str) -> np.ndarray:
    """(P,) flexion in deg of the plain Kabsch knee pose inv(K_femur) @ K_tibia; NaN where a pose is NaN."""
    return knee_angles.decompose(inv_T(K['FEMUR']) @ K['TIBIA'], side)['flexion_deg']
