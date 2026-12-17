"""linear_rigid: the sta_field rigid slide, linear in the change of knee flexion and the three hip angles.

The baseline, kept for regression: with the generator of sta_field.component_generators(seed)['rigid'] it
gives exactly sta_field.rigid_component. Here the generator is the body's tissue stream. ASSUMED amplitudes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.sim.artefacts.base import SkinFamily, SkinMotion, check_range, skin_weights
from calibrated_kabsch.sim.sta_field import (
    draw_rigid_coefficients,
    joint_drivers_rad,
    linear_slides,
    slide_displacement,
)


@dataclass(frozen=True)
class Params:
    """rotation_deg_per_rad, translation_mm_per_rad: standard deviation of each coefficient, per rad of
    flexion or hip angle change (sta_field.STAConfig.rigid_*). tissue_link: scale by tissue thickness."""

    rotation_deg_per_rad: float = 2.0
    translation_mm_per_rad: float = 5.0
    tissue_link: bool = False

    def __post_init__(self):
        check_range('rotation_deg_per_rad', self.rotation_deg_per_rad, 0.0)
        check_range('translation_mm_per_rad', self.translation_mm_per_rad, 0.0)


def coefficients(params: Params, rng: np.random.Generator) -> dict:
    """segment -> (rotation (3, 4) rad/rad, translation (3, 4) m/rad), as sta_field.rigid_coefficients."""
    return draw_rigid_coefficients(rng, params.rotation_deg_per_rad, params.translation_mm_per_rad)


def displacement(motion: SkinMotion, params: Params, coefficients: dict, scale: dict[str, float]) -> np.ndarray:
    """(P, V, 3) metres; exactly 0 at pose 0."""
    scaled = {
        segment: (rotation * scale[segment], translation * scale[segment])
        for segment, (rotation, translation) in coefficients.items()
    }
    slides = linear_slides(scaled, joint_drivers_rad(motion.table))
    return slide_displacement(motion.npz, slides, skin_weights(motion), motion.side)


FAMILY = SkinFamily('linear_rigid', Params, coefficients, displacement, drivers=('flexion', 'hip'))
