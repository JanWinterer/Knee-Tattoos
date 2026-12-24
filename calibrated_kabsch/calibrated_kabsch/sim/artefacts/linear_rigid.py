"""linear_rigid: the sta_field rigid slide, linear in the change of knee flexion and the three hip angles.

The baseline, kept for regression: with the generator of sta_field.component_generators(seed)['rigid'] it
gives exactly sta_field.rigid_component. Here the generator is the body's tissue stream. ASSUMED amplitudes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.sim.artefacts.base import SkinFamily, SkinMotion, blend_tree, check_range, slide_weights
from calibrated_kabsch.sim.sta_field import (
    draw_rigid_coefficients,
    joint_drivers_rad,
    linear_slides,
    slide_displacement,
)


@dataclass(frozen=True)
class Params:
    """rotation_deg_per_rad, translation_mm_per_rad: standard deviation of each coefficient, per rad of
    flexion or hip angle change (sta_field.STAConfig.rigid_*). tissue_link: scale by tissue thickness.
    population_consistency: share of the population pattern (base.py), 0 to 1."""

    rotation_deg_per_rad: float = 2.0
    translation_mm_per_rad: float = 5.0
    tissue_link: bool = False
    population_consistency: float = 0.0
    shared_slide: bool = False  # every tattoo site of a segment the same slide (base.slide_weights; E10 control)

    def __post_init__(self):
        check_range('rotation_deg_per_rad', self.rotation_deg_per_rad, 0.0)
        check_range('translation_mm_per_rad', self.translation_mm_per_rad, 0.0)
        check_range('population_consistency', self.population_consistency, 0.0, 1.0)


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
    return slide_displacement(motion.npz, slides, slide_weights(motion, params), motion.side)


def blend(own: dict, shared: dict, w_own: float, w_shared: float) -> dict:
    """w_own * own + w_shared * shared (population consistency, base.py)."""
    return blend_tree(own, shared, w_own, w_shared)


FAMILY = SkinFamily(
    'linear_rigid',
    Params,
    coefficients,
    displacement,
    drivers=('flexion', 'hip'),
    blend=blend,
    amplitudes=('rotation_deg_per_rad', 'translation_mm_per_rad'),
)
