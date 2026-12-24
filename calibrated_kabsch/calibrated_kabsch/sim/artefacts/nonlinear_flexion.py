"""nonlinear_flexion: a rigid slide of each segment's skin that saturates with knee flexion.

slide(theta) = c * s * tanh(theta / s), theta the change of flexion since pose 0 (rad): the slope at pose 0
is the coefficient c, the slide levels off at c * s. Per body and segment the tissue stream draws c (a
rotation vector and a translation, normal) and the saturation angle s (uniform). Unlike linear_rigid it
is not linear in the angles, so the interp calibration mode cannot match it exactly. ASSUMED amplitudes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.sim.artefacts.base import (
    SkinFamily,
    SkinMotion,
    blend_tree,
    check_range,
    slide_weights,
    slides_from_vectors,
)
from calibrated_kabsch.sim.sta_field import SEGMENTS, joint_drivers_rad, slide_displacement


@dataclass(frozen=True)
class Params:
    """rotation_deg_per_rad, translation_mm_per_rad: standard deviation of the initial slope per axis.
    saturation_min_deg, saturation_max_deg: range of the saturation angle s. tissue_link: see base.
    population_consistency: share of the population pattern (base.py), 0 to 1."""

    rotation_deg_per_rad: float = 4.0
    translation_mm_per_rad: float = 10.0
    saturation_min_deg: float = 20.0
    saturation_max_deg: float = 60.0
    tissue_link: bool = False
    population_consistency: float = 0.0
    shared_slide: bool = False  # every tattoo site of a segment the same slide (base.slide_weights; E10 control)

    def __post_init__(self):
        check_range('rotation_deg_per_rad', self.rotation_deg_per_rad, 0.0)
        check_range('translation_mm_per_rad', self.translation_mm_per_rad, 0.0)
        check_range('saturation_min_deg', self.saturation_min_deg, 1.0, self.saturation_max_deg)
        check_range('population_consistency', self.population_consistency, 0.0, 1.0)


def coefficients(params: Params, rng: np.random.Generator) -> dict:
    """segment -> {'rotation' (3,) rad/rad, 'translation' (3,) m/rad, 'saturation_rad' float}."""
    out = {}
    for segment in SEGMENTS:
        rotation = rng.normal(size=3) * np.radians(params.rotation_deg_per_rad)
        translation = rng.normal(size=3) * params.translation_mm_per_rad / 1000.0
        saturation = np.radians(rng.uniform(params.saturation_min_deg, params.saturation_max_deg))
        out[segment] = {'rotation': rotation, 'translation': translation, 'saturation_rad': float(saturation)}
    return out


def saturating(theta_rad: np.ndarray, saturation_rad: float) -> np.ndarray:
    """s * tanh(theta / s): slope 1 at 0, levels off at +-s."""
    return saturation_rad * np.tanh(theta_rad / saturation_rad)


def displacement(motion: SkinMotion, params: Params, coefficients: dict, scale: dict[str, float]) -> np.ndarray:
    """(P, V, 3) metres; exactly 0 at pose 0."""
    flexion = joint_drivers_rad(motion.table)[:, 0]
    slides = {}
    for segment, c in coefficients.items():
        size = saturating(flexion, c['saturation_rad'])[:, None] * scale[segment]
        slides[segment] = slides_from_vectors(size * c['rotation'], size * c['translation'])
    return slide_displacement(motion.npz, slides, slide_weights(motion, params), motion.side)


def blend(own: dict, shared: dict, w_own: float, w_shared: float) -> dict:
    """w_own * own + w_shared * shared (population consistency, base.py). saturation_rad stays the body's own."""
    return blend_tree(own, shared, w_own, w_shared, keep=('saturation_rad',))


FAMILY = SkinFamily(
    'nonlinear_flexion',
    Params,
    coefficients,
    displacement,
    drivers=('flexion',),
    blend=blend,
    amplitudes=('rotation_deg_per_rad', 'translation_mm_per_rad'),
)
