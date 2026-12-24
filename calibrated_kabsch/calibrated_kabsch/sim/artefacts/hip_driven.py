"""hip_driven: a rigid slide driven by the change of the three hip angles only, mostly on the thigh.

The slide is linear in the hip angle change (hip flexion, adduction, rotation since pose 0) and does not
follow knee flexion. The shank gets tibia_share of the thigh's amplitude. The council's point: the hip
angle drives the thigh STA. ASSUMED amplitudes and share.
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
    """rotation_deg_per_rad, translation_mm_per_rad: standard deviation of each thigh coefficient per rad
    of hip angle change. tibia_share: the shank's coefficients relative to the thigh's. tissue_link: see base.
    population_consistency: share of the population pattern (base.py), 0 to 1."""

    rotation_deg_per_rad: float = 3.0
    translation_mm_per_rad: float = 10.0
    tibia_share: float = 0.25
    tissue_link: bool = False
    population_consistency: float = 0.0
    shared_slide: bool = False  # every tattoo site of a segment the same slide (base.slide_weights; E10 control)

    def __post_init__(self):
        check_range('rotation_deg_per_rad', self.rotation_deg_per_rad, 0.0)
        check_range('translation_mm_per_rad', self.translation_mm_per_rad, 0.0)
        check_range('tibia_share', self.tibia_share, 0.0, 1.0)
        check_range('population_consistency', self.population_consistency, 0.0, 1.0)


def coefficients(params: Params, rng: np.random.Generator) -> dict:
    """segment -> (rotation (3, 3) rad/rad, translation (3, 3) m/rad); column k belongs to hip angle k."""
    out = {}
    for segment in SEGMENTS:
        share = params.tibia_share if segment == 'TIBIA' else 1.0
        rotation = rng.normal(size=(3, 3)) * np.radians(params.rotation_deg_per_rad) * share
        translation = rng.normal(size=(3, 3)) * params.translation_mm_per_rad / 1000.0 * share
        out[segment] = (rotation, translation)
    return out


def displacement(motion: SkinMotion, params: Params, coefficients: dict, scale: dict[str, float]) -> np.ndarray:
    """(P, V, 3) metres; exactly 0 at pose 0 and wherever the hip has not moved."""
    hip = joint_drivers_rad(motion.table)[:, 1:]  # (P, 3) hip flexion, adduction, rotation change
    slides = {
        segment: slides_from_vectors(hip @ rotation.T * scale[segment], hip @ translation.T * scale[segment])
        for segment, (rotation, translation) in coefficients.items()
    }
    return slide_displacement(motion.npz, slides, slide_weights(motion, params), motion.side)


def blend(own: dict, shared: dict, w_own: float, w_shared: float) -> dict:
    """w_own * own + w_shared * shared (population consistency, base.py)."""
    return blend_tree(own, shared, w_own, w_shared)


FAMILY = SkinFamily(
    'hip_driven',
    Params,
    coefficients,
    displacement,
    drivers=('hip',),
    blend=blend,
    amplitudes=('rotation_deg_per_rad', 'translation_mm_per_rad'),
)
