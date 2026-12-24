"""press: the sta_field hand-press dent, in every frame where the motion table's hand_press is 1.

A wrapper of sta_field.press_component: no random draws, the place comes from the settings. With the
tissue link on, the depth scales with the tissue of the segment pressed on (thigh above the knee, shank
below). ASSUMED depth, size and place.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.sim.artefacts.base import SkinFamily, SkinMotion, check_range
from calibrated_kabsch.sim.sta_field import PRESS_DIRECTIONS, STAConfig, press_component


@dataclass(frozen=True)
class Params:
    """depth_mm, radius_mm: depth and Gaussian sigma of the dent. height_mm: its centre above the knee joint
    at pose 0 (negative on the shank). direction: side of the leg pressed. tissue_link: see base."""

    depth_mm: float = 5.0
    radius_mm: float = 40.0
    height_mm: float = -120.0
    direction: str = 'anterior'
    tissue_link: bool = False

    def __post_init__(self):
        check_range('depth_mm', self.depth_mm, 0.0)
        check_range('radius_mm', self.radius_mm, 1.0)
        if self.direction not in PRESS_DIRECTIONS:
            raise ValueError(f'direction {self.direction!r}, expected one of {PRESS_DIRECTIONS}')


def coefficients(params: Params, rng: np.random.Generator) -> dict:
    """No draws: the dent is placed by the settings (the arguments keep the skin family interface)."""
    return {}


def displacement(motion: SkinMotion, params: Params, coefficients: dict, scale: dict[str, float]) -> np.ndarray:
    """(P, V, 3) metres; 0 where hand_press is 0, so at pose 0."""
    config = STAConfig(
        press_depth_mm=params.depth_mm,
        press_radius_mm=params.radius_mm,
        press_height_mm=params.height_mm,
        press_direction=params.direction,
    )
    segment = 'FEMUR' if params.height_mm >= 0.0 else 'TIBIA'
    return press_component(motion.npz, motion.table, config, motion.side) * scale[segment]


FAMILY = SkinFamily('press', Params, coefficients, displacement, drivers=('hand_press',), amplitudes=('depth_mm',))
