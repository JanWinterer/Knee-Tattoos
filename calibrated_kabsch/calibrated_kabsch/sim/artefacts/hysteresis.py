"""hysteresis: a slide that lags behind knee flexion, so it depends on the direction and history of the
motion and dies away while the knee is still.

The skin follows the flexion theta through a first-order viscoelastic lag with time constant tau:
phi' = (theta - phi) / tau. The lag L = theta - phi is integrated exactly for theta linear between frames:
L_t = v tau + (L_{t-1} - v tau) exp(-dt / tau), v = (theta_t - theta_{t-1}) / dt, L_0 = 0. At a steady
flexion speed v the lag is v tau, so the slide is c * L / (v_ref tau): exactly the coefficient c at the
reference speed, opposite in sign while extending, and decaying with tau during a hold. Static holds
therefore hardly see it. Per body and segment the tissue stream draws c (a rotation vector and a
translation, normal) and tau (uniform). ASSUMED amplitudes, speed and time constants.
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
    """rotation_deg, translation_mm: standard deviation per axis of the slide at a steady flexion speed of
    reference_speed_deg_s. tau_min_s, tau_max_s: range of the time constant. tissue_link: see base.
    population_consistency: share of the population pattern (base.py), 0 to 1."""

    rotation_deg: float = 1.0
    translation_mm: float = 3.0
    reference_speed_deg_s: float = 30.0
    tau_min_s: float = 0.03
    tau_max_s: float = 0.10
    tissue_link: bool = False
    population_consistency: float = 0.0
    shared_slide: bool = False  # every tattoo site of a segment the same slide (base.slide_weights; E10 control)

    def __post_init__(self):
        check_range('rotation_deg', self.rotation_deg, 0.0)
        check_range('translation_mm', self.translation_mm, 0.0)
        check_range('reference_speed_deg_s', self.reference_speed_deg_s, 1e-6)
        check_range('tau_min_s', self.tau_min_s, 1e-6, self.tau_max_s)
        check_range('population_consistency', self.population_consistency, 0.0, 1.0)


def coefficients(params: Params, rng: np.random.Generator) -> dict:
    """segment -> {'rotation' (3,) rad, 'translation' (3,) m (at the reference speed), 'tau_s' float}."""
    out = {}
    for segment in SEGMENTS:
        rotation = rng.normal(size=3) * np.radians(params.rotation_deg)
        translation = rng.normal(size=3) * params.translation_mm / 1000.0
        tau = rng.uniform(params.tau_min_s, params.tau_max_s)
        out[segment] = {'rotation': rotation, 'translation': translation, 'tau_s': float(tau)}
    return out


def flexion_lag(flexion_rad: np.ndarray, times_s: np.ndarray, tau_s: float) -> np.ndarray:
    """(P,) lag L of the skin behind the flexion, rad (module docstring); L_0 = 0."""
    lag = np.zeros(len(flexion_rad))
    for t in range(1, len(flexion_rad)):
        dt = times_s[t] - times_s[t - 1]
        steady = (flexion_rad[t] - flexion_rad[t - 1]) / dt * tau_s
        lag[t] = steady + (lag[t - 1] - steady) * np.exp(-dt / tau_s)
    return lag


def displacement(motion: SkinMotion, params: Params, coefficients: dict, scale: dict[str, float]) -> np.ndarray:
    """(P, V, 3) metres; exactly 0 at pose 0."""
    flexion = joint_drivers_rad(motion.table)[:, 0]
    times = motion.table['frame'].to_numpy(dtype=float) / motion.fps
    reference_speed = np.radians(params.reference_speed_deg_s)
    slides = {}
    for segment, c in coefficients.items():
        size = flexion_lag(flexion, times, c['tau_s']) / (reference_speed * c['tau_s'])
        size = size[:, None] * scale[segment]
        slides[segment] = slides_from_vectors(size * c['rotation'], size * c['translation'])
    return slide_displacement(motion.npz, slides, slide_weights(motion, params), motion.side)


def blend(own: dict, shared: dict, w_own: float, w_shared: float) -> dict:
    """w_own * own + w_shared * shared (population consistency, base.py). tau_s stays the body's own."""
    return blend_tree(own, shared, w_own, w_shared, keep=('tau_s',))


FAMILY = SkinFamily(
    'hysteresis',
    Params,
    coefficients,
    displacement,
    drivers=('flexion', 'flexion_speed'),
    blend=blend,
    amplitudes=('rotation_deg', 'translation_mm'),
)
