"""nonuniform: a smooth random deformation of each segment's skin, the small non-rigid part.

Per body and segment the tissue stream draws a smooth random vector field f over the pose-0 skin in the
bone's frame: a sum of n_features random cosine waves (random Fourier features of a Gaussian kernel with
length scale ell), so neighbouring tattoos move alike and distant ones differently, with an RMS of 1 per
axis. The displacement is amplitude * theta * R_bone f(x), theta the flexion change since pose 0 (rad),
turned with the bone and faded across the knee band. ASSUMED amplitude and length scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.sim.artefacts.base import SkinFamily, SkinMotion, check_range, skin_weights
from calibrated_kabsch.sim.sta_field import SEGMENTS, anatomical_bone_frames, joint_drivers_rad


@dataclass(frozen=True)
class Params:
    """amplitude_mm_per_rad: RMS per axis of the field per rad of flexion change. length_scale_mm: how far
    apart two skin points must be to move differently. n_features: cosine waves per segment. tissue_link: see base.
    population_consistency: share of the population pattern (base.py), 0 to 1."""

    amplitude_mm_per_rad: float = 2.0
    length_scale_mm: float = 50.0
    n_features: int = 32
    tissue_link: bool = False
    population_consistency: float = 0.0

    def __post_init__(self):
        check_range('amplitude_mm_per_rad', self.amplitude_mm_per_rad, 0.0)
        check_range('length_scale_mm', self.length_scale_mm, 1.0)
        check_range('n_features', self.n_features, 1)
        check_range('population_consistency', self.population_consistency, 0.0, 1.0)


def coefficients(params: Params, rng: np.random.Generator) -> dict:
    """segment -> {'frequencies' (n, 3) per length scale, 'phases' (n,) rad, 'weights' (n, 3)}."""
    n = int(params.n_features)
    return {
        segment: {
            'frequencies': rng.normal(size=(n, 3)),
            'phases': rng.uniform(0.0, 2.0 * np.pi, n),
            'weights': rng.normal(size=(n, 3)),
        }
        for segment in SEGMENTS
    }


def field(points_m: np.ndarray, c: dict, length_scale_m: float) -> np.ndarray:
    """(V, 3) field values, RMS about 1 per axis, at (V, 3) points in the bone frame (metres)."""
    waves = np.cos(points_m @ (c['frequencies'] / length_scale_m).T + c['phases'])  # (V, n)
    return np.sqrt(2.0 / len(c['phases'])) * waves @ c['weights']


def displacement(motion: SkinMotion, params: Params, coefficients: dict, scale: dict[str, float]) -> np.ndarray:
    """(P, V, 3) metres; exactly 0 at pose 0."""
    skin = np.asarray(motion.npz['skin_verts_no_sta'], dtype=float)
    frames = anatomical_bone_frames(motion.npz, motion.side)
    weights = skin_weights(motion)
    flexion = joint_drivers_rad(motion.table)[:, 0]
    out = np.zeros_like(skin)
    for segment, c in coefficients.items():
        rest_in_bone = apply_T(inv_T(frames[segment][0]), skin[0])  # pose-0 skin in the bone frame
        values = field(rest_in_bone, c, params.length_scale_mm / 1000.0) * weights[segment][:, None]  # (V, 3)
        size = flexion * params.amplitude_mm_per_rad / 1000.0 * scale[segment]  # (P,) metres per unit field
        out += size[:, None, None] * np.einsum('pij,vj->pvi', frames[segment][:, :3, :3], values)
    return out


def blend(own: dict, shared: dict, w_own: float, w_shared: float) -> dict:
    """The field w_own * f_own + w_shared * f_shared (population consistency, base.py), as one field of
    both feature sets: field() divides by sqrt(n), so the weights take a factor sqrt(2)."""
    return {
        segment: {
            'frequencies': np.vstack([shared[segment]['frequencies'], own[segment]['frequencies']]),
            'phases': np.concatenate([shared[segment]['phases'], own[segment]['phases']]),
            'weights': np.sqrt(2.0)
            * np.vstack([w_shared * shared[segment]['weights'], w_own * own[segment]['weights']]),
        }
        for segment in own
    }


FAMILY = SkinFamily(
    'nonuniform',
    Params,
    coefficients,
    displacement,
    drivers=('flexion',),
    blend=blend,
    amplitudes=('amplitude_mm_per_rad',),
)
