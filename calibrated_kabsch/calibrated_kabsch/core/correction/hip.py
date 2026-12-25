"""The correction as a function of knee and hip flexion: basis, band and the surface through the holds.

Thigh skin also moves when the hip bends, so a correction that knows only the knee angle is wrong wherever the hip is not
as it was in the holds. Everything here takes angles as rows (knee flexion, hip flexion) in deg, (N, 2), where the
knee-only parts take (N,) flexions; model.py, posterior.py and residual.py work with both.

Hip flexion is how far the thigh has turned forward since the reference hold (hip_flexion). It assumes that the pelvis has
not moved since then.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.model import N_COMPONENTS
from calibrated_kabsch.core.correction.se3 import se3_exp

FULL_DEG = 90.0  # hip and knee flexion are divided by it in the surface and the basis
MAX_CONDITION = 1e4  # of the surface's equations; holds in one line of knee and hip give far more


def hip_flexion(femur: np.ndarray, femur_reference: np.ndarray) -> np.ndarray:
    """(P,) deg: the angle of the thigh in the sagittal plane of the reference femur, forward positive; femur poses
    (P, 4, 4), femur_reference (4, 4) in the same coordinates. NaN where the pose is NaN."""
    distal = -np.einsum('ji,pj->pi', femur_reference[:3, :3], femur[:, :3, 2])  # the bone's -Z, in the reference axes
    return np.rad2deg(np.arctan2(distal[:, 1], -distal[:, 2]))


def angles(x) -> np.ndarray:
    """(N, 2) rows (knee, hip) in deg."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError(f'expected rows of (knee, hip) flexion, got shape {x.shape}')
    return x


@dataclass(frozen=True)
class KneeHipBand:
    """The knee range and the hip range a correction was made for. Outside them it holds the edge value."""

    knee: FlexionBand
    hip: FlexionBand

    @classmethod
    def of(cls, x) -> KneeHipBand:
        x = angles(x)
        return cls(FlexionBand.of(x[:, 0]), FlexionBand.of(x[:, 1]))

    def union(self, other: KneeHipBand | None) -> KneeHipBand:
        return self if other is None else KneeHipBand(self.knee.union(other.knee), self.hip.union(other.hip))

    def out_of_band(self, x) -> np.ndarray:
        """(N,) True where the knee or the hip lies outside its range."""
        x = angles(x)
        return self.knee.out_of_band(x[:, 0]) | self.hip.out_of_band(x[:, 1])

    def clamp(self, x) -> np.ndarray:
        x = angles(x)
        return np.column_stack([self.knee.clamp(x[:, 0]), self.hip.clamp(x[:, 1])])

    def to_dict(self) -> dict:
        return {'kind': 'knee_hip_band', 'knee': self.knee.to_dict(), 'hip': self.hip.to_dict()}


def band_of(x) -> FlexionBand | KneeHipBand:
    """The range of flexions (N,) or of rows (knee, hip) (N, 2)."""
    return FlexionBand.of(x) if np.ndim(x) == 1 else KneeHipBand.of(x)


@dataclass(frozen=True)
class KneeHipBasis:
    """The flexion spline, and the same spline times hip / 90 deg: a curve over the knee angle that changes linearly with
    the hip angle."""

    knee: FlexionBasis = FlexionBasis()

    @property
    def size(self) -> int:
        return 2 * self.knee.size

    def __call__(self, x) -> np.ndarray:
        x = angles(x)
        phi = self.knee(x[:, 0])
        return np.hstack([phi, phi * (x[:, 1:] / FULL_DEG)])

    def to_dict(self) -> dict:
        return {**self.knee.to_dict(), 'kind': 'knee_hip_bspline'}


def surface_terms(x: np.ndarray, n: int) -> np.ndarray:
    """(N, n) the first n terms of the surface at rows (knee, hip): a constant, knee, hip, knee x hip, and a tent over the
    knee that is 0 at 0 and 90 deg and 1 at 45 deg."""
    knee, hip = (angles(x) / FULL_DEG).T
    return np.column_stack([np.ones_like(knee), knee, hip, knee * hip, 1.0 - np.abs(2.0 * knee - 1.0)])[:, :n]


@dataclass(frozen=True)
class HoldSurface:
    """Holds only, with the hip: a surface over knee and hip flexion through every hold, in se(3) log coordinates.

    Each hold pays for one term of surface_terms, in that order. So the holds have to come in an order that supports it:
    the reference hold, a bent knee, another hip angle, the other hip angle at the bent knee, a half bent knee.
    It predicts and corrects like PiecewiseLinearCorrection. weights per segment (H, 6)."""

    weights: dict[str, np.ndarray]
    label: str
    band: KneeHipBand

    @classmethod
    def from_holds(cls, x, y: dict[str, np.ndarray], label: str) -> HoldSurface:
        """From H holds: rows (knee, hip) (H, 2) deg and twists per segment (H, 6)."""
        x = angles(x)
        if not len(x) or not np.isfinite(x).all():
            raise ValueError(f'a surface needs at least one hold, with finite angles, got {x.tolist()}')
        A = surface_terms(x, len(x))
        if A.shape[1] < len(x) or np.linalg.cond(A) > MAX_CONDITION:
            raise ValueError(f'no surface through holds at knee and hip {np.round(x, 1).tolist()} deg (HoldSurface)')
        weights = {
            seg: np.linalg.solve(A, np.asarray(v, dtype=float).reshape(-1, N_COMPONENTS)) for seg, v in y.items()
        }
        return cls(weights, label, KneeHipBand.of(x))

    @property
    def segments(self) -> list[str]:
        return list(self.weights)

    def predict(self, segment: str, x) -> tuple[np.ndarray, np.ndarray]:
        """Surface (N, 6) at rows (knee, hip), the edge value outside the holds, and a zero covariance (N, 6, 6)."""
        w = self.weights[segment]
        mean = surface_terms(self.band.clamp(x), len(w)) @ w
        return mean, np.zeros((len(mean), N_COMPONENTS, N_COMPONENTS))

    def correct(self, K: dict[str, np.ndarray], x) -> dict[str, np.ndarray]:
        """Corrected bone poses K @ se3_exp(surface) per segment; K (P, 4, 4)."""
        return {seg: K[seg] @ se3_exp(self.predict(seg, x)[0]) for seg in K}
