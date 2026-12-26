"""The skin correction from any set of holds, at any poses.

At each hold the bone and the tattoos are known, so the error of the tattoo fit is known there: a twist per segment,
y = se3_log(inv(K) @ B), K the bone pose the tattoos show, B the measured one. ThroughHolds goes through every hold and in
between follows straight lines in the chosen angles:

    y(x) = c + sum_h w_h |x - x_h|,   sum_h w_h = 0,   y(x_h) = y_h

(the linear radial basis function). With one angle this is the piecewise linear curve of core/correction/piecewise.py, held
constant outside the holds; with several angles it is its natural extension, for any number of holds in any order.
For knee and hip, sets of holds that support it use the surface of core/correction/hip.py instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.correction.hip import HoldSurface, surface_terms
from calibrated_kabsch.core.segments import SEGMENTS
from wand_calibration.procedure import ANGLES, Correction, ProcedureError

SAME_POSE_DEG = 2.5  # holds closer than this in every angle used count as one, with their mean
OFF_LINE_DEG = 10.0  # the hip counts as an angle of its own when it leaves the knee's line by more than this (rms)
SAFE_CONDITION = 100.0  # HoldSurface is used up to this condition of its equations; worse sets exaggerate small errors
# How far apart two poses are: each angle over the span that matters about equally for the skin (ASSUMED). Only the
# balance between angles depends on it; with one angle it changes nothing.
SPAN = {
    'knee': 90.0,
    'hip': 90.0,
    'hip_side': 45.0,
    'hip_rotation': 45.0,
    'varus': 20.0,
    'rotation': 40.0,
    'lateral_mm': 20.0,
    'anterior_mm': 20.0,
    'distraction_mm': 20.0,
}


def merged(x: np.ndarray, y: np.ndarray, within: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(H, A) poses and (H, D) values with holds at the same pose (every angle within `within`) replaced by their mean."""
    groups: list[list[int]] = []
    for i in range(len(x)):
        near = [g for g in groups if np.all(np.abs(x[g].mean(axis=0) - x[i]) <= within)]
        near[0].append(i) if near else groups.append([i])
    return np.array([x[g].mean(axis=0) for g in groups]), np.array([y[g].mean(axis=0) for g in groups])


@dataclass(frozen=True)
class ThroughHolds:
    """angles: names of the inputs. x: (H, A) the holds. weights: segment -> (H + 1, 6), the last row the constant."""

    angles: tuple[str, ...]
    x: np.ndarray
    weights: dict[str, np.ndarray]

    @classmethod
    def from_holds(cls, angles: tuple[str, ...], x, y: dict[str, np.ndarray]) -> ThroughHolds:
        """x: (H, A) first-pass angles of the holds; y: segment -> (H, 6) twists."""
        x = np.asarray(x, dtype=float).reshape(-1, len(angles))
        if not len(x) or not np.isfinite(x).all():
            raise ProcedureError('the correction needs at least one hold with usable tattoos')
        segments = list(y)
        all_y = np.concatenate([np.asarray(y[s], dtype=float).reshape(len(x), 6) for s in segments], axis=1)
        within = np.array([SAME_POSE_DEG * SPAN[a] / SPAN['knee'] for a in angles])
        x, all_y = merged(x, all_y, within)
        n = len(x)
        A = np.ones((n + 1, n + 1))
        A[:n, :n] = cls._distance(angles, x, x)
        A[n, n] = 0.0
        w = np.linalg.solve(A, np.vstack([all_y, np.zeros((1, all_y.shape[1]))]))
        return cls(tuple(angles), x, {s: w[:, 6 * i : 6 * i + 6] for i, s in enumerate(segments)})

    @staticmethod
    def _distance(angles: tuple[str, ...], a: np.ndarray, b: np.ndarray) -> np.ndarray:
        span = np.array([SPAN[name] for name in angles])
        return np.linalg.norm((a[:, None] - b[None]) / span, axis=2)

    def predict(self, segment: str, x) -> np.ndarray:
        """(N, 6) twists at (N, A) angles; NaN where an angle is NaN."""
        x = np.asarray(x, dtype=float).reshape(-1, len(self.angles))
        basis = np.column_stack([self._distance(self.angles, x, self.x), np.ones(len(x))])
        return basis @ self.weights[segment]


@dataclass(frozen=True)
class SurfaceThroughHolds:
    """core.correction.hip.HoldSurface with the interface of ThroughHolds: knee and hip, at most five holds that differ
    enough. For such sets it is a little better than ThroughHolds (README, "Correction")."""

    x: np.ndarray
    surface: HoldSurface
    angles: tuple[str, ...] = ('knee', 'hip')

    def predict(self, segment: str, x) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1, 2)
        out = np.full((len(x), 6), np.nan)
        ok = np.isfinite(x).all(axis=1)
        out[ok] = self.surface.predict(segment, x[ok])[0]
        return out


def angles_that_vary(x: dict[str, np.ndarray]) -> tuple[str, ...]:
    """The inputs for 'auto': the knee, and the hip when the holds move it on its own. x: angle -> (H,) of the holds."""
    knee, hip = x['knee'], x['hip']
    if len(knee) < 2:
        return ('knee',)
    A = np.column_stack([knee - knee.mean(), hip - hip.mean()])
    line = np.linalg.lstsq(A[:, :1], A[:, 1], rcond=None)[0]
    off = A[:, 1] - A[:, :1] @ line
    return ('knee', 'hip') if np.sqrt(np.mean(off**2)) > OFF_LINE_DEG else ('knee',)


def surface_condition(rows: np.ndarray) -> float:
    """How well holds at rows (knee, hip) (H, 2) deg support HoldSurface: the condition of its equations, inf for more
    holds than it has terms."""
    A = surface_terms(rows, len(rows))
    return float(np.linalg.cond(A)) if A.shape[0] == A.shape[1] else float('inf')


def build(settings: Correction, x: dict[str, np.ndarray], y: dict[str, np.ndarray]):
    """The correction of these holds. x: angle -> (H,) first-pass values; y: segment -> (H, 6) twists."""
    angles = angles_that_vary(x) if settings.angles == 'auto' else settings.angles
    if settings.method == 'surface':
        angles = ('knee', 'hip') if settings.angles == 'auto' else angles
        if set(angles) != {'knee', 'hip'}:
            raise ProcedureError("correction method 'surface' works with the angles knee and hip only")
    if set(angles) == {'knee', 'hip'} and settings.method != 'through holds':
        rows = np.column_stack([x['knee'], x['hip']])
        if surface_condition(rows) <= SAFE_CONDITION:
            return SurfaceThroughHolds(rows, HoldSurface.from_holds(rows, y, 'holds only'))
        if settings.method == 'surface':
            raise ProcedureError(
                "correction method 'surface' needs two to five holds that differ enough in knee and hip: the reference, "
                "a bent knee, then other hip angles. Method 'through holds' takes any holds"
            )
    return ThroughHolds.from_holds(angles, np.column_stack([x[a] for a in angles]), y)


def outside(correction, x: dict[str, np.ndarray], margin_deg: float = SAME_POSE_DEG) -> np.ndarray:
    """(N,) whether a pose lies outside the range the holds cover in one of the angles used."""
    out = np.zeros(len(x[ANGLES[0]]), dtype=bool)
    for i, angle in enumerate(correction.angles):
        low, high = correction.x[:, i].min() - margin_deg, correction.x[:, i].max() + margin_deg
        out |= (x[angle] < low) | (x[angle] > high)
    return out


def curves(correction, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """segment -> (N, 6) at the poses x (angle -> (N,))."""
    rows = np.column_stack([x[a] for a in correction.angles])
    return {segment: correction.predict(segment, rows) for segment in SEGMENTS}
