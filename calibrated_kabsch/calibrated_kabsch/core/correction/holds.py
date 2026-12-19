"""Calibration holds (M11): still poses at which the bone pose is measured, and their place in the hold order.

A hold is a few still frames with the tattoos seen and, per segment, a measured bone pose per frame, in the same
coordinates as the tattoos. A simulator hold measures the true pose (data/holds.py, CALIB_ORACLE); a real one
would come from pointer landmarks. The reference hold (index 0) is the base calibration's pose; the extra holds
are placed in the fixed order of the fitted model (90, 30, 60, 110, 15 deg) by their nominal flexion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOLD_MATCH_DEG = 2.5  # a hold is the one at a named angle when its nominal flexion is this close (as M8c)


@dataclass(frozen=True)
class Hold:
    """One hold.

    index: its place in the recording (0 = the reference hold). frames: its frame numbers (F,).
    nominal_flexion_deg: the flexion it was held at, to place it in the hold order.
    markers: per frame, marker id -> (3,) m. bone: segment -> (F, 4, 4) measured bone pose per frame.
    source: where the bone poses come from. oracle: measured from ground truth (simulation only, CALIB_ORACLE).
    noise_sd: (6,) sd of a hold's twist per component (rad, m); None: exact (simulator holds).
    """

    index: int
    frames: tuple[int, ...]
    nominal_flexion_deg: float
    markers: tuple[dict[int, np.ndarray], ...]
    bone: dict[str, np.ndarray]
    source: str
    oracle: bool
    noise_sd: tuple[float, ...] | None = None

    def __post_init__(self):
        n = len(self.frames)
        if len(self.markers) != n or any(np.shape(b) != (n, 4, 4) for b in self.bone.values()):
            raise ValueError(f'hold {self.index}: {n} frames, markers and bone poses per frame must match')
        if self.noise_sd is not None and len(self.noise_sd) != 6:
            raise ValueError(f'hold {self.index}: noise_sd needs 6 values (rad, m), got {len(self.noise_sd)}')


def order_holds(holds: list, order_deg: tuple[float, ...], match_deg: float = HOLD_MATCH_DEG) -> list:
    """The reference hold (index 0) first, then per angle of order_deg the hold whose nominal flexion is within
    match_deg of it; an angle without a hold is skipped, a hold at no angle left out. Works on any objects with
    index and nominal_flexion_deg."""
    reference = [h for h in holds if h.index == 0]
    if not reference:
        raise ValueError('no reference hold (index 0): the correction needs it')
    extra = []
    for angle in order_deg:
        near = [h for h in holds if h.index != 0 and abs(h.nominal_flexion_deg - angle) <= match_deg]
        if len(near) > 1:
            raise ValueError(f'holds {[h.index for h in near]} are all within {match_deg} deg of {angle} deg')
        extra += near
    return reference + extra
