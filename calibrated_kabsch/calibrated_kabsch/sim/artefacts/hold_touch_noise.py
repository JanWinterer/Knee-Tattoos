"""hold_touch_noise: noise on each measured hold bone frame from touching divots with a pointer.

At each hold a pointer touches the divots of each bone. A touch lands touch_noise_mm (standard deviation
per axis) off the divot, and the bone frame is refitted to the touches (core.rigid_transforms.kabsch). The
divots are ASSUMED: four points divot_spread_mm from the frame origin, medial, lateral and anterior of it
and one along the shaft (proximal on the femur, distal on the tibia). Every hold gets its own touches.
MASTER_PLAN E5 asks for 0.3 to 1.0 mm; the default 0.5 mm is ASSUMED. The true frames are never changed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.rigid_transforms import apply_T, kabsch
from calibrated_kabsch.sim.artefacts.base import HoldFamily, check_range
from calibrated_kabsch.sim.sta_field import SEGMENTS

DIVOT_DIRECTIONS = {  # unit directions in the bone's anatomical frame (X right, Y anterior, Z proximal)
    'FEMUR': np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    'TIBIA': np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
}


@dataclass(frozen=True)
class Params:
    """touch_noise_mm: standard deviation per axis of one touch. divot_spread_mm: divot distance from the origin."""

    touch_noise_mm: float = 0.5
    divot_spread_mm: float = 40.0

    def __post_init__(self):
        check_range('touch_noise_mm', self.touch_noise_mm, 0.0)
        check_range('divot_spread_mm', self.divot_spread_mm, 1.0)


def apply(bone_frames: dict[str, np.ndarray], params: Params, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """{segment: (K, 4, 4) B_true} -> {segment: (K, 4, 4) refitted B}; NaN frames stay NaN. A new dict."""
    out = {}
    for segment in SEGMENTS:
        if segment not in bone_frames:
            continue
        frames = np.asarray(bone_frames[segment], dtype=float)
        divots = DIVOT_DIRECTIONS[segment] * params.divot_spread_mm / 1000.0  # (4, 3) bone frame
        touch_errors = rng.normal(size=(len(frames), len(divots), 3)) * params.touch_noise_mm / 1000.0
        measured = np.full_like(frames, np.nan)
        for k, frame in enumerate(frames):
            if np.all(np.isfinite(frame)):
                measured[k] = kabsch(divots, apply_T(frame, divots) + touch_errors[k])
        out[segment] = measured
    return out


FAMILY = HoldFamily('hold_touch_noise', Params, apply)
