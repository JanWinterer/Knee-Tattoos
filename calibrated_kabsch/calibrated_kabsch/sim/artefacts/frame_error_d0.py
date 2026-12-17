"""frame_error_d0: a rotation error of each measured reference bone frame, as from landmark digitisation.

The anatomical frame of a bone is built once from digitised landmarks, so its error is one fixed rotation
per segment and shard, about the frame's own origin: B_measured = B_true @ E, E a rotation by a normal
rotation vector with standard deviation rotation_sd_deg per axis. Every hold of the shard gets the same E.
The true bone frames (the truth) are never changed. ASSUMED size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core.rigid_transforms import make_T
from calibrated_kabsch.sim.artefacts.base import HoldFamily, check_range
from calibrated_kabsch.sim.sta_field import SEGMENTS


@dataclass(frozen=True)
class Params:
    """rotation_sd_deg: standard deviation per axis of the frame's rotation error."""

    rotation_sd_deg: float = 2.0

    def __post_init__(self):
        check_range('rotation_sd_deg', self.rotation_sd_deg, 0.0)


def errors(params: Params, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """segment -> (4, 4) error E (a rotation only)."""
    return {
        segment: make_T(Rotation.from_rotvec(rng.normal(size=3) * np.radians(params.rotation_sd_deg)).as_matrix())
        for segment in SEGMENTS
    }


def apply(bone_frames: dict[str, np.ndarray], params: Params, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """{segment: (K, 4, 4) B_true} -> {segment: (K, 4, 4) B_true @ E}; a new dict."""
    error = errors(params, rng)
    return {segment: np.asarray(frames, dtype=float) @ error[segment] for segment, frames in bone_frames.items()}


FAMILY = HoldFamily('frame_error_d0', Params, apply)
