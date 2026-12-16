"""Synthetic test data for the multi-pose calibration tests (not a pytest conftest, imported by name).

A synthetic leg (sim/synth.py clouds, femur fixed in the camera) whose tattoo clusters slide rigidly over
their bones by a transform that grows linearly with flexion: the rigid part of the skin artefact, which
multi-pose calibration is meant to measure. The slide sizes are test settings, not measurements.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration.multi_pose import MultiPoseConfig, calibrate_multi_pose
from calibrated_kabsch.core.estimate import estimate_frame
from calibrated_kabsch.core.rigid_transforms import inv_T, make_T, rot_error_deg
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.sim import synth

SIDE = 'right'
CALIBRATION_FLEXIONS_DEG = (0.0, 30.0, 60.0, 90.0)
FEMUR_POSE = synth.T_C_F_DEFAULT
CLOUDS = dict(zip(SEGMENTS, synth.make_clouds(8, seed=0), strict=True))
SEGMENT_MAP = synth.segment_map_for(8, 8)
IDS = {'FEMUR': [synth.FEMUR_ID0 + i for i in range(8)], 'TIBIA': [synth.TIBIA_ID0 + i for i in range(8)]}

# test settings: rotation vector (deg) and translation (mm) of each cluster's slide at 90 deg flexion
NO_SLIDE = {'FEMUR': (np.zeros(3), np.zeros(3)), 'TIBIA': (np.zeros(3), np.zeros(3))}
SLIDE = {
    'FEMUR': (np.array([2.0, -1.0, 3.0]), np.array([4.0, -6.0, 3.0])),
    'TIBIA': (np.array([-1.5, 2.0, 1.0]), np.array([-3.0, 5.0, -2.0])),
}
TRANSLATION_SLIDE = {seg: (np.zeros(3), translation) for seg, (_, translation) in SLIDE.items()}
ROTATION_SLIDE = {seg: (rotation, np.zeros(3)) for seg, (rotation, _) in SLIDE.items()}


def slide_transform(slide: dict, segment: str, flexion_deg: float) -> np.ndarray:
    """(4, 4) slide of the segment's cluster in its bone frame, linear in flexion (0 at 0 deg)."""
    rotation_deg, translation_mm = slide[segment]
    share = flexion_deg / 90.0
    return make_T(Rotation.from_rotvec(np.radians(rotation_deg) * share).as_matrix(), translation_mm * share / 1000.0)


def leg(flexion_deg: float, slide: dict, **other_values) -> tuple[dict, dict, np.ndarray]:
    """Markers {id: (3,)}, true bone frames {segment: (4, 4)} and true T_FT at one knee pose."""
    T_FT = knee_angles.compose(flexion_deg=flexion_deg, side=SIDE, **other_values)
    bones = {'FEMUR': FEMUR_POSE, 'TIBIA': FEMUR_POSE @ T_FT}
    markers = {}
    for seg in SEGMENTS:
        carried = bones[seg] @ slide_transform(slide, seg, flexion_deg)  # bone, then the skin's slide on it
        for marker_id, local in zip(IDS[seg], CLOUDS[seg], strict=True):
            markers[marker_id] = carried[:3, :3] @ local + carried[:3, 3]
    return markers, bones, T_FT


def calibrate(slide: dict, config: MultiPoseConfig = MultiPoseConfig(), flexions_deg=CALIBRATION_FLEXIONS_DEG):
    """MultiPoseCalibration from the leg at the given flexions (pose 0 is the reference)."""
    legs = [leg(flexion, slide) for flexion in flexions_deg]
    return calibrate_multi_pose(
        [markers for markers, _, _ in legs],
        [bones for _, bones, _ in legs],
        SEGMENT_MAP,
        SIDE,
        config,
        labels=[f'{flexion:g} deg' for flexion in flexions_deg],
    )


def knee_error(calibration, flexion_deg: float, slide: dict, **other_values) -> tuple[float, float]:
    """(rotation error deg, translation error mm) of the estimated knee pose at one leg pose."""
    markers, _, T_true = leg(flexion_deg, slide, **other_values)
    T_estimate = estimate_frame(markers, SEGMENT_MAP, calibration).T_FT
    return (
        rot_error_deg(T_estimate[:3, :3], T_true[:3, :3]),
        float(np.linalg.norm(T_estimate[:3, 3] - T_true[:3, 3])) * 1000.0,
    )


def relative(T_a: np.ndarray, T_b: np.ndarray) -> np.ndarray:
    """inv(T_a) @ T_b."""
    return inv_T(T_a) @ T_b
