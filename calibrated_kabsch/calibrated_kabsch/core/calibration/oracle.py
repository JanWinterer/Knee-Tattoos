"""Oracle calibration: B0 is the true bone frame. Only possible in simulation.

pipeline.py takes the true frames from the Trial and passes them in as arrays.
"""

from __future__ import annotations

import numpy as np

from calibrated_kabsch.core.calibration.base import Calibration
from calibrated_kabsch.core.segments import SEGMENTS, SegmentMap, usable_points


def calibrate_oracle(
    markers_t0: dict[int, np.ndarray],
    segment_map: SegmentMap,
    B_F_t0: np.ndarray,
    B_T_t0: np.ndarray,
    side: str,
    frame: int,
) -> Calibration:
    """markers_t0: marker id -> position at the calibration pose (one frame, or a median_snapshot).
    Only admissible FEMUR / TIBIA markers enter P0."""
    P0 = {
        seg: {mid: np.asarray(p, dtype=float) for mid, p in usable_points(markers_t0, segment_map, seg).items()}
        for seg in SEGMENTS
    }
    B0 = {'FEMUR': np.asarray(B_F_t0, dtype=float), 'TIBIA': np.asarray(B_T_t0, dtype=float)}
    return Calibration(P0=P0, B0=B0, frame_source='oracle', side=side, calib_frame=int(frame), method='oracle')
