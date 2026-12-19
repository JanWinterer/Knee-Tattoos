"""Which tattoo belongs to which segment, and which tattoos the estimator may use.

The segment map (from segment_map.csv) gives every marker id a segment, FEMUR, TIBIA or IGNORE, and an
admissible flag. Tattoos inside the incision zone are not admissible.
"""

from __future__ import annotations

import numpy as np

SEGMENTS = ('FEMUR', 'TIBIA')
SegmentMap = dict[int, tuple[str, bool]]


def segment_of(segment_map: SegmentMap, marker_id: int) -> tuple[str, bool]:
    return segment_map.get(marker_id, ('IGNORE', False))


def usable_points(points: dict[int, np.ndarray], segment_map: SegmentMap, seg: str) -> dict[int, np.ndarray]:
    """{id: xyz} of the admissible markers of one segment (finite coordinates only)."""
    return {
        mid: p for mid, p in points.items() if segment_of(segment_map, mid) == (seg, True) and np.all(np.isfinite(p))
    }
