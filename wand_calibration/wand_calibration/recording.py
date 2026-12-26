"""What was measured on one leg, wherever it comes from: labelled points on the bones, tattoos, and nothing else.

Every source (sources/) returns a Recording. All positions are in metres and in one common coordinate system.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from calibrated_kabsch.core.segments import SegmentMap


@dataclass(frozen=True)
class Touch:
    """One labelled point on a bone. bone: FEMUR or TIBIA. xyz: (3,) m. source: what measured it, for the reader."""

    bone: str
    point: str
    xyz: np.ndarray
    source: str = 'not named'


@dataclass(frozen=True)
class Scan:
    """A bone as known before the calibration, in its own frame. points: name -> (3,) m, the places marked on it. surface:
    (F, 3, 3) m the corners of its triangles, None when only the places are known."""

    points: dict[str, np.ndarray]
    surface: np.ndarray | None = None


@dataclass
class HoldRecord:
    """One hold: the points touched during it and the tattoos in each of its still frames ({id: (3,) m}).

    bones: segment -> (4, 4) a bone pose measured in another way (for example with a pin); used for a bone without touches.
    """

    name: str
    touches: list[Touch] = field(default_factory=list)
    tattoos: list[dict[int, np.ndarray]] = field(default_factory=list)
    bones: dict[str, np.ndarray] = field(default_factory=dict)

    def points(self, bone: str) -> dict[str, np.ndarray]:
        """point name -> (3,) of one bone; a point touched several times counts with its mean."""
        touched: dict[str, list] = {}
        for touch in self.touches:
            if touch.bone == bone:
                touched.setdefault(touch.point, []).append(touch.xyz)
        return {name: np.mean(xyz, axis=0) for name, xyz in touched.items()}


@dataclass
class Truth:
    """Where the bones really were, segment -> (H, 4, 4) at the holds and (P, 4, 4) while tracking, in the frames of the
    scan. reference_points: segment -> point name -> (3,), the exact places at the reference hold, for a run without the
    scan; None when only the bone poses are known (the estimate is then compared by its motion since the reference hold)."""

    holds: dict[str, np.ndarray]
    tracking: dict[str, np.ndarray]
    reference_points: dict[str, dict[str, np.ndarray]] | None = None


@dataclass
class Recording:
    """One leg. holds: the reference hold first. tracking: per frame the tattoos seen; times_s (P,). scans: segment -> its
    scan, where there is one. label and notes go on every output."""

    name: str
    side: str
    segment_map: SegmentMap
    holds: list[HoldRecord]
    tracking: list[dict[int, np.ndarray]]
    times_s: np.ndarray
    label: str
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    truth: Truth | None = None
    scans: dict[str, Scan] = field(default_factory=dict)
    picture: object | None = None  # what the page draws (sources/simulator.Picture); None: points only
