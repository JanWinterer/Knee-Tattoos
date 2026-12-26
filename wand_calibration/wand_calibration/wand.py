"""The virtual wand: from where it reaches a point, and where it says the point is.

It has the size of an OptiTrack probe: 27 cm long, a needle and then a rod of 6 mm. A direction is a unit vector from the
tip to the handle, in the bone frame. By default it follows the bone's surface outward and is tilted only as far as needed
for a free path. It may pass through skin, never through bone, and it comes from the front or the sides, as in an open knee.
With a tip known exactly, no direction changes the measured point. With tip_mm it does: the error lies along the wand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core.rigid_transforms import apply_T
from wand_calibration.points import PATH_M, START_M, Bone, BonePoint
from wand_calibration.procedure import Wand
from wand_calibration.surface import hits, nearest

TILTS_DEG = (0.0, 15.0, 30.0, 45.0, 60.0)
TURNS_DEG = tuple(range(0, 360, 30))
FROM_BEHIND = -0.2  # a direction with less than this towards the front would go in from behind the knee
ROD_M = 0.003  # radius of the rod, which begins ROD_FROM_M behind the tip; before it only the needle has to pass
ROD_FROM_M = 0.014
OPEN_DEG = 45.0  # knee angle from which on the joint surfaces are open


@dataclass(frozen=True)
class Contact:
    """One touch of the virtual wand, in the world of the leg. tip: (3,) where the point is. measured: (3,) what the wand
    reports. direction: (3,) tip to handle. blocked: the wand passes through bone on its way."""

    bone: str
    point: str
    tip: np.ndarray
    measured: np.ndarray
    direction: np.ndarray
    blocked: bool


def tilted(normal: np.ndarray, tilt_deg: float, turn_deg: float) -> np.ndarray:
    """The outward direction normal (3,), tilted by tilt_deg towards turn_deg around it (0: up the bone)."""
    up = np.array([0.0, 0.0, 1.0]) - normal * normal[2]
    if np.linalg.norm(up) < 1e-6:  # the surface faces up or down: 0 is to the front
        up = np.array([0.0, 1.0, 0.0]) - normal * normal[1]
    up = up / np.linalg.norm(up)
    towards = Rotation.from_rotvec(np.radians(turn_deg) * normal).apply(up)
    return np.cos(np.radians(tilt_deg)) * normal + np.sin(np.radians(tilt_deg)) * towards


def across(direction: np.ndarray) -> np.ndarray:
    """(2, 3) two directions square to a unit vector and to each other."""
    return np.linalg.svd(direction[None])[2][1:]


class Reach:
    """The bones around the knee at one hold, to find free paths. bones: segment -> Bone; poses: segment -> (4, 4);
    knee_deg: the knee angle of the hold."""

    def __init__(self, bones: dict[str, Bone], poses: dict[str, np.ndarray], knee_deg: float = 90.0):
        self.bones, self.poses, self.knee_deg = bones, poses, knee_deg
        self.corners = np.concatenate([apply_T(poses[s], b.verts)[b.faces] for s, b in bones.items()])

    def blocked(self, tip: np.ndarray, direction: np.ndarray) -> bool:
        """Whether bone lies in the way of the needle or the rod, for a tip and a direction (3,) in the world."""
        if hits(tip + START_M * direction, direction[None], self.corners, PATH_M)[0]:
            return True
        turn = np.arange(6) * np.pi / 3
        rim = ROD_M * np.column_stack([np.cos(turn), np.sin(turn)]) @ across(direction)
        return bool(hits(tip + ROD_FROM_M * direction + rim, np.tile(direction, (6, 1)), self.corners, PATH_M).any())

    def free_direction(self, bone: str, point: BonePoint) -> np.ndarray | None:
        """(3,) the free direction closest to straight in, in the bone frame; None when the point cannot be reached."""
        if self.knee_deg < OPEN_DEG and point.joint:
            return None
        T = self.poses[bone]
        tip = apply_T(T, point.xyz)
        for tilt in TILTS_DEG:
            ways = np.array([tilted(point.normal, tilt, turn) for turn in (TURNS_DEG if tilt else (0,))])
            for way in ways[np.argsort(-ways[:, 1], kind='stable')]:  # the one most from the front first
                if way[1] >= FROM_BEHIND and not self.blocked(tip, T[:3, :3] @ way):
                    return way
        return None


def touch(wand: Wand, bone: str, point: BonePoint, reach: Reach, rng: np.random.Generator) -> Contact | None:
    """One touch at a hold, None when no wand gets there. A missed spot (miss_mm) is one further along the bone, since the
    tip rests on it. Every touch draws the same number of random values, so a setting changes only what it says."""
    T = reach.poses[bone]
    sway, miss = rng.standard_normal(2), rng.standard_normal(3)
    free = reach.free_direction(bone, point)
    if free is None:
        return None
    tilt, turn = wand.angles_of(bone, point.name)
    way = free if tilt is None else tilted(point.normal, tilt, turn)
    tip, direction = apply_T(T, point.xyz), T[:3, :3] @ way
    if wand.hand_deg:
        swayed = T[:3, :3] @ Rotation.from_rotvec(np.radians(wand.hand_deg) * (sway @ across(way))).apply(way)
        if tilt is not None or not reach.blocked(tip, swayed):  # nobody would push it through bone
            direction = swayed
    spot = tip
    if wand.miss_mm:
        aside = point.xyz + wand.miss_mm / 1000.0 * (miss - point.normal * (miss @ point.normal))
        spot = apply_T(T, nearest(aside[None], reach.bones[bone].corners)[0][0])
    measured = spot + wand.tip_mm / 1000.0 * direction
    return Contact(bone, point.name, tip, measured, direction, tilt is not None and reach.blocked(tip, direction))
