"""Where each bone is at a hold, from the points touched on it.

With a scan (frames 'scan', as in image-based robotic surgery) the whole bone is known beforehand, with the landmarks marked
on it. At every hold the scanned bone is laid onto the touched points (fit_bone):

    1. paired: the rigid motion that brings the marked places closest to the touches of the same name (Kabsch).
    2. onto the surface: a hand that misses a landmark slides along the bone, but its tip still rests on it. So the bone is
       moved until the touches lie on its surface, while the pairs hold it in place along the surface.

Only the knee end is touched; the long axis and everything else comes with the scan.

Without a scan (frames 'landmarks') the first touches take its place: the points of the reference hold, in axes from the
landmarks at the knee (scans_from_touches). The long axes stay unknown, so the angles count from the reference hold.

Axes as everywhere: X to the subject's right, Y anterior, Z proximal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.correction.se3 import se3_exp
from calibrated_kabsch.core.knee_angles import side_sign
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T, kabsch, make_T, rot_error_deg
from calibrated_kabsch.core.segments import SEGMENTS
from wand_calibration.procedure import MIN_POINTS, Checks, ProcedureError
from wand_calibration.recording import HoldRecord, Scan
from wand_calibration.surface import nearest, unit_normals

ALONG = 0.2  # weight of a miss along the bone against one off its surface
NEAR_M = 0.03  # triangles further than this from every touch cannot be the ones touched
KNEE_AXES = ('medial epicondyle', 'lateral epicondyle', 'trochlear groove', 'anterior cortex')  # for scans_from_touches
MIN_SPREAD_M = 0.005  # points closer to one line than this (rms) leave the bone free to turn around it
MAX_AXIS_DEG = 60.0  # between the side axes of femur and tibia at the reference hold; more: inside and outside swapped


@dataclass(frozen=True)
class BoneFit:
    """Where one bone was found at one hold. T: (4, 4) its pose. points: the points used; off_mm: how far each touch is
    from its marked place. rms_mm: over them."""

    T: np.ndarray
    points: tuple[str, ...] = ()
    off_mm: tuple[float, ...] = ()

    @property
    def rms_mm(self) -> float:
        return float(np.sqrt(np.mean(np.square(self.off_mm)))) if self.off_mm else 0.0


def spread_m(points: np.ndarray) -> float:
    """rms distance of (N, 3) points from their best line, m; near 0 for points on one line."""
    centred = points - points.mean(axis=0)
    values = np.linalg.svd(centred, compute_uv=False)
    return float(np.hypot(values[1], values[2]) / np.sqrt(len(points)))


def onto_surface(T: np.ndarray, places: np.ndarray, touched: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Step 2 above: the pose (4, 4) with the least squares of (touch off the surface) and ALONG x (touch away from its
    place, along the surface), found step by step from the pose T. places (N, 3) and corners (F, 3, 3) in the bone frame."""
    start = apply_T(inv_T(T), touched)
    away = np.linalg.norm(corners[:, :, None] - start, axis=-1).min(axis=(1, 2))
    corners = corners[away < max(NEAR_M, 1.01 * away.min())]
    across = unit_normals(corners)
    for _ in range(50):
        q = apply_T(inv_T(T), touched)
        on, face = nearest(q, corners)
        n = across[face]
        # turning the bone by w and moving it by v changes a touch, seen from the bone, by q x w - v
        change = np.concatenate(
            [np.cross(q[:, None], np.eye(3)).transpose(0, 2, 1), np.tile(-np.eye(3), (len(q), 1, 1))], 2
        )
        weight = ALONG * (np.eye(3) - n[:, :, None] * n[:, None])
        rows = np.concatenate([n[:, None] @ change, weight @ change], axis=1).reshape(-1, 6)
        off = np.concatenate(
            [np.einsum('ij,ij->i', n, q - on)[:, None], np.einsum('ijk,ik->ij', weight, q - places)], 1
        )
        step = np.linalg.lstsq(rows, -off.ravel(), rcond=None)[0]
        T = T @ se3_exp(step[None])[0]
        if np.linalg.norm(step) < 1e-10:
            break
    return T


def fit_bone(bone: str, scan: Scan | None, hold: HoldRecord, checks: Checks) -> BoneFit:
    """The pose of a bone at a hold: its scan laid onto the touches, or the pose measured in another way when the hold has
    no touches on it."""
    now = hold.points(bone)
    if not now and bone in hold.bones:
        return BoneFit(hold.bones[bone])
    where = f'{hold.name}, {bone.lower()}'
    if scan is None:
        raise ProcedureError(
            f"{where}: there is no scan of this bone. Give one with the source, or set frames to 'landmarks'"
        )
    names = [name for name in scan.points if name in now]
    unknown = sorted(set(now) - set(scan.points))
    if len(names) < MIN_POINTS:
        raise ProcedureError(
            f'{where}: {len(names)} points were touched that are marked on the bone, at least {MIN_POINTS} are needed'
            + (f' (not marked: {", ".join(unknown)})' if unknown else '')
        )
    places, touched = np.array([scan.points[n] for n in names]), np.array([now[n] for n in names])
    if min(spread_m(places), spread_m(touched)) < MIN_SPREAD_M:
        raise ProcedureError(f'{where}: the points {", ".join(names)} lie on one line. Touch one off that line')
    T = kabsch(places, touched)
    off = 1000.0 * np.linalg.norm(apply_T(T, places) - touched, axis=1)
    if np.sqrt(np.mean(off**2)) > checks.fit_mm:
        raise ProcedureError(
            f'{where}: the points do not fit the bone ({np.sqrt(np.mean(off**2)):.1f} mm, at most {checks.fit_mm:g} mm). '
            f'Two may be swapped, or one is wrong; the worst is {names[int(np.argmax(off))]}'
        )
    if scan.surface is not None:
        T = onto_surface(T, places, touched, scan.surface)
        off = 1000.0 * np.linalg.norm(apply_T(T, places) - touched, axis=1)
    return BoneFit(T, tuple(names), tuple(off.tolist()))


def knee_axes(femur: dict[str, np.ndarray], side: str) -> np.ndarray:
    """(4, 4) axes from the landmarks KNEE_AXES of the femur, in their coordinates: X along the epicondyles, Z along the front
    of the bone, from the groove up to the cortex, square to X; origin in the middle of the epicondyles."""
    missing = [name for name in KNEE_AXES if name not in femur]
    if missing:
        raise ProcedureError(
            f"frames 'landmarks': the reference hold needs {', '.join(missing)} on the femur for the axes. Touch it, or "
            'use a scan'
        )
    inner, outer, low, high = (femur[name] for name in KNEE_AXES)
    x = (outer - inner) * side_sign(side)
    x = x / np.linalg.norm(x)
    z = (high - low) - x * (x @ (high - low))
    if np.linalg.norm(z) < MIN_SPREAD_M:
        raise ProcedureError(f'femur: {", ".join(KNEE_AXES)} do not give the direction of the bone')
    z = z / np.linalg.norm(z)
    return make_T(np.column_stack([x, np.cross(z, x), z]), (inner + outer) / 2.0)


def scans_from_touches(reference: HoldRecord, side: str) -> dict[str, Scan]:
    """segment -> what takes the place of its scan: the points of the reference hold, without a surface. Both bones get the
    axes of the femur, so the leg reads 0 at the reference hold."""
    away = inv_T(knee_axes(reference.points('FEMUR'), side))
    return {s: Scan({n: apply_T(away, p) for n, p in reference.points(s).items()}) for s in SEGMENTS}


def check_sides(reference: dict[str, np.ndarray]) -> None:
    """Refuse bone poses (segment -> (4, 4)) at the reference hold whose side axes point apart."""
    between = np.degrees(np.arccos(np.clip(reference['FEMUR'][:3, 0] @ reference['TIBIA'][:3, 0], -1.0, 1.0)))
    if between > MAX_AXIS_DEG:
        raise ProcedureError(
            f'reference hold: the side axes of femur and tibia are {between:.0f}° apart. The inner and outer point of one '
            'bone are swapped'
        )


def check_against_tattoos(hold: str, bone: str, touched: np.ndarray, tattoos: np.ndarray, checks: Checks) -> None:
    """Refuse a touched bone pose that is turned far away from the one the tattoos show: a swap of points that still fit
    each other (two corners of an even triangle)."""
    turn = rot_error_deg(tattoos[:3, :3], touched[:3, :3])
    if turn > checks.turn_deg:
        raise ProcedureError(
            f'{hold}, {bone.lower()}: the touched bone is turned {turn:.0f}° against its tattoos (at most '
            f'{checks.turn_deg:g}°). Two points may be swapped'
        )
