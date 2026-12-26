"""The points a virtual wand touches: anatomical landmarks (landmarks.py), further points by number, and one's own.

Bone frame: X to the subject's right, Y anterior, Z proximal, origin at the knee centre, metres. An opened knee shows the
lower end of the femur and the upper end of the tibia; every point lies there (EXPOSED_M).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wand_calibration import landmarks
from wand_calibration.procedure import MIN_POINTS, ProcedureError, number
from wand_calibration.surface import hits, nearest

EXPOSED_M = {'FEMUR': (-1.0, 0.075), 'TIBIA': (-0.085, 1.0)}  # along Z, the part of the bone an open knee shows
JOINT_SIDE = {'FEMUR': -1.0, 'TIBIA': 1.0}  # along Z, where the other bone lies
JOINT_FACING = 0.6  # of a normal towards the other bone: from here on a place counts as joint surface
MAX_POINTS = 40
PATH_M = 0.27  # the length of the probe
START_M = 0.004  # its path is checked from here on, so the touched surface itself does not count


@dataclass(frozen=True)
class BonePoint:
    """xyz: (3,) m in the bone frame. normal: (3,) the direction away from the bone there. joint: on a joint surface, open
    only when the knee is bent."""

    name: str
    xyz: np.ndarray
    normal: np.ndarray
    joint: bool = False


@dataclass(frozen=True)
class Bone:
    """A bone mesh in its own frame. verts (V, 3) m, faces (F, 3), normals (V, 3) outward."""

    name: str
    verts: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    side: str

    @classmethod
    def from_mesh(cls, name: str, verts: np.ndarray, faces: np.ndarray, side: str) -> Bone:
        verts, faces = np.asarray(verts, dtype=float), np.asarray(faces, dtype=int)
        corners = verts[faces]
        area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        if np.einsum('ij,ij->', corners.mean(axis=1) - verts.mean(axis=0), area) < 0:
            area = -area  # faces wound the other way round
        normals = np.zeros_like(verts)
        for k in range(3):
            np.add.at(normals, faces[:, k], area)
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        return cls(name, verts, faces, normals / np.where(length > 0, length, 1.0), side)

    @property
    def corners(self) -> np.ndarray:
        """(F, 3, 3) the triangles."""
        return self.verts[self.faces]

    def in_joint(self, normal: np.ndarray) -> np.ndarray:
        """Whether a place with this outward direction (..., 3) faces the other bone."""
        return JOINT_SIDE[self.name] * np.asarray(normal)[..., 2] > JOINT_FACING


def landmark(bone: Bone, name: str) -> BonePoint:
    known = landmarks.names(bone.name)
    if name not in known:
        raise ProcedureError(f'no landmark {name!r} on the {bone.name.lower()}; known: {", ".join(known)}')
    vertex = landmarks.find(bone.name, name, bone.verts, bone.normals, bone.side)
    return BonePoint(name, bone.verts[vertex], bone.normals[vertex], landmarks.get(bone.name, name).joint)


def own_point(bone: Bone, value: dict, index: int) -> BonePoint:
    """{'name': ..., 'at_mm': [x, y, z]}: the place on the bone surface nearest to these coordinates (bone frame)."""
    at = value.get('at_mm')
    if set(value) - {'name', 'at_mm'} or not isinstance(at, list | tuple) or len(at) != 3:
        raise ProcedureError(f"point {index + 1} of the {bone.name.lower()}: expected a name and 'at_mm': [x, y, z]")
    at = np.array([number(v, f'at_mm of point {index + 1}') for v in at]) / 1000.0
    (place,), (face,) = nearest(at[None], bone.corners)
    name, (low, high) = str(value.get('name') or f'own point {index + 1}'), EXPOSED_M[bone.name]
    if not low <= place[2] <= high:
        away, limit = 1000.0 * abs(place[2]), 1000.0 * min(-low, high)
        raise ProcedureError(
            f'{name} is {away:.0f} mm from the knee centre along the {bone.name.lower()}. An opened knee shows about '
            f'{limit:.0f} mm of it, so choose a place closer to the joint'
        )
    normal = bone.normals[bone.faces[face]].mean(axis=0)
    normal = normal / np.linalg.norm(normal)
    return BonePoint(name, place, normal, bool(bone.in_joint(normal)))


def spread_points(bone: Bone, taken: list[np.ndarray], n: int) -> list[int]:
    """n more vertices on the exposed front and sides, outside the joint and not behind another part of the bone (the
    fibula), each as far as possible from the points before."""
    low, high = EXPOSED_M[bone.name]
    z = bone.verts[:, 2]
    free = np.flatnonzero((z >= low) & (z <= high) & (bone.normals[:, 1] > -0.1) & ~bone.in_joint(bone.normals))
    free = free if len(free) >= n else np.arange(len(z))
    away = np.min([np.linalg.norm(bone.verts[free] - p, axis=1) for p in taken], axis=0)
    corners = bone.corners
    out, behind = [], []
    while len(out) < n:
        k = int(np.argmax(away))
        v = int(free[k])
        if away[k] <= 0:  # nothing else left: take the covered ones after all
            return out + behind[: n - len(out)]
        away[k] = 0.0
        out_way = bone.normals[v]
        if hits(bone.verts[v] + START_M * out_way, out_way[None], corners, PATH_M)[0]:
            behind.append(v)
            continue
        out.append(v)
        away = np.minimum(away, np.linalg.norm(bone.verts[free] - bone.verts[v], axis=1))
    return out


def choose(bone: Bone, wanted=None) -> list[BonePoint]:
    """The points to touch at every hold. wanted: None (the default landmarks), how many (these, then points spread over the
    open bone), or a list of landmark names, own points and at most one number of spread points."""
    usual = landmarks.names(bone.name)[: landmarks.N_DEFAULT]
    if wanted is None:
        wanted = usual
    if isinstance(wanted, int):
        wanted = [*usual[:wanted], max(0, wanted - len(usual))]
    more = sum(p for p in wanted if isinstance(p, int))
    marks = [p for p in wanted if not isinstance(p, int)]
    if not MIN_POINTS <= len(marks) + more <= MAX_POINTS:
        raise ProcedureError(f'{bone.name.lower()}: {len(marks) + more} points, expected {MIN_POINTS} to {MAX_POINTS}')
    out = [landmark(bone, p) if isinstance(p, str) else own_point(bone, p, i) for i, p in enumerate(marks)]
    taken = [p.xyz for p in out] or [landmark(bone, usual[0]).xyz]
    vertices = spread_points(bone, taken, more)
    if len(vertices) < more:
        raise ProcedureError(f'{bone.name.lower()}: its mesh is too coarse for {more} further points')
    out += [BonePoint(f'surface point {i + 1}', bone.verts[v], bone.normals[v]) for i, v in enumerate(vertices)]
    if len({p.name for p in out}) != len(out):
        raise ProcedureError(f'points of the {bone.name.lower()}: every point needs its own name')
    return out
