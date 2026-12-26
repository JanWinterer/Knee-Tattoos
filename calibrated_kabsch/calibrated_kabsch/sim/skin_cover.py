"""Keeps the bones under the skin (dataset config key `skin_cover`; absent: the skin is left as it is).

SKEL's own skin lets the front of the tibia stick out even when standing, and the slide families move the skin of a
whole segment as one rigid piece about the knee, which can push it through the bone near the ankle. This module moves
skin vertices only. Bones, true knee pose, mesh structure and SKEL's files are never changed.

    1. BodyCover.at_rest: a fixed, smooth outward lift of the body's skin wherever less than rest_mm covers the bone at
       the rest pose. SKEL's skin weights carry it through the motion, as if it were part of the body shape.
    2. BodyCover.along_surface: a slide family moves the skin along its surface (the part along the skin normal is
       dropped), and levels off at thigh_slide_mm or shank_slide_mm.
    3. BodyCover.last_push: in each frame the same kind of lift where less than min_mm is left. Then every bone point is
       checked, and one outside the skin stops the generation (SkinCoverError).

The slide limits are the largest marker movements of Barre et al. 2015 (doi 10.1016/j.jbiomech.2015.04.007: 19 knee
patients, walking). ASSUMED: both minimum thicknesses and the spread of the lift.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from calibrated_kabsch.data.skel import bone_indices, true_bone_frames
from calibrated_kabsch.sim.tattoo_layout import SKEL_UP, outward_vertex_normals

SKIN_COVER = 'skin_cover'  # the dataset config key
SKIN_COVER_LABEL = 'skin kept over the bone (sim/skin_cover.py; ASSUMED minimum thickness)'
NEAR_TRIANGLES = 40  # skin triangles tried per bone point, by the distance of their centres
END_MARGIN_M = 0.01  # bone this close to an open end of the skin (the cut at the hip) is not judged
TOLERANCE_M = 5e-5  # the lift stops this close to the wanted thickness
REST_ROUNDS, FRAME_ROUNDS = 40, 6


class SkinCoverError(RuntimeError):
    """The bone could not be kept under the skin."""


@dataclass(frozen=True)
class SkinCover:
    """The settings (module docstring). spread_mm: how far a lift reaches along the skin (sd of a Gaussian)."""

    rest_mm: float = 5.0
    min_mm: float = 3.0
    thigh_slide_mm: float = 25.0
    shank_slide_mm: float = 15.0
    spread_mm: float = 30.0

    def __post_init__(self):
        if not 0.0 < self.min_mm <= self.rest_mm:
            raise ValueError(f'skin_cover: min_mm {self.min_mm}, rest_mm {self.rest_mm}, expected 0 < min <= rest')
        if min(self.thigh_slide_mm, self.shank_slide_mm, self.spread_mm) <= 0:
            raise ValueError('skin_cover: the slide limits and spread_mm must be above 0')

    def to_dict(self) -> dict:
        return asdict(self)


def closest_on_triangles(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """(N, K, 3) closest point of each of K triangles (N, K, 3, 3) to each point (N, 3)."""
    p = points[:, None, :]
    a, b, c = corners[..., 0, :], corners[..., 1, :], corners[..., 2, :]
    best = np.empty_like(a)
    best_d2 = np.full(a.shape[:2], np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        t = np.einsum('nki,nki->nk', p - start, edge) / np.maximum(np.einsum('nki,nki->nk', edge, edge), 1e-30)
        q = start + np.clip(t, 0.0, 1.0)[..., None] * edge
        d2 = np.sum((p - q) ** 2, axis=-1)
        nearer = d2 < best_d2
        best[nearer], best_d2[nearer] = q[nearer], d2[nearer]
    ab, ac, ap = b - a, c - a, p - a
    d00, d01, d11 = (np.einsum('nki,nki->nk', x, y) for x, y in ((ab, ab), (ab, ac), (ac, ac)))
    d20, d21 = np.einsum('nki,nki->nk', ap, ab), np.einsum('nki,nki->nk', ap, ac)
    denominator = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v, w = (d11 * d20 - d01 * d21) / denominator, (d00 * d21 - d01 * d20) / denominator
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    return np.where(inside[..., None], a + v[..., None] * ab + w[..., None] * ac, best)


def winding_number(points: np.ndarray, verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(N,) how often the closed surface goes round each point: about 1 (or more, in a skin fold) inside, 0 outside."""
    a, b, c = (verts[faces[:, k]] for k in range(3))
    far = cdist(points, verts)
    la, lb, lc = (far[:, faces[:, k]] for k in range(3))  # (N, F) distance to each corner

    def dot(lx, ly, x, y):  # of the two lines from a point to the corners x and y
        return (lx**2 + ly**2 - np.sum((x - y) ** 2, axis=1)) / 2

    ab, bc, ca = np.cross(a, b), np.cross(b, c), np.cross(c, a)
    above = np.einsum('fi,fi->f', a, bc) - points @ (ab + bc + ca).T
    below = la * lb * lc + dot(la, lb, a, b) * lc + dot(lb, lc, b, c) * la + dot(lc, la, c, a) * lb
    return np.abs(np.arctan2(above, below).sum(axis=1)) / (2.0 * np.pi)


class LegSkin:
    """The skin mesh of one leg as a closed surface: every open end (the cut at the hip) gets a fan to its middle."""

    def __init__(self, faces: np.ndarray, verts: np.ndarray):
        """faces (F, 3); verts (V, 3) in any pose, only to turn the faces outward."""
        self.faces = np.asarray(faces, dtype=int)
        n_verts = len(verts)
        directed = np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        present = {tuple(e) for e in directed.tolist()}
        rim = np.array([e for e in directed.tolist() if (e[1], e[0]) not in present], dtype=int).reshape(-1, 2)
        links = coo_array((np.ones(len(rim)), (rim[:, 0], rim[:, 1])), shape=(n_verts, n_verts))
        loop_of = connected_components(links, directed=False)[1]
        loops = np.unique(loop_of[rim[:, 0]])
        self.ends = [np.unique(rim[loop_of[rim[:, 0]] == loop]) for loop in loops]  # vertices of each open end
        links = coo_array((np.ones(len(directed)), (directed[:, 0], directed[:, 1])), shape=(n_verts, n_verts))
        self.piece_of = connected_components(links, directed=False)[1]  # SKEL: one piece; stand-in: thigh and shank
        fan_centre = n_verts + np.searchsorted(loops, loop_of[rim[:, 0]])
        self.closed_faces = np.vstack([self.faces, np.column_stack([rim[:, 1], rim[:, 0], fan_centre])])
        a, b, c = (self.closed(verts)[self.closed_faces[:, k]] for k in range(3))
        if np.einsum('fi,fi->', a, np.cross(b, c)) < 0:  # the enclosed volume: negative when wound inward
            self.faces, self.closed_faces = self.faces[:, ::-1], self.closed_faces[:, ::-1]

    def closed(self, verts: np.ndarray) -> np.ndarray:
        """verts plus the middle of each open end, the vertices of closed_faces."""
        return np.vstack([verts, *[verts[end].mean(axis=0) for end in self.ends]])

    def cover(self, verts: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N,) tissue over each point: its distance to the skin, metres, negative outside; (N, 3) the skin point."""
        corners = verts[self.faces]
        near = cKDTree(corners.mean(axis=1)).query(points, k=min(NEAR_TRIANGLES, len(corners)))[1]
        found = closest_on_triangles(points, corners[near])
        distance = np.linalg.norm(found - points[:, None], axis=-1)
        best, row = distance.argmin(axis=1), np.arange(len(points))
        distance, at, face = distance[row, best], found[row, best], corners[near[row, best]]
        normal = np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0])
        height = np.einsum('ni,ni->n', points - at, normal) / np.linalg.norm(normal, axis=1)
        # The face normal gives the side only when the closest point lies inside the face, and not where the skin folds
        # behind a bent knee. So the winding number decides on edges and corners, and on every point that seems outside.
        ask = (np.abs(height) < 0.999 * distance) | (height > 0)
        outside = np.zeros(len(points), dtype=bool)
        if ask.any():
            outside[ask] = winding_number(points[ask], self.closed(verts), self.closed_faces) < 0.5
        return np.where(outside, -distance, distance), at

    def lift(self, verts: np.ndarray, points: np.ndarray, thickness: float, spread: float, rounds: int) -> np.ndarray:
        """(V, 3) smooth outward move of the skin that leaves at least thickness (m) over the points; 0 away from them."""
        normals = outward_vertex_normals(verts[None], self.faces)[0]
        lifted = verts.copy()
        for _ in range(rounds):
            tissue, at = self.cover(lifted, points)
            thin = tissue < thickness - TOLERANCE_M
            if not thin.any():
                break
            d2 = np.sum((lifted[:, None] - at[thin][None]) ** 2, axis=-1)
            share = np.exp(-d2 / (2.0 * spread**2)) * (thickness - tissue[thin])[None]
            lifted = lifted + share.max(axis=1)[:, None] * normals
        return lifted - verts


def judged_bone_points(npz: dict, skin: LegSkin) -> np.ndarray:
    """Vertices of the femur and of the tibia with the fibula, without the parts beyond an open end of the skin."""
    index = np.flatnonzero(np.isin(np.asarray(npz['bone_label']), bone_indices(str(npz['side']))))
    height = np.asarray(npz['bone_verts'], dtype=float)[0, index] @ SKEL_UP
    skin_height = np.asarray(npz['skin_verts_no_sta'], dtype=float)[0] @ SKEL_UP
    keep = np.zeros(len(index), dtype=bool)
    for piece in np.unique(skin.piece_of[skin.faces]):  # a point counts where one piece of skin goes around it
        own = skin_height[skin.piece_of == piece]
        low, high = own.min(), own.max()
        for end in (skin_height[end] for end in skin.ends if skin.piece_of[end[0]] == piece):
            if end.mean() > own.mean():
                high = end.min() - END_MARGIN_M
            else:
                low = end.max() + END_MARGIN_M
        keep |= (low < height) & (height < high)
    return index[keep]


def tissue_over_bone(npz: dict) -> np.ndarray:
    """(2, P) the thinnest tissue over the femur and over the tibia with the fibula, metres; negative: bone outside."""
    verts, bones = np.asarray(npz['skin_verts'], dtype=float), np.asarray(npz['bone_verts'], dtype=float)
    skin = LegSkin(npz['skin_faces'], verts[0])
    points = judged_bone_points(npz, skin)
    label = np.asarray(npz['bone_label'])[points]
    tissue = np.array([skin.cover(v, b[points])[0] for v, b in zip(verts, bones, strict=True)])
    return np.stack([tissue[:, label == bone].min(axis=1) for bone in bone_indices(str(npz['side']))])


class BodyCover:
    """The repair of one body, from the 6-DOF npz of its holds motion (frame 0: the rest pose)."""

    def __init__(self, settings: SkinCover, rest: dict):
        self.settings = settings
        verts = np.asarray(rest['skin_verts_no_sta'], dtype=float)[0]
        self.skin = LegSkin(rest['skin_faces'], verts)
        self.points = judged_bone_points(rest, self.skin)
        self.shank_share = np.asarray(rest['skin_w_tibia_chain'], dtype=float)[:, None]  # (V, 1); the rest: thigh, hip
        bone = np.asarray(rest['bone_verts'], dtype=float)[0, self.points]
        thickness, spread = settings.rest_mm / 1000.0, settings.spread_mm / 1000.0
        self.rest_lift = self.skin.lift(verts, bone, thickness, spread, REST_ROUNDS)
        thinnest = float(self.skin.cover(verts + self.rest_lift, bone)[0].min())
        if thinnest < thickness - 2 * TOLERANCE_M:
            raise SkinCoverError(
                f'rest pose: {1000 * thinnest:.2f} mm over the bone after the lift, not {settings.rest_mm:g}'
            )

    def at_rest(self, npz: dict) -> dict:
        """The npz with the lift of the rest pose in its skin, turned with the bones by SKEL's skin weights."""
        turned = [T[:, :3, :3] @ T[0, :3, :3].T for T in true_bone_frames(npz, str(npz['side']))]
        thigh, shank = (np.einsum('pij,vj->pvi', R, self.rest_lift) for R in turned)
        skin = np.asarray(npz['skin_verts_no_sta'], dtype=float)
        skin = skin + (1.0 - self.shank_share) * thigh + self.shank_share * shank
        return {**npz, 'skin_verts_no_sta': skin, 'skin_verts': skin.copy()}

    def along_surface(self, npz: dict, slide: np.ndarray) -> np.ndarray:
        """A slide (P, V, 3) without its part along the skin normal; its size d becomes limit * tanh(d / limit)."""
        normals = outward_vertex_normals(np.asarray(npz['skin_verts_no_sta'], dtype=float), self.skin.faces)
        flat = slide - np.sum(slide * normals, axis=-1, keepdims=True) * normals
        s = self.settings
        limit = (s.shank_slide_mm * self.shank_share + s.thigh_slide_mm * (1.0 - self.shank_share)) / 1000.0
        size = np.linalg.norm(flat, axis=-1, keepdims=True)
        return flat * np.where(size > 1e-9, limit * np.tanh(size / limit) / np.maximum(size, 1e-9), 1.0)

    def slide(self, npz: dict, family: str, moved: np.ndarray) -> np.ndarray:
        """A slide family's displacement (P, V, 3) as this body's skin does it."""
        return self.along_surface(npz, moved)

    def last_push(self, npz: dict, displacement: np.ndarray) -> np.ndarray:
        """The displacement (P, V, 3) with a lift added in the frames where less than min_mm is left over the bone.
        SkinCoverError if a bone point is still outside the skin."""
        skin = np.asarray(npz['skin_verts_no_sta'], dtype=float)
        bones = np.asarray(npz['bone_verts'], dtype=float)[:, self.points]
        thickness, spread = self.settings.min_mm / 1000.0, self.settings.spread_mm / 1000.0
        out = displacement.copy()
        for p in range(len(skin)):
            out[p] += self.skin.lift(skin[p] + out[p], bones[p], thickness, spread, FRAME_ROUNDS)
            thinnest = float(self.skin.cover(skin[p] + out[p], bones[p])[0].min())
            if thinnest < 0.0:
                raise SkinCoverError(f'frame {p}: a bone point is {-1000 * thinnest:.1f} mm outside the skin')
        return out
