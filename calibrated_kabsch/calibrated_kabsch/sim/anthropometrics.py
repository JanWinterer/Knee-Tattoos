"""Anthropometric measures of a body on the rest pose (frame 0) of an export, stand-in or SKEL. Metres.

Names: data/dataset.ANTHROPOMETRICS (MASTER_PLAN 5.5). Every preset motion starts at the rest pose, so frame 0
of a knee-bend export, a motion export or a 6-DOF file is the standing body with the knee straight.

- height_m: SKEL: the export's height_m, the highest minus the lowest skin point of the whole SKEL body at the
  zero pose (scripts/knee_bend_export.py; absent in exports made before M5). Stand-in, a leg without a torso:
  the hip height divided by STANDIN_HIP_HEIGHT_RATIO (ASSUMED, see below).
- thigh_length_m, shank_length_m: hip centre to knee centre, knee centre to ankle centre (the joints).
- thigh_girth_m: perimeter of the convex hull of the skin cross-section halfway between hip and knee,
  perpendicular to the hip-knee line. The hull bridges hollows, as a tape measure does.
- calf_girth_m: the largest such perimeter perpendicular to the knee-ankle line, between CALF_SEARCH of the
  shank length below the knee.
- knee_width_m: medial-lateral extent of the skin cross-section through the knee centre, perpendicular to
  the hip-knee line.
- tissue_thickness_thigh_m, tissue_thickness_shank_m: mean distance from the skin vertices of the tattoo
  patch region to the surface of the segment's bone mesh. The patch region is where sim/tattoo_layout.py
  places tattoos: the segment's band around the knee, facing the layout camera, at pose 0.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from calibrated_kabsch.data.dataset import ANTHROPOMETRICS
from calibrated_kabsch.data.skel import bone_indices
from calibrated_kabsch.sim.tattoo_layout import (
    BAND_ABOVE_MM,
    BAND_BELOW_MM,
    MAX_DIST_MM,
    MAX_VIEW_DEG,
    layout_camera,
    vertex_normals,
)

# Greater-trochanter height as a fraction of stature (Winter, Biomechanics and Motor Control of Human
# Movement, segment-length figure). ASSUMED for the stand-in only; with the default stand-in it gives 1.70 m.
STANDIN_HIP_HEIGHT_RATIO = 0.530
CALF_SEARCH = (0.10, 0.70)  # fractions of the shank length below the knee where the calf girth is searched
CALF_SLICES = 31
SLICE_RADIUS_M = 0.20  # cross-section points further than this from the slice centre are not part of the leg
REST_TOLERANCE = 1e-6  # how close frame 0 must be to the rest pose: pose parameters (rad), 6-DOF values (deg, mm)
UP = np.array([0.0, 1.0, 0.0])  # SKEL world y
ML = np.array([1.0, 0.0, 0.0])  # SKEL world x, the medial-lateral direction at the rest pose

logger = logging.getLogger(__name__)


def check_rest_pose(npz: dict) -> None:
    """Raise ValueError unless frame 0 is the rest pose: every pose parameter 0, and every 6-DOF value 0."""
    worst = float(np.abs(np.asarray(npz['poses'][0], dtype=float)).max())
    if 'dof_true' in npz:
        worst = max(worst, float(np.abs(np.asarray(npz['dof_true'][0], dtype=float)).max()))
    if worst > REST_TOLERANCE:
        raise ValueError(
            f'frame 0 is not the rest pose (largest pose or 6-DOF value {worst:.3g}); '
            'measure on an export whose motion starts at the rest pose, as every preset does'
        )


def mesh_edges(faces: np.ndarray) -> np.ndarray:
    """Every edge of a triangle mesh once, as (E, 2) vertex indices."""
    return np.unique(np.sort(np.asarray(faces)[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)


def slice_points(verts: np.ndarray, edges: np.ndarray, origin: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Points where the mesh edges (mesh_edges) cross the plane through origin with the given unit normal,
    within SLICE_RADIUS_M of origin. (K, 3) metres.

    The radius keeps the cross-section to one limb only because an export's skin holds one leg. A whole-body
    mesh would add the other thigh at mid-thigh height.
    """
    side = (verts - origin) @ normal  # signed distance of every vertex from the plane
    s0, s1 = side[edges[:, 0]], side[edges[:, 1]]
    crossing = (s0 < 0) != (s1 < 0)
    t = s0[crossing] / (s0[crossing] - s1[crossing])  # where along the edge the plane is
    a, b = verts[edges[crossing, 0]], verts[edges[crossing, 1]]
    points = a + t[:, None] * (b - a)
    return points[np.linalg.norm(points - origin, axis=1) <= SLICE_RADIUS_M]


def in_plane(points: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """2-D coordinates of points in a plane with the given unit normal: (K, 2)."""
    u = np.cross(normal, ML if abs(normal @ ML) < 0.9 else UP)
    u /= np.linalg.norm(u)
    return np.column_stack([points @ u, points @ np.cross(normal, u)])


def girth(verts: np.ndarray, edges: np.ndarray, origin: np.ndarray, normal: np.ndarray) -> float:
    """Perimeter of the convex hull of the mesh cross-section (slice_points) in metres."""
    points = slice_points(verts, edges, origin, normal)
    try:
        return float(ConvexHull(in_plane(points, normal)).area)  # in 2-D, 'area' is the perimeter
    except (QhullError, ValueError) as error:  # fewer than 3 points, or all on a line
        raise ValueError(f'no cross-section at {np.round(origin, 3)}: {len(points)} points') from error


def _segment_distances(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances (P, T) from points p (P, 1, 3) to the segments a-b (T, 3)."""
    d = b - a
    length2 = np.einsum('ij,ij->i', d, d)
    t = np.einsum('ptj,tj->pt', p - a, d) / np.where(length2 > 0, length2, 1.0)
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm(p - (a + t[..., None] * d), axis=-1)


def point_triangle_distances(points: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distances (P, T) from points (P, 3) to the triangles with corners a, b, c (each (T, 3)).

    Inside the triangle's outline the distance is the distance to its plane; outside it, the distance to
    the nearest edge. A degenerate triangle counts by its edges only.
    """
    p = points[:, None, :]
    ab, ac, ap = b - a, c - a, p - a
    d00, d01, d11 = (np.einsum('ij,ij->i', x, y) for x, y in ((ab, ab), (ab, ac), (ac, ac)))
    d20, d21 = np.einsum('ptj,tj->pt', ap, ab), np.einsum('ptj,tj->pt', ap, ac)
    normal = np.cross(ab, ac)
    with np.errstate(divide='ignore', invalid='ignore'):
        denominator = d00 * d11 - d01 * d01
        v = (d11 * d20 - d01 * d21) / denominator  # barycentric coordinates of the projection onto the plane
        w = (d00 * d21 - d01 * d20) / denominator
        inside = (v >= 0) & (w >= 0) & (v + w <= 1)
        plane = np.abs(np.einsum('ptj,tj->pt', ap, normal)) / np.linalg.norm(normal, axis=1)
    edges = np.minimum(_segment_distances(p, a, b), _segment_distances(p, b, c))
    edges = np.minimum(edges, _segment_distances(p, c, a))
    return np.where(inside, plane, edges)


def point_mesh_distance(points: np.ndarray, verts: np.ndarray, faces: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    """Distance (P,) from each point to the nearest point of the triangle mesh, metres.

    chunk: largest number of (point, triangle) pairs held in memory at once.
    """
    a, b, c = (verts[faces[:, k]] for k in range(3))
    step = max(1, chunk // len(faces))
    return np.concatenate(
        [point_triangle_distances(points[i : i + step], a, b, c).min(axis=1) for i in range(0, len(points), step)]
    )


def patch_masks(npz: dict) -> dict[str, np.ndarray]:
    """Skin vertices of the tattoo patch region at pose 0, {'thigh': (Vs,) bool, 'shank': (Vs,) bool}:
    the segment's band of sim/tattoo_layout.py, facing the layout camera within MAX_VIEW_DEG."""
    side = str(npz['side'])
    femur, tibia = bone_indices(side)
    verts = np.asarray(npz['skin_verts'], dtype=float)[:1]  # (1, Vs, 3): pose 0
    normals = vertex_normals(verts, np.asarray(npz['skin_faces']))[0]
    verts = verts[0]
    if np.mean(np.sum(normals * (verts - verts.mean(axis=0)), axis=1)) < 0:  # mesh wound inward, as in prepare
        normals = -normals
    knee0 = np.asarray(npz['joints'], dtype=float)[0, tibia]
    camera = layout_camera(knee0, side)[:3, 3]
    view = (camera - verts) / np.linalg.norm(camera - verts, axis=1, keepdims=True)
    facing = np.sum(normals * view, axis=1) > np.cos(np.radians(MAX_VIEW_DEG))
    height = (verts - knee0) @ UP
    near = np.abs(height) < MAX_DIST_MM / 1000
    label = np.asarray(npz['skin_label'])
    return {
        'thigh': (label == femur) & (height > BAND_ABOVE_MM / 1000) & near & facing,
        'shank': (label == tibia) & (height < -BAND_BELOW_MM / 1000) & near & facing,
    }


def tissue_thickness(npz: dict) -> dict[str, float]:
    """Mean distance from the patch-region skin to the segment's bone surface at pose 0, per segment."""
    femur, tibia = bone_indices(str(npz['side']))
    skin = np.asarray(npz['skin_verts'], dtype=float)[0]
    bones = np.asarray(npz['bone_verts'], dtype=float)[0]
    bone_faces, bone_label = np.asarray(npz['bone_faces']), np.asarray(npz['bone_label'])
    masks = patch_masks(npz)
    out = {}
    for segment, bone in (('thigh', femur), ('shank', tibia)):
        mask = masks[segment]
        faces = bone_faces[np.all(bone_label[bone_faces] == bone, axis=1)]  # faces wholly on the bone
        if not (mask.any() and len(faces)):
            logger.warning('no %s tissue thickness: %d patch vertices, %d bone faces', segment, mask.sum(), len(faces))
            continue
        out[f'tissue_thickness_{segment}_m'] = float(point_mesh_distance(skin[mask], bones, faces).mean())
    return out


def measure_export(npz: dict) -> dict[str, float]:
    """The anthropometrics of the body of an export (io.load_npz), at the rest pose (frame 0).

    Returns:
        name -> metres, in the order of ANTHROPOMETRICS. A measure that cannot be taken is absent
        (height_m of a SKEL export made before M5).
    """
    check_rest_pose(npz)
    femur, tibia = bone_indices(str(npz['side']))
    joints = np.asarray(npz['joints'], dtype=float)[0]
    hip, knee, ankle = joints[femur], joints[tibia], joints[tibia + 1]
    skin = np.asarray(npz['skin_verts'], dtype=float)[0]
    edges = mesh_edges(npz['skin_faces'])
    thigh_axis = (hip - knee) / np.linalg.norm(hip - knee)
    shank_axis = (knee - ankle) / np.linalg.norm(knee - ankle)
    calf = [
        girth(skin, edges, knee - fraction * (knee - ankle), shank_axis)
        for fraction in np.linspace(*CALF_SEARCH, CALF_SLICES)
    ]
    ml = ML - (ML @ thigh_axis) * thigh_axis
    knee_section = slice_points(skin, edges, knee, thigh_axis) @ (ml / np.linalg.norm(ml))
    out = {
        'thigh_length_m': float(np.linalg.norm(hip - knee)),
        'shank_length_m': float(np.linalg.norm(knee - ankle)),
        'thigh_girth_m': girth(skin, edges, (hip + knee) / 2, thigh_axis),
        'calf_girth_m': max(calf),
        'knee_width_m': float(np.ptp(knee_section)),
        **tissue_thickness(npz),
    }
    if 'height_m' in npz:
        out['height_m'] = float(npz['height_m'])
    elif str(npz['gender']) == 'standin':
        out['height_m'] = float(hip[1] / STANDIN_HIP_HEIGHT_RATIO)
    return {name: out[name] for name in ANTHROPOMETRICS if name in out}
